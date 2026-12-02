"""One upload through the whole flow, as a stream of (event, data) pairs (docs/API.md, POST /api/check)."""
import json
import time

import check
import db
from check import BIG_MODEL, MODEL_LABEL
from extract import NoText, TooLong, extract
from message import write_message
from sumcheck import sumcheck


def bad_problems(reasons):
    """The problems a rejection counts under: its bad reasons, or only the kind when it is not a receipt."""
    bad = [r for r in reasons if r["status"] == "bad"]
    return bad[:1] if bad and bad[0]["key"] == "kind" else bad


def stats(con, demo_baseline):
    """GET /api/stats, derived from the database, so it survives a restart and matches the Receipts/Rejections tabs.

    Counts are per stored run. The model-time comparison is per distinct image (by content hash), using the first run
    of each, so clicking the same image again does not move it:
      routed    D3, then the 20B message (rejected) or OCR + the model D3 picked (20B or 120B), as measured in that run.
      all_120b  what sending the same images straight to OCR + gpt-oss-120b costs: the same read for images the router
                sent to the 120B, and for the others the 120B's measured time on that image (data/demo/baseline.json,
                or measured once in the background for uploads; until then the image is left out of both sides and
                counted as pending).
    """
    measured = {**db.baselines(con), **demo_baseline}
    out = {"uploads": 0, "extracted": 0, "needs_review": 0, "rejected": 0, "by_problem": {},
           "money_total_by_currency": {}, "by_model": {}}
    first = {}
    for r in db.all_runs(con):
        out["uploads"] += 1
        if r["tbl"] == "receipts":
            out["extracted"] += 1; out["needs_review"] += int(r["needs_review"] or 0)
            if r["currency"] and r["total"] is not None:
                m = out["money_total_by_currency"]; m[r["currency"]] = round(m.get(r["currency"], 0) + r["total"], 2)
        else:
            out["rejected"] += 1
            for x in bad_problems(json.loads(r["reasons_json"])):
                out["by_problem"][x["key"]] = out["by_problem"].get(x["key"], 0) + 1
        model = r["model"] or "?"
        out["by_model"][model] = out["by_model"].get(model, 0) + 1
        first.setdefault(r["image_sha256"] or f"upload:{r['upload_id']}", r)
    t = {"d3": 0.0, "message": 0.0, "extract": 0.0, "baseline_120b": 0.0}
    images = pending = 0
    for key, r in first.items():
        d3_ms = json.loads(r["d3_json"]).get("ms") or 0.0
        same = r["tbl"] == "receipts" and r["model"] == BIG_MODEL  # the router picked the 120B: the same read
        if same:
            base = r["model_ms"] or 0.0
        elif key in measured:
            base = measured[key]
        else:
            pending += 1; continue
        t["d3"] += d3_ms; t["baseline_120b"] += base
        t["extract" if r["tbl"] == "receipts" else "message"] += r["model_ms"] or 0.0
        images += 1
    out["comparison"] = {
        "images": images, "pending_baseline": pending, "repeats": out["uploads"] - len(first),
        "time_ms": {k: round(v, 1) for k, v in t.items()},
        "model_seconds": {"routed": round((t["d3"] + t["message"] + t["extract"]) / 1000, 2),
                          "all_120b": round(t["baseline_120b"] / 1000, 2)}}
    return out


class Cancelled(Exception):
    """The client stopped the run (Stop button or closed page); nothing is stored."""


STEP_SERVICE = {"d3": "D3 (vllm-sr/d3-flash via the Router on :8899)", "message": "gpt-oss-20b (via the Router on :8899)",
                "ocr": "the OCR service (:8106)", "extract": "gpt-oss (via the Router on :8899)"}
READ_TIMEOUT = {"d3": 30, "message": 60, "ocr": 60, "extract": 180}


def explain(step, e):
    """A plain-language error for the UI."""
    import requests
    if isinstance(e, (TooLong, NoText)):
        return str(e)  # already plain words
    who = STEP_SERVICE.get(step, step)
    if isinstance(e, requests.ConnectionError) and not isinstance(e, requests.ReadTimeout):
        return f"Cannot reach {who}. Is the model service running?"
    if isinstance(e, requests.Timeout):
        return f"{who} did not answer within {READ_TIMEOUT.get(step, '?')} s. The model service may be down or overloaded."
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return f"{who} returned HTTP {e.response.status_code}: {e.response.text[:200]}"
    return f"{type(e).__name__}: {e}"


def tokens(usage):
    return (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)


def run(con, upload_id, file, image_bytes, mime, size, image_sha256=None, cancelled=lambda: False,
        baseline_ms=lambda sha: None, baseline_tokens=lambda sha: None):
    t0 = time.perf_counter()
    steps = {}
    image_sha256 = image_sha256 or db.sha256(image_bytes)
    yield "received", {"id": upload_id, "file": file, "width": size[0], "height": size[1],
                       "image_url": f"/api/uploads/{upload_id}"}

    def go(next_step):
        if cancelled():
            raise Cancelled
        return next_step

    step = "d3"
    try:
        step = go("d3")
        answers, steps["d3"], d3_tokens = check.ask_d3(image_bytes, mime, with_tokens=True)
        d3, route = check.decide(answers)
        d3 = {"model": check.MODEL, "ms": steps["d3"], "tokens": d3_tokens, **d3}
        yield "d3", d3
        yield "route", route
        model = route["model"]
        if route["route"] == "reject":
            step = go("message")
            text, steps["message"], usage = write_message(d3, route, model=model)
            model_tokens = tokens(usage)
            yield "message", {"text": text, "model": MODEL_LABEL[model], "ms": steps["message"], "tokens": model_tokens,
                              "completion_tokens": usage.get("completion_tokens")}
            step = go("db"); t = time.perf_counter()
            rid = db.add_rejection(con, upload_id, file, route["reasons"], text, d3, steps["message"], image_sha256, model)
            steps["db"] = round((time.perf_counter() - t) * 1000, 1)
            yield "stored", {"table": "rejections", "id": rid, "needs_review": 0}
        else:
            step = go("ocr")
            from extract import ocr
            o = ocr(image_bytes)
            steps["ocr"] = o["wall_ms"]
            yield "ocr", {"ms": o["wall_ms"], "gpu_ms": o["ms"], "device": o.get("device"), "boxes": len(o["lines"]),
                          "text": o["text"]}
            step = go("extract")
            rc, _o, steps["extract"], usage = extract(image_bytes, model, ocr_result=o)
            model_tokens = tokens(usage)
            yield "extract", {"receipt": rc, "model": MODEL_LABEL[model], "ms": steps["extract"],
                              "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
            step = "sumcheck"; t = time.perf_counter()
            sc = sumcheck(rc)
            steps["sumcheck"] = round((time.perf_counter() - t) * 1000, 2)
            yield "sumcheck", sc
            needs_review = route["route"] == "review" or not sc["ok"]
            step = go("db"); t = time.perf_counter()
            rid = db.add_receipt(con, upload_id, file, rc, sc, d3, needs_review, steps["ocr"] + steps["extract"],
                                 image_sha256, model)
            steps["db"] = round((time.perf_counter() - t) * 1000, 1)
            yield "stored", {"table": "receipts", "id": rid, "needs_review": int(needs_review)}
        # This image alone: routed (D3 + the 20B message, or D3 + OCR + the model D3 picked) against sending it straight
        # to OCR + gpt-oss-120b. An image the router sent to the 120B used the same read on both sides; any other uses
        # the 120B's measured time on this image (None until measured). Tokens likewise (D3's counted on the routed side).
        read = "extract" in steps
        same = read and model == BIG_MODEL
        routed_ms = steps["d3"] + (steps["ocr"] + steps["extract"] if read else steps["message"])
        comparison = {"image_sha256": image_sha256, "route": route["route"], "model": MODEL_LABEL[model],
                      "routed_ms": round(routed_ms, 1),
                      "all_120b_ms": round(steps["ocr"] + steps["extract"], 1) if same else baseline_ms(image_sha256),
                      "routed_tokens": (d3_tokens or 0) + model_tokens, "d3_tokens": d3_tokens or 0,
                      "all_120b_tokens": model_tokens if same else baseline_tokens(image_sha256)}
        yield "done", {"total_ms": round((time.perf_counter() - t0) * 1000, 1), "steps": steps, "comparison": comparison}
    except Cancelled:
        return
    except Exception as e:  # noqa: BLE001 - reported to the UI as the step that failed
        yield "error", {"step": step, "message": explain(step, e)}
