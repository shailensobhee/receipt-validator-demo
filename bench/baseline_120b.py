"""Measures the all-120B baseline: every demo image (good and bad) goes through OCR and then gpt-oss-120b, one request
at a time, with the same calls the pipeline makes (app/extract.py: GPU OCR, then the 120B with a cold cache). Writes
data/demo/baseline.json, which the server uses for the "everything on gpt-oss-120b" side of the comparison, with the
GPU it was measured on. This is what the demo would cost with no router: no D3 check, every image read by the big
model. Run from the repo root:

  .venv/bin/python -I bench/baseline_120b.py [--out data/demo/baseline.json]
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime, timezone

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "app"))
import gpuinfo  # noqa: E402
from check import BIG_MODEL  # noqa: E402
from extract import NoText, extract, ocr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "data/demo/baseline.json"))
a = ap.parse_args()
demo = os.path.join(ROOT, "data/demo")
labels = json.load(open(os.path.join(demo, "labels.json")))

# One throwaway request (a re-encoded copy, so the real bytes stay uncached) so the first timed image does not pay warm-up.
im = Image.open(os.path.join(demo, labels[0]["file"])).convert("RGB"); im.putpixel((0, 0), (1, 2, 3))
buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
extract(buf.getvalue(), BIG_MODEL)

out = []
for l in labels:
    raw = open(os.path.join(demo, l["file"]), "rb").read()
    o = ocr(raw)
    try:
        _rc, _o, llm_ms, usage = extract(raw, BIG_MODEL, ocr_result=o)
    except NoText:
        llm_ms, usage = 0.0, {}
    ms = round(o["wall_ms"] + llm_ms, 1)
    out.append({"file": l["file"], "group": l["group"], "sha256": hashlib.sha256(raw).hexdigest(), "ms": ms,
                "ocr_ms": o["wall_ms"], "llm_ms": llm_ms,
                "prompt_tokens": usage.get("prompt_tokens") or 0, "completion_tokens": usage.get("completion_tokens") or 0})
    print(f"{l['file']:34} {l['group']:10} OCR {o['wall_ms']:5.0f} ms + 120B {llm_ms:6.0f} ms = {ms:6.0f} ms  "
          f"{usage.get('completion_tokens')} tokens", flush=True)
    time.sleep(0.2)

doc = {"model": "gpt-oss-120b", "gpu": gpuinfo.gpu_name(),
       "measured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "how": "app/extract.py: GPU OCR then gpt-oss-120b (reasoning low, cold cache), sequential, one run per image",
       "total_ms": round(sum(r["ms"] for r in out), 1), "images": out}
json.dump(doc, open(a.out, "w"), indent=1)
print(f"total {doc['total_ms'] / 1000:.1f} s for {len(out)} images -> {a.out}")
