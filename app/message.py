"""gpt-oss-20b writes the re-upload message from D3's answers (text only; it never sees the image), through the Router.
When the model gives no text, template() builds a fixed message from the same answers."""
import time

import requests

from check import ROUTER_URL, SMALL_MODEL

ROUTER = f"{ROUTER_URL}/v1/chat/completions"
MODEL = SMALL_MODEL
SYSTEM = ("You write the message a receipt scanning app shows when an upload cannot be used. Write one or two short, "
          "friendly sentences: say what is wrong, then exactly how to retake the photo. Name every problem listed. "
          "If the image is not a receipt, ask for a photo of the paper receipt. "
          "No greeting, no apology, no technical terms, no probabilities.")
ADVICE = {
    "kind": "the image is not a receipt",
    "complete": "part of the receipt is cut off or hidden, so the total at the bottom cannot be read",
    "blurry": "the text is blurry or out of focus",
    "damaged": "a piece of the receipt is torn off or missing",
    "glare": "glare or a shadow covers part of the text",
    "multiple": "there is more than one receipt in the photo",
    "added_text": "the receipt seems to have added notes or text, so ask for a photo of the original receipt only",
}
PROBLEM = {
    "complete": ("part of the receipt is cut off or the total is hidden", "fit the whole receipt in the frame, from the store name down to the total"),
    "blurry": ("the text is blurry", "hold the phone steady and let it focus"),
    "damaged": ("a piece of the receipt is torn off or missing", "photograph the complete receipt"),
    "glare": ("glare or a shadow covers part of the text", "move out of direct light"),
    "multiple": ("there is more than one receipt in the photo", "photograph one receipt at a time"),
    "added_text": ("the receipt seems to have added notes or text", "upload a photo of the original receipt only"),
}
# gpt-oss reasons before it answers and the reasoning counts against max_tokens: a cap of ~100 can end inside the
# reasoning with no message at all.
MAX_TOKENS = 1024


def bad_reasons(route):
    bad = [r for r in route["reasons"] if r["status"] == "bad"]
    return bad[:1] if bad and bad[0]["key"] == "kind" else bad  # not a receipt: the receipt checks do not apply


def describe(d3, route):
    lines = [f"What the image shows: {d3['kind']['choice'].replace('_', ' ')} "
             f"(confidence {d3['kind']['probabilities'][d3['kind']['choice']]:.2f}).", "Problems found:"]
    for r in bad_reasons(route):
        what = ADVICE.get(r["key"], r["label"].lower()) if r["key"] != "kind" else f"{ADVICE['kind']} ({r['label'].split(',')[0].lower()})"
        lines.append(f"- {what} (confidence {r['prob']:.2f})")
    return "\n".join(lines)


def template(route):
    """A fixed re-upload message from D3's reasons, for when the model gives no text."""
    bad = [r["key"] for r in bad_reasons(route)]
    if not bad or bad[0] == "kind":
        return "This image does not look like a receipt. Please upload a photo of the paper receipt."
    known = [PROBLEM[k] for k in bad if k in PROBLEM]
    join = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
    return f"This photo cannot be used: {join([w for w, _ in known])}. Please {join([f for _, f in known])}, then try again."


def write_message(d3, route, model=MODEL, timeout=(3, 60)):
    """Returns (text, ms, usage). usage has prompt_tokens / completion_tokens / total_tokens."""
    body = {"model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "reasoning_effort": "low",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": describe(d3, route)}]}
    t = time.perf_counter()
    r = requests.post(ROUTER, json=body, timeout=timeout)
    r.raise_for_status()
    out = r.json()
    ms = round((time.perf_counter() - t) * 1000, 1)
    text = (out["choices"][0]["message"].get("content") or "").strip() or template(route)
    return text, ms, out.get("usage") or {}
