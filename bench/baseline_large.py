"""Measures the "everything on the biggest model" baseline: Qwen3.8-27B (qwen-large) reads every demo image (good and
bad), one request at a time, with the same call the pipeline makes (app/extract.py, through the Router with
metadata.tier=large, cold: a fresh vLLM cache_salt per request). Checks the Router really picked qwen-large. Writes
data/demo/baseline.json with the GPU it was measured on. Run from the repo root (deploy/measure.sh does):

  .venv/bin/python -I bench/baseline_large.py [--out data/demo/baseline.json]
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
from extract import TooLong, extract  # noqa: E402

LARGE = os.environ.get("LARGE_MODEL", "qwen-large")
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "data/demo/baseline.json"))
a = ap.parse_args()
demo = os.path.join(ROOT, "data/demo")
labels = json.load(open(os.path.join(demo, "labels.json")))

# One throwaway request (a re-encoded copy) so the first timed image does not pay warm-up.
im = Image.open(os.path.join(demo, labels[0]["file"])).convert("RGB"); im.putpixel((0, 0), (1, 2, 3))
buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
extract(buf.getvalue(), tier="large", cold=True, timeout=(5, 300))

out = []
for l in labels:
    raw = open(os.path.join(demo, l["file"]), "rb").read()
    try:
        _rc, ms, usage, picked = extract(raw, tier="large", cold=True, timeout=(5, 300))
    except TooLong as e:
        sys.exit(f"{l['file']}: {e}")
    if picked.get("model") != LARGE:
        sys.exit(f"{l['file']}: the Router picked {picked.get('model')}, not {LARGE}: check deploy/router.yaml")
    out.append({"file": l["file"], "group": l["group"], "sha256": hashlib.sha256(raw).hexdigest(), "ms": ms,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")})
    print(f"{l['file']:32} {l['group']:10} {ms:7.0f} ms  {usage.get('prompt_tokens')}+{usage.get('completion_tokens')} tokens"
          f"  via {picked.get('decision')}", flush=True)
    time.sleep(0.2)

doc = {"model": LARGE, "gpu": gpuinfo.gpu_name(),
       "measured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "how": "app/extract.py extract(tier=large, cold=True) through the Router, sequential, one run per image",
       "total_ms": round(sum(r["ms"] for r in out), 1), "images": out}
json.dump(doc, open(a.out, "w"), indent=1)
print(f"total {doc['total_ms'] / 1000:.1f} s for {len(out)} images -> {a.out}")
