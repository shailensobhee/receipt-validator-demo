"""OCR service for the receipt demo: RapidOCR (PP-OCRv6 detection + recognition) on the GPU through PyTorch/ROCm.

POST /ocr  body = the image bytes  ->  {"lines": [{"text", "box": [x0, y0, x1, y1], "score"}], "text": "...", "ms": ...}
GET  /health                       ->  {"ok": true, "device": "<GPU name>"}

The gpt-oss models are text-only, so this turns the photo into text first. `text` keeps the receipt's layout: words
on the same printed row (overlapping vertically) are joined left to right with spaces, rows top to bottom.
Runs inside the vLLM ROCm image (it already has PyTorch for ROCm); see deploy/serve_ocr.sh.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch
from rapidocr import EngineType, RapidOCR

GPU = torch.cuda.is_available()
PARAMS = {"Det.engine_type": EngineType.TORCH, "Cls.engine_type": EngineType.TORCH, "Rec.engine_type": EngineType.TORCH,
          "EngineConfig.torch.use_cuda": GPU, "EngineConfig.torch.cuda_ep_cfg.device_id": 0}
ENGINE = RapidOCR(params=PARAMS)
LOCK = threading.Lock()  # one image at a time on the GPU; requests queue here
DEVICE = torch.cuda.get_device_name(0) if GPU else "cpu"


def _overlap(a, b):
    """Vertical overlap of two boxes as a share of the smaller box's height."""
    return (min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def rows(lines):
    """Groups OCR boxes into printed rows, left to right, rows top to bottom.

    Chained left to right: each box joins the row whose rightmost box it overlaps most vertically (over half), so a
    row follows a tilted photo. Merging by the whole row's vertical span instead joined two neighbouring printed rows
    on tilted CORD photos ("1 1 Caramel Small Lemon Tea (L) 25.000 38.000"), which made the models pair the wrong
    price with an item."""
    out = []
    for ln in sorted(lines, key=lambda l: l["box"][0]):
        best, score = None, 0.5
        for row in out:
            last = row[-1]["box"]
            if last[0] >= ln["box"][2]:
                continue
            s = _overlap(last, ln["box"])
            if s > score:
                best, score = row, s
        if best is None:
            out.append([ln])
        else:
            best.append(ln)
    out.sort(key=lambda r: sum((l["box"][1] + l["box"][3]) / 2 for l in r) / len(r))
    return "\n".join("  ".join(i["text"] for i in r) for r in out)


def ocr(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not an image")
    with LOCK:
        t = time.perf_counter()
        r = ENGINE(img)
        if GPU:
            torch.cuda.synchronize()
        ms = round((time.perf_counter() - t) * 1000, 1)
    lines = []
    for box, txt, score in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        lines.append({"text": txt, "box": [round(float(min(xs))), round(float(min(ys))), round(float(max(xs))),
                                           round(float(max(ys)))], "score": round(float(score), 3)})
    return {"lines": lines, "text": rows(lines), "ms": ms, "device": DEVICE}


class H(BaseHTTPRequestHandler):
    def _json(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"ok": True, "device": DEVICE})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ocr":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            self._json(200, ocr(self.rfile.read(n)))
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    # Warm-up: the first GPU pass compiles kernels (~30 s); do it before answering health.
    blank = np.full((800, 600, 3), 255, np.uint8)
    cv2.putText(blank, "TOTAL 12.50", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    for _ in range(3):
        ocr(cv2.imencode(".jpg", blank)[1].tobytes())
    port = int(os.environ.get("PORT", "8000"))
    print(f"OCR on {DEVICE}, warm, listening on :{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
