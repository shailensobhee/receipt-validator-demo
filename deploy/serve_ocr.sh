#!/bin/bash
# Starts the OCR service (ocr/server.py: RapidOCR PP-OCRv6 on the GPU via PyTorch/ROCm) on 127.0.0.1:8106.
# It runs inside the vLLM ROCm image, which already carries PyTorch for ROCm; rapidocr is installed once into
# $OCR_DIR/pkgs (a host directory), so restarts are quick. The first start warms the GPU kernels (~30-60 s).
#
# Every receipt photo has its own size, so the detector meets new convolution shapes. MIOpen FIND_MODE=FAST picks
# kernels without exhaustive benchmarking; even so, a never-seen shape cost ~1.2 s once on MI300X, then ~170 ms
# (measured 2026-11-18), so the demo server pushes every demo image through OCR at start (app/server.py warm_up).
# Environment: DOCKER, GPU (default 0), IMAGE (default vllm/vllm-openai-rocm:v0.34.0), OCR_DIR (default /scratch/ocr)
set -euo pipefail
cd "$(dirname "$0")/.."
DOCKER="${DOCKER:-docker}"
IMAGE="${IMAGE:-vllm/vllm-openai-rocm:v0.34.0}"
OCR_DIR="${OCR_DIR:-/scratch/ocr}"
NAME=rid-ocr
mkdir -p "$OCR_DIR"
$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
$DOCKER run -d --name "$NAME" \
  --device /dev/kfd --device /dev/dri --group-add video --ipc host \
  --security-opt seccomp=unconfined --security-opt label=disable \
  -e HIP_VISIBLE_DEVICES="${GPU:-0}" -e PYTHONPATH=/root/.ocr/pkgs -e PORT=8000 \
  -e MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}" -e MIOPEN_USER_DB_PATH=/root/.ocr/miopen -e MIOPEN_CUSTOM_CACHE_DIR=/root/.ocr/miopen \
  -v "$OCR_DIR:/root/.ocr" -v "$PWD/ocr:/app:ro" \
  -p 127.0.0.1:8106:8000 \
  --entrypoint bash "$IMAGE" -c \
  '[ -d /root/.ocr/pkgs/rapidocr ] || pip install -q --target /root/.ocr/pkgs "rapidocr==3.10.0" pyclipper shapely; exec python3 /app/server.py' >/dev/null
echo "started $NAME (RapidOCR on the GPU) on 127.0.0.1:8106"
