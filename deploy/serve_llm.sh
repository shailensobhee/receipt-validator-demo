#!/bin/bash
# Starts one gpt-oss vLLM server (ROCm, Docker) for the receipt intake demo. Usage: deploy/serve_llm.sh <oss20b|oss120b>
#
#   oss20b   openai/gpt-oss-20b   127.0.0.1:8102  easy receipts and the re-upload message (text in, text out)
#   oss120b  openai/gpt-oss-120b  127.0.0.1:8104  hard receipts; also the "everything on 120b" baseline
#
# Both are text-only: the OCR service (deploy/serve_ocr.sh) turns the photo into text first. MXFP4 weights as
# published by OpenAI. The container joins the vllm-sr-network Docker network when it exists, so the Router reaches it
# by container name (rid-oss20b / rid-oss120b, as in deploy/router.yaml). Models are read from the Hugging Face cache,
# offline (run deploy/download_models.sh first).
#
# Environment:
#   DOCKER     docker command (default "docker")
#   HF_HOME    Hugging Face cache root (default $HOME/.cache/huggingface)
#   GPU_UTIL   vLLM --gpu-memory-utilization (default 0.50 for oss120b, 0.20 for oss20b)
#   GPU        which GPU to use (HIP_VISIBLE_DEVICES inside the container, default 0)
#   IMAGE      vLLM image (default vllm/vllm-openai-rocm:v0.34.0)
set -euo pipefail
DOCKER="${DOCKER:-docker}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
IMAGE="${IMAGE:-vllm/vllm-openai-rocm:v0.34.0}"
NETWORK=vllm-sr-network

case "${1:-}" in
  oss20b)  MODEL=openai/gpt-oss-20b;  PORT=8102; UTIL="${GPU_UTIL:-0.20}" ;;
  oss120b) MODEL=openai/gpt-oss-120b; PORT=8104; UTIL="${GPU_UTIL:-0.50}" ;;
  *) echo "usage: $0 <oss20b|oss120b>" >&2; exit 2 ;;
esac
NAME="rid-$1"

[ -d "$HF_HOME/hub" ] || { echo "no Hugging Face cache at $HF_HOME/hub; run deploy/download_models.sh first" >&2; exit 1; }
NET=()
if $DOCKER network inspect "$NETWORK" >/dev/null 2>&1; then NET=(--network "$NETWORK"); fi

$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
$DOCKER run -d --name "$NAME" \
  --device /dev/kfd --device /dev/dri --group-add video --ipc host \
  --security-opt seccomp=unconfined --security-opt label=disable \
  "${NET[@]}" \
  -e HF_HUB_OFFLINE=1 -e HIP_VISIBLE_DEVICES="${GPU:-0}" \
  -v "$HF_HOME:/root/.cache/huggingface:ro" \
  -p "127.0.0.1:$PORT:8000" \
  "$IMAGE" "$MODEL" \
  --served-model-name "$1" --max-model-len 32768 --max-num-seqs 32 \
  --gpu-memory-utilization "$UTIL" --seed 0 \
  --reasoning-parser openai_gptoss >/dev/null
echo "started $NAME ($MODEL) on 127.0.0.1:$PORT, gpu-memory-utilization $UTIL${NET:+, on $NETWORK}"
