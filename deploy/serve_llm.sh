#!/bin/bash
# Starts one Qwen vLLM server of the fleet (ROCm, Docker). Usage: deploy/serve_llm.sh <small|medium|large>
#
#   small   Qwen/Qwen3.5-4B    127.0.0.1:8102  easy receipts, and the re-upload message (text only)
#   medium  Qwen/Qwen3.5-9B    127.0.0.1:8103  fairly easy receipts
#   large   Qwen/Qwen3.8-27B   127.0.0.1:8104  hard or borderline receipts; also the "everything on the biggest model"
#                                              baseline
#
# All three read images (Qwen3_5ForConditionalGeneration, vision built in). Thinking is off (the Router's decisions set
# use_reasoning: false too). The container joins the vllm-sr-network Docker network when it exists, so the Router
# reaches it by container name (rid-qwen-<size>, as in deploy/router.yaml). Models are read from the Hugging Face
# cache, offline (run deploy/download_models.sh first).
#
# Environment:
#   DOCKER     docker command (default "docker")
#   HF_HOME    Hugging Face cache root (default $HOME/.cache/huggingface)
#   GPU_UTIL   vLLM --gpu-memory-utilization, a share of the whole GPU (default 0.40 large, 0.14 medium, 0.10 small)
#   GPU        which GPU to use (HIP_VISIBLE_DEVICES inside the container, default 0)
#   AITER      AMD AITER kernels, 1 or 0 (default 1)
#   IMAGE      vLLM image (default vllm/vllm-openai-rocm:v0.35.0)
set -euo pipefail
DOCKER="${DOCKER:-docker}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
IMAGE="${IMAGE:-vllm/vllm-openai-rocm:v0.35.0}"
NETWORK=vllm-sr-network

case "${1:-}" in
  small)  MODEL=Qwen/Qwen3.5-4B;  PORT=8102; UTIL="${GPU_UTIL:-0.10}" ;;
  medium) MODEL=Qwen/Qwen3.5-9B;  PORT=8103; UTIL="${GPU_UTIL:-0.14}" ;;
  large)  MODEL=Qwen/Qwen3.8-27B; PORT=8104; UTIL="${GPU_UTIL:-0.40}" ;;
  *) echo "usage: $0 <small|medium|large>" >&2; exit 2 ;;
esac
NAME="rid-qwen-$1"

[ -d "$HF_HOME/hub" ] || { echo "no Hugging Face cache at $HF_HOME/hub; run deploy/download_models.sh first" >&2; exit 1; }
NET=()
if $DOCKER network inspect "$NETWORK" >/dev/null 2>&1; then NET=(--network "$NETWORK"); fi

$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
$DOCKER run -d --name "$NAME" \
  --device /dev/kfd --device /dev/dri --group-add video --ipc host \
  --security-opt seccomp=unconfined --security-opt label=disable \
  "${NET[@]}" \
  -e HF_HUB_OFFLINE=1 -e VLLM_ROCM_USE_AITER="${AITER:-1}" -e HIP_VISIBLE_DEVICES="${GPU:-0}" \
  -v "$HF_HOME:/root/.cache/huggingface:ro" \
  -p "127.0.0.1:$PORT:8000" \
  "$IMAGE" "$MODEL" \
  --served-model-name "qwen-$1" --max-model-len 32768 --max-num-seqs 16 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --gpu-memory-utilization "$UTIL" --seed 0 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' >/dev/null
echo "started $NAME ($MODEL) on 127.0.0.1:$PORT, gpu-memory-utilization $UTIL${NET:+, on $NETWORK}"
