#!/bin/bash
# Brings the whole demo up on one AMD Instinct GPU: gpt-oss-120b and gpt-oss-20b (vLLM containers), the GPU OCR
# service, the vllm-sr Router with d3-flash, then the demo server (./start_server.sh --bg). Run from anywhere; takes ~5-15 minutes, most of it model
# loading. Re-running is safe: parts that are already up and healthy are left alone.
#
# Environment (all optional): DOCKER ("sudo docker" where Docker needs sudo), VLLM_SR (vllm-sr CLI path),
# GPU (GPU index, default 0), HF_HOME, HOST/PORT (demo server, default 127.0.0.1:8601), GPU_USD_PER_HOUR,
# plus GPU_UTIL_120B / GPU_UTIL_20B (vLLM memory shares, default 0.50 / 0.18).
set -euo pipefail
cd "$(dirname "$0")/.."
source deploy/common.sh
UTIL_120B="${GPU_UTIL_120B:-0.50}"   # gpt-oss-120b (MXFP4 ~65 GB) plus its KV cache
UTIL_20B="${GPU_UTIL_20B:-0.18}"     # gpt-oss-20b (MXFP4 ~14 GB) plus its KV cache
D3_GIB=40   # rough GPU memory for the Router's d3-flash runtime (9B weights ~18 GB plus working memory)
OCR_GIB=4   # the OCR service (PP-OCRv6 mobile on PyTorch)

say "Checks"
command -v rocm-smi >/dev/null || die "rocm-smi not found: install ROCm (the AMD GPU driver stack) first"
$DOCKER info >/dev/null 2>&1 || die "'$DOCKER info' failed: install Docker, or set DOCKER=\"sudo docker\" if it needs sudo"
command -v "$VLLM_SR" >/dev/null || die "vllm-sr CLI not found at $VLLM_SR (see README.md: python3 -m venv .venv-sr ...), or set VLLM_SR"
[ -x .venv/bin/python ] || die ".venv missing: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for m in openai--gpt-oss-120b openai--gpt-oss-20b; do
  [ -d "$HUB/models--$m" ] || die "model $m not in $HUB: run deploy/download_models.sh"
done
touch "$STATE_FILE"
started() { grep -qx "$1" "$STATE_FILE" || echo "$1" >> "$STATE_FILE"; }

need_120b=1; need_20b=1; need_router=1
need_ocr=1
curl -sf -m 3 http://127.0.0.1:8104/health >/dev/null && need_120b=0 && echo "gpt-oss-120b already answers on :8104, leaving it"
curl -sf -m 3 http://127.0.0.1:8102/health >/dev/null && need_20b=0 && echo "gpt-oss-20b already answers on :8102, leaving it"
curl -sf -m 3 http://127.0.0.1:8106/health >/dev/null && need_ocr=0 && echo "OCR already answers on :8106, leaving it"
curl -sf -m 3 "$ROUTER_URL/v1/models" >/dev/null && need_router=0 && echo "Router already answers at $ROUTER_URL, leaving it"
[ $need_120b = 1 ] && port_busy 8104 && die "port 8104 is in use by something that is not a healthy gpt-oss-120b"
[ $need_20b = 1 ] && port_busy 8102 && die "port 8102 is in use by something that is not a healthy gpt-oss-20b"
[ $need_ocr = 1 ] && port_busy 8106 && die "port 8106 is in use by something that is not a healthy OCR service"
if [ $need_router = 1 ]; then
  port_busy 8899 && die "port 8899 is in use by something that is not a healthy Router"
  container_exists "$ROUTER_CONTAINER" && die "a vllm-sr Router stack ($ROUTER_CONTAINER) already exists on this host; \
vllm-sr runs one per host. Stop it ('$VLLM_SR stop') if it is not needed, or reuse it with deploy/router.yaml's models added."
fi

# Free GPU memory: vLLM's --gpu-memory-utilization is a share of the whole GPU, and the Router needs room for d3-flash.
read -r total free < <(gpu_mem) || die "could not read GPU $GPU memory from rocm-smi"
need=$(awk -v t="$total" -v a="$UTIL_120B" -v b="$UTIL_20B" -v n120="$need_120b" -v n20="$need_20b" -v nr="$need_router" -v d="$D3_GIB" \
  -v no="$need_ocr" -v o="$OCR_GIB" 'BEGIN{printf "%.0f", t*(a*n120 + b*n20) + nr*d*2^30 + no*o*2^30}')
echo "GPU $GPU ($(.venv/bin/python -I -c 'import sys; sys.path.insert(0, "app"); import gpuinfo; print(gpuinfo.gpu_name())' 2>/dev/null || echo unknown)):" \
  "$((free >> 30)) GiB free of $((total >> 30)) GiB, about $((need >> 30)) GiB needed"
[ "$free" -ge "$need" ] || die "not enough free GPU memory. Stop other GPU work, or lower GPU_UTIL_120B/GPU_UTIL_20B (less KV cache)."

# The Router reaches the vLLM containers by name on this network; vllm-sr reuses it when it exists.
$DOCKER network inspect vllm-sr-network >/dev/null 2>&1 || $DOCKER network create vllm-sr-network >/dev/null

# One vLLM server at a time: each measures the GPU's free memory while it loads, so two loading together on one GPU
# can leave the second with no room for its KV cache ("Engine core initialization failed").
if [ $need_120b = 1 ]; then
  say "Starting gpt-oss-120b (rid-oss120b, :8104; ~3-5 minutes, the first start compiles kernels and takes longer)"
  GPU_UTIL="$UTIL_120B" deploy/serve_llm.sh oss120b; started oss120b
  wait_http http://127.0.0.1:8104/health 1800 rid-oss120b GPU_UTIL_120B || die "gpt-oss-120b did not come up"
fi
echo "gpt-oss-120b ready"
if [ $need_20b = 1 ]; then
  say "Starting gpt-oss-20b (rid-oss20b, :8102; ~2-3 minutes)"
  need_free "$(awk -v t="$total" -v b="$UTIL_20B" -v nr="$need_router" -v d="$D3_GIB" 'BEGIN{printf "%.0f", t*b + nr*d*2^30}')" \
    "gpt-oss-20b$([ "$need_router" = 1 ] && echo " and the Router's d3-flash")"
  GPU_UTIL="$UTIL_20B" deploy/serve_llm.sh oss20b; started oss20b
  wait_http http://127.0.0.1:8102/health 1800 rid-oss20b GPU_UTIL_20B || die "gpt-oss-20b did not come up"
fi
echo "gpt-oss-20b ready"
if [ $need_ocr = 1 ]; then
  say "Starting the OCR service (rid-ocr, :8106; the first start installs RapidOCR, ~1-2 minutes)"
  deploy/serve_ocr.sh; started ocr
  wait_http http://127.0.0.1:8106/health 600 rid-ocr || die "the OCR service did not come up"
fi
echo "OCR ready"

if [ $need_router = 1 ]; then
  say "Starting the vllm-sr Router with d3-flash (:8899; the first start downloads and compiles, up to ~30 minutes)"
  need_free $((D3_GIB << 30)) "the Router's d3-flash"
  # Run from deploy/: vllm-sr keeps its state (.vllm-sr/) and model cache (models/) next to the config file.
  (cd deploy && "${SR[@]}" serve --config router.yaml --platform rocm --minimal --replace-active-config)
  started router
fi
wait_http "$ROUTER_URL/v1/models" 300 || die "the Router does not answer at $ROUTER_URL"
echo "Router ready"

say "Starting the demo server"
curl -sf -m 3 "http://$HOST:$PORT/health" >/dev/null && echo "demo server already running on $HOST:$PORT (restarting it)"
./start_server.sh --bg >/dev/null
started server
wait_http "http://$HOST:$PORT/health" 60 || die "demo server did not start; see logs/server.log"
# The server probes every part through the Router (a tiny image to D3, a word to each gpt-oss, the OCR health); allow a few rounds.
for _ in $(seq 12); do
  health=$(curl -s -m 30 "http://$HOST:$PORT/health")
  case "$health" in *'"ok": true'*|*'"ok":true'*) break ;; esac
  sleep 5
done
echo "health: $health"
case "$health" in *'"ok": true'*|*'"ok":true'*) ;; *) die "health is not ok: the false entry names the part that is down" ;; esac

say "Up. Open http://$HOST:$PORT (from a laptop: ssh -L $PORT:localhost:$PORT <user>@<this server>)"
echo "First start on this server? Run deploy/measure.sh once (~2 min) so the "everything on gpt-oss-120b" comparison uses this GPU's numbers."
echo "Next: deploy/smoke_test.sh"
