#!/bin/bash
# Brings the whole demo up on one AMD Instinct MI300X: the Qwen fleet (Qwen3.8-27B, Qwen3.5-9B, Qwen3.5-4B as vLLM
# containers), the vllm-sr Router with d3-flash, then the demo server (./start_server.sh --bg) pointed at the local
# Router. Takes ~10-20 minutes, most of it model loading. Re-running is safe: parts already up and healthy are left alone.
#
# Environment (all optional): DOCKER ("sudo docker" where Docker needs sudo), VLLM_SR (vllm-sr CLI path), GPU (index,
# default 0), HF_HOME, HOST/PORT (demo server, default 127.0.0.1:8601), GPU_USD_PER_HOUR, GPU_UTIL_LARGE /
# GPU_UTIL_MEDIUM / GPU_UTIL_SMALL (vLLM memory shares, default 0.40 / 0.14 / 0.10).
set -euo pipefail
cd "$(dirname "$0")/.."
source deploy/common.sh
UTIL_LARGE="${GPU_UTIL_LARGE:-0.40}"    # Qwen3.8-27B (BF16 ~54 GB) plus its KV cache
UTIL_MEDIUM="${GPU_UTIL_MEDIUM:-0.14}"  # Qwen3.5-9B (BF16 ~19 GB) plus its KV cache
UTIL_SMALL="${GPU_UTIL_SMALL:-0.10}"    # Qwen3.5-4B (BF16 ~9 GB) plus its KV cache
D3_GIB=40   # rough GPU memory for the Router's d3-flash runtime

say "Checks"
command -v rocm-smi >/dev/null || die "rocm-smi not found: install ROCm first"
$DOCKER info >/dev/null 2>&1 || die "'$DOCKER info' failed: install Docker, or set DOCKER=\"sudo docker\""
command -v "$VLLM_SR" >/dev/null || die "vllm-sr CLI not found at $VLLM_SR (see README.md), or set VLLM_SR"
[ -x .venv/bin/python ] || die ".venv missing: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
[ -f web/index.html ] || die "the UI is not built: cd ui && npm ci && npm run build"
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for m in Qwen--Qwen3.8-27B Qwen--Qwen3.5-9B Qwen--Qwen3.5-4B; do
  [ -d "$HUB/models--$m" ] || die "model $m not in $HUB: run deploy/download_models.sh"
done
touch "$STATE_FILE"
started() { grep -qx "$1" "$STATE_FILE" || echo "$1" >> "$STATE_FILE"; }
declare -A PORTS=([large]=8104 [medium]=8103 [small]=8102) UTILS=([large]=$UTIL_LARGE [medium]=$UTIL_MEDIUM [small]=$UTIL_SMALL)
declare -A NEED
need_router=1
for s in large medium small; do
  NEED[$s]=1
  curl -sf -m 3 "http://127.0.0.1:${PORTS[$s]}/health" >/dev/null && NEED[$s]=0 && echo "qwen-$s already answers on :${PORTS[$s]}, leaving it"
  [ "${NEED[$s]}" = 1 ] && port_busy "${PORTS[$s]}" && die "port ${PORTS[$s]} is in use by something that is not a healthy qwen-$s"
done
curl -sf -m 3 "$ROUTER_URL/v1/models" >/dev/null && need_router=0 && echo "Router already answers at $ROUTER_URL, leaving it"
if [ $need_router = 1 ]; then
  port_busy 8899 && die "port 8899 is in use by something that is not a healthy Router"
  container_exists "$ROUTER_CONTAINER" && die "a vllm-sr Router stack ($ROUTER_CONTAINER) already exists on this host; \
vllm-sr runs one per host. Stop it ('$VLLM_SR stop', or the other demo's deploy/down.sh --all) first."
fi

read -r total free < <(gpu_mem) || die "could not read GPU $GPU memory from rocm-smi"
need=$(awk -v t="$total" -v a="$UTIL_LARGE" -v b="$UTIL_MEDIUM" -v c="$UTIL_SMALL" -v na="${NEED[large]}" \
  -v nb="${NEED[medium]}" -v nc="${NEED[small]}" -v nr="$need_router" -v d="$D3_GIB" \
  'BEGIN{printf "%.0f", t*(a*na + b*nb + c*nc) + nr*d*2^30}')
echo "GPU $GPU: $((free >> 30)) GiB free of $((total >> 30)) GiB, about $((need >> 30)) GiB needed"
[ "$free" -ge "$need" ] || die "not enough free GPU memory. Stop other GPU work, or lower the GPU_UTIL_* shares."

$DOCKER network inspect vllm-sr-network >/dev/null 2>&1 || $DOCKER network create vllm-sr-network >/dev/null

# One vLLM server at a time: each measures the GPU's free memory while it loads, so two loading together on one GPU
# can leave the second with no room for its KV cache.
for s in large medium small; do
  if [ "${NEED[$s]}" = 1 ]; then
    say "Starting qwen-$s (rid-qwen-$s, :${PORTS[$s]}; the first start compiles kernels and takes longer)"
    GPU_UTIL="${UTILS[$s]}" deploy/serve_llm.sh "$s"; started "qwen-$s"
    wait_http "http://127.0.0.1:${PORTS[$s]}/health" 1800 "rid-qwen-$s" "GPU_UTIL_${s^^}" || die "qwen-$s did not come up"
  fi
  echo "qwen-$s ready"
done

if [ $need_router = 1 ]; then
  say "Starting the vllm-sr Router with d3-flash (:8899)"
  need_free $((D3_GIB << 30)) "the Router's d3-flash"
  (cd deploy && "${SR[@]}" serve --config router.yaml --platform rocm --minimal --replace-active-config)
  started router
fi
wait_http "$ROUTER_URL/v1/models" 600 || die "the Router does not answer at $ROUTER_URL"
echo "Router ready"

say "Starting the demo server"
./start_server.sh --bg >/dev/null
started server
wait_http "http://$HOST:$PORT/healthz" 60 || die "demo server did not start; see logs/server.log"
for _ in $(seq 24); do
  health=$(curl -s -m 30 "http://$HOST:$PORT/health")
  case "$health" in *'"ok": true'*|*'"ok":true'*) break ;; esac
  sleep 5
done
echo "health: $health"
case "$health" in *'"ok": true'*|*'"ok":true'*) ;; *) die "health is not ok: the false entry names the part that is down" ;; esac
say "Up. Open http://$HOST:$PORT"
echo "First start on this server? Run deploy/measure.sh once so the comparison uses this GPU's numbers. Next: deploy/smoke_test.sh"
