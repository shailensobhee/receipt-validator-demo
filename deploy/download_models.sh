#!/bin/bash
# Downloads the demo's models (resumable): Qwen/Qwen3.8-27B (~52 GB), Qwen/Qwen3.5-9B (~19 GB), Qwen/Qwen3.5-4B (~9 GB)
# into the Hugging Face cache, read by deploy/serve_llm.sh, and vllm-sr/d3-flash into deploy/models/model-runtime (the
# Router's model runtime cache; it downloads it there itself on first start if missing).
# Environment: HF_HOME (default $HOME/.cache/huggingface), HF (path of the hf CLI, default .venv/bin/hf or hf on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
unset HF_HUB_OFFLINE
HF="${HF:-}"
if [ -z "$HF" ]; then
  if [ -x .venv/bin/hf ]; then HF=.venv/bin/hf; elif command -v hf >/dev/null; then HF=hf; fi
fi
[ -n "$HF" ] || { echo "the hf CLI is missing: .venv/bin/pip install huggingface_hub" >&2; exit 1; }
for m in Qwen/Qwen3.8-27B Qwen/Qwen3.5-9B Qwen/Qwen3.5-4B; do
  echo "== $m -> $HF_HOME/hub"; "$HF" download "$m"
done
echo "== vllm-sr/d3-flash -> deploy/models/model-runtime"
mkdir -p deploy/models/model-runtime
"$HF" download vllm-sr/d3-flash --cache-dir deploy/models/model-runtime
