#!/bin/bash
# Re-measures this server's "everything on the biggest model" numbers for the comparison panel: Qwen3.8-27B reads every
# demo image, one at a time, cold (bench/baseline_large.py -> data/demo/baseline.json, with the GPU it ran on). Run once
# on every new server, and again after changing GPU, models, vLLM settings or the demo set. Nothing else should use
# the GPU meanwhile. The server re-reads the file per request, so no restart is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
source deploy/common.sh
curl -sf -m 3 "$ROUTER_URL/v1/models" >/dev/null || die "the Router does not answer at $ROUTER_URL (run deploy/up.sh)"
say "Qwen3.8-27B baseline on the demo images"
ROUTER_URL="$ROUTER_URL" .venv/bin/python -I bench/baseline_large.py
