#!/bin/bash
# Droplet setup for receipt-validator-demo (hosted-api branch, local MI300X stack). Logs to /root/setup.log.
set -x
mkdir -p /scratch
mountpoint -q /scratch || mount /dev/vdc1 /scratch
grep -q '/scratch' /etc/fstab || echo '/dev/vdc1 /scratch ext4 defaults,nofail 0 2' >> /etc/fstab
df -h /scratch

# Docker (base image ships without it)
if ! command -v docker >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q ca-certificates curl python3.12-venv
  curl -fsSL https://get.docker.com | sh
fi
mkdir -p /etc/docker /scratch/docker
if ! grep -q scratch /etc/docker/daemon.json 2>/dev/null; then
  echo '{"data-root": "/scratch/docker"}' > /etc/docker/daemon.json
  systemctl restart docker
fi
docker info | grep -i "root dir"
apt-get install -y -q python3.12-venv >/dev/null 2>&1

# pull vLLM image in background of this script
docker pull vllm/vllm-openai-rocm:v0.34.0 > /root/pull.log 2>&1 &

# Repo venv + hf CLI
cd /root/receipt-validator-demo
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
python3 -m venv .venv-sr && .venv-sr/bin/pip install -q --pre vllm-sr
.venv-sr/bin/pip show vllm-sr | head -2

# Models into /scratch/hf
export HF_HOME=/scratch/hf HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
for m in Qwen/Qwen3.8-27B Qwen/Qwen3.5-4B; do
  .venv/bin/hf download "$m" > /root/dl-$(basename $m).log 2>&1 &
done
mkdir -p deploy/models/model-runtime
.venv/bin/hf download vllm-sr/d3-flash --cache-dir deploy/models/model-runtime > /root/dl-d3-flash.log 2>&1 &
wait
du -sh /scratch/hf/hub/* deploy/models/model-runtime/* 2>/dev/null
docker images
echo SETUP_DONE
