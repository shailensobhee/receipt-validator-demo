export HF_HOME=/scratch/hf HF_HUB_ENABLE_HF_TRANSFER=0
for m in openai/gpt-oss-20b openai/gpt-oss-120b; do /root/receipt-validator-demo/.venv-sr/bin/hf download $m --exclude "original/*" --exclude "metal/*" > /root/dl-$(basename $m).log 2>&1; echo "DONE $m rc=$?" >> /root/dl-oss.done; done
