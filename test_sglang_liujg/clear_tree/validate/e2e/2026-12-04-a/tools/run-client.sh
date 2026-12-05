#!/usr/bin/env bash
# RSTeller client for 2026-12-04-a. Run inside the NPU container.
set -euo pipefail
conc=${1:?concurrency}
out=${2:?output directory}
mkdir -p "$out"
exec > "$out/client.stdout" 2>&1
echo "client_start conc=$conc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/mnt/user/liujg/sglang/python:${PYTHONPATH:-}"
cd /mnt/user/liujg/sglang/test_sglang_liujg/evaluation
exec python3 -B eval_spectre_rsteller_serving.py \
  --host 127.0.0.1 --port 30000 \
  --data-file /mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json \
  --img-dir /mnt/user/liujg/Downloads/test_RSTeller \
  --max-items 20 --max-new-tokens 1024 \
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 \
  --flush-cache --skip-metrics \
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
