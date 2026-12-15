#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}; dataset=${4:?dataset}; items=${5:?items}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
id=${trial%r}
num=$((10#$id))
if [[ $dataset != rsteller || $items != 100 || ( $conc != 1 && $conc != 4 ) || $num -lt 1 || $num -gt 42 ]]; then
  exit 2
fi
rsteller=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
rsteller_img=/mnt/user/liujg/Downloads/test_RSTeller
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
exec python3 -B eval_spectre_rsteller_serving.py \
  --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items "$items" --max-new-tokens 1024 \
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache \
  --skip-metrics --data-file "$rsteller" --img-dir "$rsteller_img" \
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
