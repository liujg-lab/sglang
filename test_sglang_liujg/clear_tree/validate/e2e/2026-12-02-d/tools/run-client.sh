#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; kind=${2:?smoke or official}; conc=${3:?concurrency}; items=${4:?items}; tokens=${5:?max-new-tokens}; out=${6:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
img=/mnt/user/liujg/Downloads/test_RSTeller
case "$trial:$kind:$conc:$items:$tokens" in
  00:smoke:1:1:128)
    data=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_tune_101_150.json
    ;;
  01:official:1:100:1024|02:official:1:100:1024|03:official:1:100:1024|04:official:1:100:1024|05:official:4:100:1024|06:official:4:100:1024|07:official:4:100:1024|08:official:4:100:1024)
    data=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
    ;;
  *) exit 2 ;;
esac
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
exec python3 -B eval_spectre_rsteller_serving.py --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" \
  --data-file "$data" --img-dir "$img" --max-items "$items" --max-new-tokens "$tokens" \
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache --skip-metrics \
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
