#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; kind=${2:?official}; conc=${3:?concurrency}; items=${4:?items}; tokens=${5:?max-new-tokens}; out=${6:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
case "$trial:$kind:$conc" in
  01:official:1|02:official:1|03:official:1|04:official:1|05:official:1|06:official:1|07:official:1|08:official:1|09:official:1|10:official:1|11:official:1|12:official:4|13:official:4|14:official:4|15:official:4|16:official:4|17:official:4|18:official:4|19:official:4|20:official:4|21:official:4|22:official:4) ;;
  *) exit 2 ;;
esac
case "$items:$tokens" in
  100:1024) ;;
  *) exit 2 ;;
esac
img=/mnt/user/liujg/Downloads/test_RSTeller
data=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
exec python3 -B eval_spectre_rsteller_serving.py --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" \
  --data-file "$data" --img-dir "$img" --max-items "$items" --max-new-tokens "$tokens" \
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache --skip-metrics \
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
