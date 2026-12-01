#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; kind=${2:?tune or official}; conc=${3:?concurrency}; items=${4:?items}; tokens=${5:?max-new-tokens}; out=${6:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
case "$trial:$kind:$conc" in
  00:tune:1|01:tune:1|02:tune:1|03:tune:1|04:tune:1|05:tune:1|06:tune:1|07:tune:1|08:tune:1|09:tune:1|\
  10:tune:4|11:tune:4|12:tune:4|13:tune:4|14:tune:4|15:tune:4|16:official:1|17:official:4) ;;
  *) exit 2 ;;
esac
case "$items:$tokens" in
  1:128|50:1024|100:1024) ;;
  *) exit 2 ;;
esac
img=/mnt/user/liujg/Downloads/test_RSTeller
if [[ $kind == tune ]]; then
  data=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_tune_101_150.json
else
  data=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
exec python3 -B eval_spectre_rsteller_serving.py --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" \
  --data-file "$data" --img-dir "$img" --max-items "$items" --max-new-tokens "$tokens" \
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache --skip-metrics \
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
