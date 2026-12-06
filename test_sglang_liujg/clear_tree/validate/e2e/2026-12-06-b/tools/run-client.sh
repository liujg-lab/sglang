#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; kind=${2:?official}; conc=${3:?concurrency}; items=${4:?items}; tokens=${5:?max-new-tokens}; out=${6:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
[[ $kind == official ]] || exit 2
n=$((10#$trial))
case "$conc" in
  1) [[ $n -ge 1 && $n -le 32 ]] || exit 2 ;;
  4) [[ $n -ge 33 && $n -le 64 ]] || exit 2 ;;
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
