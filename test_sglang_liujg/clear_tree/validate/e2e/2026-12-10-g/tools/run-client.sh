#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
case "$trial" in
  01|02|03|04|05|06|07|08|09|10|11|12) ;;
  *) exit 2 ;;
esac
[[ $conc == 4 ]] || exit 2
img=/mnt/user/liujg/Downloads/test_RSTeller
data=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
exec python3 -B eval_spectre_rsteller_serving.py --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" \
  --data-file "$data" --img-dir "$img" --max-items 100 --max-new-tokens 1024 \
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache --skip-metrics \
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
