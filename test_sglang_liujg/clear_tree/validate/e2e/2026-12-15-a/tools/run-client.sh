#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}; dataset=${4:?dataset}; items=${5:?items}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
id=${trial%r}
case "$id:$dataset:$conc:$items" in
  01:gsm8k:1:100|02:alpaca:1:100|03:mtbench:1:80|04:humaneval:1:100|\
  05:gsm8k:4:100|06:alpaca:4:100|07:mtbench:4:80|08:humaneval:4:100) ;;
  *) exit 2 ;;
esac
gsm8k_test=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl
gsm8k_train=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
common=(--host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items "$items" --max-new-tokens 1024
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv")
if [[ $dataset == gsm8k ]]; then
  exec python3 -B eval_spectre_gsm8k_serving.py "${common[@]}" --data-file "$gsm8k_test" --train-file "$gsm8k_train"
fi
exec python3 -B eval_spectre_textbench_serving.py --dataset "$dataset" "${common[@]}"
