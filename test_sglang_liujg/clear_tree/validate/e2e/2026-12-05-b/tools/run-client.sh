#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; dataset=${2:?dataset}; conc=${3:?concurrency}; items=${4:?items}; out=${5:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
case "$trial:$dataset:$conc:$items" in
  01:gsm8k:1:100|02:alpaca:1:100|03:mtbench:1:80|04:humaneval:1:100|\
  05:rsteller:1:100|06:watercaption:1:100|\
  07:gsm8k:4:100|08:alpaca:4:100|09:mtbench:4:80|10:humaneval:4:100|\
  11:rsteller:4:100|12:watercaption:4:100|\
  13:gsm8k:1:100|14:alpaca:1:100|15:mtbench:1:80|16:humaneval:1:100|\
  17:gsm8k:4:100|18:alpaca:4:100|19:mtbench:4:80|20:humaneval:4:100|\
  21:gsm8k:1:100|22:alpaca:1:100|23:mtbench:1:80|24:humaneval:1:100|\
  25:gsm8k:4:100|26:alpaca:4:100|27:mtbench:4:80|28:humaneval:4:100) ;;
  *) exit 2 ;;
esac
gsm8k_test=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl
gsm8k_train=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
rsteller=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
rsteller_img=/mnt/user/liujg/Downloads/test_RSTeller
water=/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json
water_img=/mnt/user/liujg/Downloads/test_WaterCaption
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
common=(--host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items "$items" --max-new-tokens 1024
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv")
if [[ $dataset == gsm8k ]]; then
  exec python3 -B eval_spectre_gsm8k_serving.py "${common[@]}" --data-file "$gsm8k_test" --train-file "$gsm8k_train"
fi
if [[ $dataset == rsteller ]]; then
  exec python3 -B eval_spectre_rsteller_serving.py "${common[@]}" --skip-metrics \
    --data-file "$rsteller" --img-dir "$rsteller_img"
fi
if [[ $dataset == watercaption ]]; then
  exec python3 -B eval_spectre_watercaption_serving.py "${common[@]}" --skip-metrics \
    --data-file "$water" --img-dir "$water_img"
fi
exec python3 -B eval_spectre_textbench_serving.py --dataset "$dataset" "${common[@]}"
