#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}; dataset=${4:?dataset}; items=${5:?items}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
id=${trial%r}
case "$id:$dataset:$conc:$items" in
  01:gsm8k:4:100|02:alpaca:4:100|03:mtbench:4:80|04:humaneval:4:100|\
  05:rsteller:4:100|06:watercaption:4:100|07:humaneval:4:100|\
  08:humaneval:1:100|09:humaneval:1:100|10:humaneval:1:100|11:humaneval:1:100|\
  12:gsm8k:1:100|13:gsm8k:1:100|14:gsm8k:1:100|15:gsm8k:1:100|\
  16:humaneval:4:100|17:humaneval:4:100|18:humaneval:4:100|19:humaneval:4:100|\
  20:gsm8k:4:100|21:gsm8k:4:100|22:gsm8k:4:100|23:gsm8k:4:100|\
  24:gsm8k:1:100|25:alpaca:1:100|26:mtbench:1:80|27:humaneval:1:100|\
  28:rsteller:1:100|29:watercaption:1:100|\
  30:gsm8k:4:100|31:alpaca:4:100|32:mtbench:4:80|33:humaneval:4:100|34:humaneval:4:100|\
  35:gsm8k:1:100|36:alpaca:1:100|37:mtbench:1:80|38:humaneval:1:100|\
  39:gsm8k:4:100|40:alpaca:4:100|41:mtbench:4:80|42:humaneval:4:100|43:humaneval:4:100|\
  44:gsm8k:1:100|45:alpaca:1:100|46:mtbench:1:80|47:humaneval:1:100) ;;
  *) exit 2 ;;
esac
gsm8k_test=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl
gsm8k_train=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
text_root=/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval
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
export CT_TEXT_ROOT="$text_root"
exec python3 -B eval_spectre_textbench_serving.py --dataset "$dataset" "${common[@]}"
