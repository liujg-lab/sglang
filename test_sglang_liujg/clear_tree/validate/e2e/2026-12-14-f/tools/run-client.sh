#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}; dataset=${4:?dataset}; items=${5:?items}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
id=${trial%r}
case "$id:$dataset:$conc:$items" in
  01:rsteller:1:100|02:rsteller:1:100|03:rsteller:1:100|04:rsteller:1:100|\
  05:rsteller:1:100|06:rsteller:1:100|07:rsteller:1:100|08:rsteller:1:100|\
  09:rsteller:4:100|10:rsteller:4:100|11:rsteller:4:100|12:rsteller:4:100|\
  13:rsteller:4:100|14:rsteller:4:100|15:rsteller:4:100|16:rsteller:4:100|\
  17:rsteller:4:100|18:rsteller:4:100|19:rsteller:4:100|20:rsteller:4:100|\
  21:rsteller:1:100|22:rsteller:1:100|23:rsteller:1:100|24:rsteller:1:100|\
  25:rsteller:1:100|26:rsteller:1:100|27:rsteller:1:100|28:rsteller:1:100|\
  29:rsteller:4:100|30:rsteller:4:100|31:rsteller:4:100|32:rsteller:4:100|\
  33:rsteller:4:100|34:rsteller:4:100|35:rsteller:4:100|36:rsteller:4:100|\
  37:gsm8k:1:100|38:alpaca:1:100|39:mtbench:1:80|40:humaneval:1:100|\
  41:rsteller:1:100|42:watercaption:1:100|\
  43:gsm8k:4:100|44:alpaca:4:100|45:mtbench:4:80|46:humaneval:4:100|\
  47:rsteller:4:100|48:watercaption:4:100) ;;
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
exec python3 -B eval_spectre_textbench_serving.py --dataset "$dataset" "${common[@]}"
