#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}; dataset=${4:?dataset}; items=${5:?items}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
case "${trial%r}:$dataset:$conc:$items" in
  0[1-8]:watercaption:1:100|09:mtbench:1:80|1[0-6]:mtbench:1:80) ;;
  *) exit 2 ;;
esac
water=/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json
water_img=/mnt/user/liujg/Downloads/test_WaterCaption
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
common=(--host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items "$items" --max-new-tokens 1024
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv")
if [[ $dataset == watercaption ]]; then
  exec python3 -B eval_spectre_watercaption_serving.py "${common[@]}" --skip-metrics \
    --data-file "$water" --img-dir "$water_img"
fi
export CT_TEXT_ROOT=/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval
exec python3 -B eval_spectre_textbench_serving.py --dataset "$dataset" "${common[@]}"
