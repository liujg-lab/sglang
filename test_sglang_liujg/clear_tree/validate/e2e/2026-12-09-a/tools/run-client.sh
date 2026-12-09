#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
case "$trial" in
  01|02|03|04|05|06|07|08|09|10|11|12)
    [[ $conc == 4 ]] || exit 2
    exec python3 -B eval_spectre_textbench_serving.py --dataset mtbench \
      --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items 100 --max-new-tokens 1024 \
      --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache \
      --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
    ;;
  13|14|15|16|17|18)
    [[ $conc == 1 ]] || exit 2
    exec python3 -B eval_spectre_gsm8k_serving.py \
      --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items 500 --max-concurrency 1 \
      --temperature 0 --request-rate inf --timeout 600 --flush-cache --skip-grading \
      --max-new-tokens 1024 --num-shots 4 \
      --data-file /mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl \
      --train-file /mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl \
      --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv"
    ;;
  *) exit 2 ;;
esac
