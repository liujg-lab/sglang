#!/usr/bin/env bash
# One formal cell. Grading stays off; the local container rescores the JSONL.
set -euo pipefail
trial=${1:?trial}; dataset=${2:?dataset}; conc=${3:?concurrency}; items=${4:?items}; tokens=${5:?max-new-tokens}; out=${6:?output directory}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
id=${trial%r}
case "$id" in 0[1-6]) ;; *) exit 2 ;; esac
case "$dataset" in gsm8k|math500) ;; *) exit 2 ;; esac
case "$conc" in 1) ;; *) exit 2 ;; esac
[[ $items == 500 ]] || exit 2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
common=(--host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items 500 --max-concurrency "$conc"
  --temperature 0 --request-rate inf --timeout 600 --flush-cache --skip-grading
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv")
if [[ $dataset == gsm8k ]]; then
  [[ $tokens == 1024 ]] || exit 2
  exec python3 -B eval_spectre_gsm8k_serving.py "${common[@]}" --max-new-tokens 1024 --num-shots 4 \
    --data-file /mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl \
    --train-file /mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
fi
[[ $tokens == 2048 ]] || exit 2
exec python3 -B eval_spectre_math500_serving.py "${common[@]}" --max-new-tokens 2048 --num-shots 0 \
  --data-file /mnt/user/liujg/Downloads/MATH-500/test.jsonl
