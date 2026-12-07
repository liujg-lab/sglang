#!/usr/bin/env bash
# 2026-12-07-a client. One dataset per call. No credentials.
set -euo pipefail
trial=${1:?trial}; dataset=${2:?dataset}; conc=${3:?concurrency}; out=${4:?output directory}
: "${CT_CLIENT_DIR:?}" "${CT_TEXT_ROOT:?}" "${CT_GSM8K_TEST:?}" "${CT_GSM8K_TRAIN:?}"
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}"
case "$trial:$dataset:$conc" in
  01:mtbench:1|02:alpaca:1|03:gsm8k:1|04:humaneval:1|\
  05:mtbench:4|06:alpaca:4|07:gsm8k:4|08:humaneval:4|\
  09:mtbench:1|10:alpaca:1|11:gsm8k:1|12:humaneval:1|\
  13:mtbench:4|14:alpaca:4|15:gsm8k:4|16:humaneval:4) ;;
  *) exit 2 ;;
esac
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
cd "$CT_CLIENT_DIR"
common=(--host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items 100 --max-new-tokens 1024
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv")
if [[ $dataset == gsm8k ]]; then
  exec python3 -B eval_spectre_gsm8k_serving.py "${common[@]}" \
    --data-file "$CT_GSM8K_TEST" --train-file "$CT_GSM8K_TRAIN"
fi
exec python3 -B eval_spectre_textbench_serving.py --dataset "$dataset" "${common[@]}"
