#!/usr/bin/env bash
# One formal client trial inside the NPU container. Warmup is inside the client.
set -euo pipefail
dataset=${1:?dataset}
conc=${2:?concurrency}
outdir=${3:?outdir}
root=/mnt/user/liujg/e2e-2026-11-29-c/tools
gsm8k_test=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl
gsm8k_train=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
mkdir -p "$outdir"
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
common=(--host 127.0.0.1 --port 30000 --max-items 100 --max-concurrency "$conc"
  --max-new-tokens 1024 --temperature 0 --request-rate inf --flush-cache
  --output-jsonl "$outdir/client.jsonl" --output-csv "$outdir/client.csv")
if [[ $dataset == gsm8k ]]; then
  exec python3 -B "$root/eval_spectre_gsm8k_serving.py" \
    "${common[@]}" --data-file "$gsm8k_test" --train-file "$gsm8k_train"
fi
exec python3 -B "$root/eval_spectre_textbench_serving.py" --dataset "$dataset" "${common[@]}"
