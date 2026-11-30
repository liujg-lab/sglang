#!/usr/bin/env bash
# One formal client trial inside the NPU container. Warmup is inside the client.
set -euo pipefail
kind=${1:?kind}
conc=${2:?concurrency}
outdir=${3:?outdir}
root=/mnt/user/liujg/e2e-2026-11-30-a/tools
mix=/mnt/user/liujg/e2e-2026-11-30-a/data/sr_tune_mix10.jsonl
gsm8k_test=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl
gsm8k_train=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
mkdir -p "$outdir"
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
common=(--host 127.0.0.1 --port 30000 --max-concurrency "$conc"
  --max-new-tokens 1024 --temperature 0 --request-rate inf --flush-cache
  --output-jsonl "$outdir/client.jsonl" --output-csv "$outdir/client.csv")
if [[ $kind == mix ]]; then
  exec python3 -B "$root/eval_spectre_sr_tune_mix_serving.py" \
    "${common[@]}" --max-items 40 --data-file "$mix"
fi
if [[ $kind == gsm8k ]]; then
  exec python3 -B "$root/eval_spectre_gsm8k_serving.py" \
    "${common[@]}" --max-items 100 --data-file "$gsm8k_test" --train-file "$gsm8k_train"
fi
exec python3 -B "$root/eval_spectre_textbench_serving.py" \
  --dataset "$kind" "${common[@]}" --max-items 100
