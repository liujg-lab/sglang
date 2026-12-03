#!/usr/bin/env bash
# One client trial inside the NPU container. Warmup is inside the client.
set -euo pipefail
kind=${1:?kind}
conc=${2:?concurrency}
outdir=${3:?outdir}
root=/mnt/user/liujg/e2e-2026-12-03-a/tools
rsteller=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
rsteller_img=/mnt/user/liujg/Downloads/test_RSTeller
water=/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json
water_img=/mnt/user/liujg/Downloads/test_WaterCaption
mkdir -p "$outdir"
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
common=(--host 127.0.0.1 --port 30000 --max-concurrency "$conc"
  --max-new-tokens 1024 --temperature 0 --request-rate inf --flush-cache
  --output-jsonl "$outdir/client.jsonl" --output-csv "$outdir/client.csv")
case "$kind" in
  rsteller)
    exec python3 -B "$root/eval_spectre_rsteller_serving.py" \
      "${common[@]}" --skip-metrics --max-items 100 \
      --data-file "$rsteller" --img-dir "$rsteller_img"
    ;;
  watercaption)
    exec python3 -B "$root/eval_spectre_watercaption_serving.py" \
      "${common[@]}" --skip-metrics --max-items 100 \
      --data-file "$water" --img-dir "$water_img"
    ;;
  *)
    echo "unknown dataset $kind" >&2
    exit 2
    ;;
esac
