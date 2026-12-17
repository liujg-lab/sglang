#!/usr/bin/env bash
set -euo pipefail
trial=${1:?trial}; conc=${2:?concurrency}; out=${3:?output directory}; dataset=${4:?dataset}; items=${5:?items}
: "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_CLIENT_DIR:?}"
id=${trial%r}
case "$id:$dataset:$conc:$items" in
  01:mix:1:40|02:mix:1:40|03:mix:1:40|04:mix:1:40|05:mix:1:40|06:mix:1:40|07:mix:1:40|08:mix:1:40|\
  09:mix:1:40|10:mix:1:40|11:mix:1:40|12:mix:1:40|13:mix:1:40|14:mix:1:40|15:mix:1:40|16:mix:4:40|\
  17:mix:4:40|18:mix:4:40|19:mix:4:40|20:mix:4:40|21:mix:4:40|22:mix:4:40|23:mix:4:40|24:mix:4:40|\
  25:mix:4:40|26:mix:4:40|27:mix:4:40|28:mix:4:40|29:mix:4:40|30:mix:4:40|31:mix:4:40|32:mix:4:40|\
  33:mix:4:40|34:mix:4:40|35:mix:4:40|36:mix:4:40|37:mix:4:40|38:mix:4:40|39:mix:4:40|40:gsm8k:1:100|\
  41:gsm8k:1:100|42:gsm8k:1:100|43:gsm8k:1:100|44:humaneval:1:100|45:humaneval:1:100|46:humaneval:1:100|47:humaneval:1:100|48:rsteller:1:100|\
  49:rsteller:1:100|50:rsteller:1:100|51:rsteller:1:100|52:watercaption:1:100|53:watercaption:1:100|54:watercaption:1:100|55:watercaption:1:100|56:gsm8k:4:100|\
  57:gsm8k:4:100|58:gsm8k:4:100|59:gsm8k:4:100|60:humaneval:4:100|61:humaneval:4:100|62:humaneval:4:100|63:humaneval:4:100|64:rsteller:4:100|\
  65:rsteller:4:100|66:rsteller:4:100|67:rsteller:4:100|68:watercaption:4:100|69:watercaption:4:100|70:watercaption:4:100|71:watercaption:4:100|72:rsteller:4:100|\
  73:rsteller:4:100|74:rsteller:4:100|75:rsteller:4:100|76:humaneval:4:100|77:humaneval:4:100|78:humaneval:4:100|79:humaneval:4:100|80:gsm8k:4:100|\
  81:gsm8k:4:100|82:gsm8k:4:100|83:gsm8k:4:100|84:rsteller:1:100|85:rsteller:1:100|86:rsteller:1:100|87:rsteller:1:100|88:humaneval:1:100|\
  89:humaneval:1:100|90:humaneval:1:100|91:humaneval:1:100|92:gsm8k:1:100|93:gsm8k:1:100|94:gsm8k:1:100|95:gsm8k:1:100) ;;
  *) exit 2 ;;
esac
gsm8k_test=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl
gsm8k_train=/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl
text_root=/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval
mix=/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/sr_tune_mix10.jsonl
rsteller=/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json
rsteller_img=/mnt/user/liujg/Downloads/test_RSTeller
water=/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json
water_img=/mnt/user/liujg/Downloads/test_WaterCaption
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$CT_CLIENT_DIR"
common=(--host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT" --max-items "$items" --max-new-tokens 1024
  --max-concurrency "$conc" --temperature 0 --request-rate inf --timeout 600 --flush-cache
  --output-jsonl "$out/client.jsonl" --output-csv "$out/client.csv")
if [[ $dataset == mix ]]; then
  exec python3 -B eval_spectre_sr_tune_mix_serving.py "${common[@]}" --data-file "$mix"
fi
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
