#!/usr/bin/env bash
# CLEAR_TREE_REMOTE SMART draft for 2026-12-04-b. Run inside liujg_sglang.
set -euo pipefail
kind=${1:?kind}
budget=${2:?budget}
logdir=${3:?logdir}
fit_path=${4:?fit_path}
action=${5:?parse or serve}
case "$kind" in vl|qwen3|qwen25) ;; *) echo "unknown kind $kind" >&2; exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
if ! [[ $budget =~ ^[0-9]+$ ]] || [[ $budget -lt 1 ]]; then
  echo "budget must be an integer >= 1" >&2
  exit 2
fi
root=/home/liujg/workspace/sglang
parser=$root/test_sglang_liujg/clear_tree/validate/e2e/2026-12-04-b/tools/parse_argv.py
mkdir -p "$logdir"
if [[ $action == serve ]]; then echo $$ > "$logdir/pid"; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_NPU_TREE_GRAPH_@} ${!SGLANG_OPT_@}; do
  unset "$key"
done
export SGLANG_CLEAR_LEDGER=1
export SGLANG_CLEAR_TREE_KV_REUSE=1
export SGLANG_CLEAR_BONUS_PREDICTION=0
export SGLANG_CLEAR_DRAFT_LOOKAHEAD=1
export SGLANG_CLEAR_TARGET_BACKEND=npu
export SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000
export SGLANG_CLEAR_FREEZE_W=1
export SGLANG_CLEAR_SMART=1
export SGLANG_CLEAR_SMART_BUDGET="$budget"
export SGLANG_CLEAR_FIT_PATH="$fit_path"
case "$kind" in
  vl)
    model=/home_18T/liujg/Hugging_Face/mllmTeam/Qwen3-VL-2B-Instruct-W8A8-INT8
    mm=(--mm-attention-backend triton_attn)
    ;;
  qwen3)
    model=/home_18T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-0.6B
    mm=()
    ;;
  qwen25)
    model=/home_18T/liujg/Hugging_Face/Qwen/Qwen2.5/Qwen2.5-0.5B-Instruct
    mm=()
    ;;
esac
args=(
  --model-path "$model"
  --speculative-algorithm CLEAR_TREE_REMOTE
  --clear-tree-role draft
  --clear-tree-width 8
  --clear-tree-tau 0.5
  --clear-tree-max-depth 10
  --speculative-num-steps 10
  --clear-tree-addr localhost
  --clear-tree-port 30019
  --host 127.0.0.1
  --port 30001
  --max-running-requests 4
  --cuda-graph-bs 1 2 4
  --speculative-num-draft-tokens 64
  --tp 1
  --attention-backend triton
  "${mm[@]}"
  --page-size 1
  --mem-fraction-static 0.6
)
cd "$root"
echo "draft_env smart=1 budget=$budget bonus=0 freeze_w=1 lookahead=1 fit=$fit_path"
python3 -B "$parser" --role draft -- "${args[@]}"
if [[ $action == parse ]]; then exit 0; fi
exec python3 -B -m sglang.launch_server "${args[@]}"
