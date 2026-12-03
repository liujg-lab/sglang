#!/usr/bin/env bash
# OPT_TREE_REMOTE draft for 2026-12-02-e. Run inside the local draft container.
set -euo pipefail
kind=${1:?kind}
width=${2:?width}
tau=${3:?tau}
logdir=${4:?logdir}
action=${5:?parse or serve}
case "$kind" in vl|qwen3|qwen25) ;; *) echo "unknown kind $kind" >&2; exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
root=/home/liujg/workspace/sglang
parser=$root/test_sglang_liujg/clear_tree/validate/e2e/2026-12-02-e/tools/argv_check.py
mkdir -p "$logdir"
if [[ $action == serve ]]; then echo $$ > "$logdir/pid"; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_NPU_SR_@} ${!SGLANG_OPT_@}; do
  unset "$key"
done
unset SGLANG_OPT_PROBE_LAYER_WAIT || true
export SGLANG_OPT_DRAFT_LOOKAHEAD=1 SGLANG_OPT_TREE_KV_REUSE=1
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
  --device cuda
  --tp 1
  --host 127.0.0.1
  --port 30001
  --attention-backend triton
  "${mm[@]}"
  --page-size 1
  --mem-fraction-static 0.6
  --speculative-algorithm OPT_TREE_REMOTE
  --opt-tree-role draft
  --opt-tree-width "$width"
  --opt-tree-tau "$tau"
  --opt-tree-max-depth 10
  --speculative-verify-mode greedy
  --opt-tree-addr localhost
  --opt-tree-port 30019
  --max-running-requests 4
  --cuda-graph-bs 1 2 4
  --log-level info
)
cd "$root"
echo "draft_env lookahead=1 kv_reuse=1 width=$width tau=$tau"
python3 -B "$parser" --role draft -- "${args[@]}"
if [[ $action == parse ]]; then exit 0; fi
exec python3 -B -m sglang.launch_server "${args[@]}"
