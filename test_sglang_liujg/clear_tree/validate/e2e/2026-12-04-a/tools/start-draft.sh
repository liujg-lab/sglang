#!/usr/bin/env bash
# SMART Draft for 2026-12-04-a. Run inside liujg_sglang.
set -euo pipefail
logdir=${1:?logdir}
mkdir -p "$logdir"
exec >> "$logdir/draft.log" 2>&1
echo "$$" > "$logdir/draft.pid"
echo "draft_start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
root=/home/liujg/workspace/sglang
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_NPU_TREE_GRAPH_@}; do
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
export SGLANG_CLEAR_SMART_BUDGET=64
cd "$root"
exec python3 -B -m sglang.launch_server \
  --model-path /home_18T/liujg/Hugging_Face/mllmTeam/Qwen3-VL-2B-Instruct-W8A8-INT8 \
  --speculative-algorithm CLEAR_TREE_REMOTE \
  --clear-tree-role draft \
  --clear-tree-width 8 \
  --clear-tree-tau 0.5 \
  --clear-tree-max-depth 8 \
  --speculative-num-steps 8 \
  --clear-tree-addr localhost \
  --clear-tree-port 30019 \
  --host 127.0.0.1 \
  --port 30001 \
  --max-running-requests 4 \
  --cuda-graph-bs 1 2 4 \
  --speculative-num-draft-tokens 64 \
  --tp 1 \
  --attention-backend triton \
  --mm-attention-backend triton_attn \
  --page-size 1 \
  --mem-fraction-static 0.6
