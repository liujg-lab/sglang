#!/usr/bin/env bash
# 12-01-e Target for 2026-12-04-a. Run inside sglang-cann8_5_0-liujg.
# SMART is not set here. AUTO_PREFIT is not set, so the idle handshake prefits.
set -euo pipefail
logdir=${1:?logdir}
mkdir -p "$logdir"
exec >> "$logdir/target.log" 2>&1
echo "$$" > "$logdir/target.pid"
echo "target_start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
root=/mnt/user/liujg/sglang
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_NPU_TREE_GRAPH_@}; do
  unset "$key"
done
export SGLANG_CLEAR_LEDGER=1
export SGLANG_CLEAR_TREE_KV_REUSE=1
export SGLANG_CLEAR_BONUS_PREDICTION=1
export SGLANG_CLEAR_DRAFT_LOOKAHEAD=0
export SGLANG_NPU_SR_TARGET_TREE_FIA=1
export SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1
export SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1
export SGLANG_NPU_SR_TARGET_BAKED_KV=0
cd "$root"
exec python3 -B -m sglang.launch_server \
  --model-path /mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct \
  --speculative-algorithm CLEAR_TREE_REMOTE \
  --clear-tree-role target \
  --clear-tree-width 8 \
  --clear-tree-tau 0.5 \
  --clear-tree-max-depth 8 \
  --speculative-num-steps 8 \
  --clear-tree-addr localhost \
  --clear-tree-port 30019 \
  --host 127.0.0.1 \
  --port 30000 \
  --max-running-requests 4 \
  --cuda-graph-bs 1 2 4 \
  --speculative-num-draft-tokens 65 \
  --tp 2 \
  --attention-backend ascend \
  --mm-attention-backend ascend_attn \
  --page-size 128 \
  --mem-fraction-static 0.8 \
  --speculative-verify-mode greedy
