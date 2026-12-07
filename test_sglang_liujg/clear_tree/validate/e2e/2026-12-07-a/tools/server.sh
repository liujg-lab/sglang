#!/usr/bin/env bash
# 2026-12-07-a CUDA target. action is print or serve. No credentials.
set -euo pipefail
role=${1:?role}; action=${2:?print or serve}
: "${CT_ROOT:?}" "${CT_MODEL:?}" "${CT_DEVICE:?}" "${CT_TP:?}" "${CT_HTTP_PORT:?}"
case "$role" in ar|draft|target) ;; *) exit 2 ;; esac
case "$action" in print|serve) ;; *) exit 2 ;; esac
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_NPU_TREE_GRAPH_@} ${!SGLANG_FORK_@}; do unset "$key"; done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CT_ROOT/python:${PYTHONPATH:-}"
args=(--model-path "$CT_MODEL" --host 127.0.0.1 --port "$CT_HTTP_PORT"
  --tp "$CT_TP" --attention-backend triton --page-size 1
  --max-running-requests 4 --cuda-graph-bs 1 2 4)
case "$role" in
  ar)
    args+=(--mem-fraction-static 0.8)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE"
    ;;
  draft)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE"
    export SGLANG_CLEAR_LEDGER=1 SGLANG_CLEAR_BONUS_PREDICTION=1
    export SGLANG_CLEAR_TREE_KV_REUSE=1 SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000
    export SGLANG_CLEAR_DRAFT_LOOKAHEAD=1
    : "${CT_RPC_ADDR:?}" "${CT_RPC_PORT:?}"
    args+=(--mem-fraction-static 0.6
      --speculative-algorithm CLEAR_TREE_REMOTE --clear-tree-role draft
      --clear-tree-width 8 --clear-tree-tau 0.5
      --clear-tree-addr "$CT_RPC_ADDR" --clear-tree-port "$CT_RPC_PORT")
    ;;
  target)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE"
    export SGLANG_CLEAR_LEDGER=1 SGLANG_CLEAR_BONUS_PREDICTION=1
    export SGLANG_CLEAR_TREE_KV_REUSE=1 SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000
    export SGLANG_CLEAR_DRAFT_LOOKAHEAD=0
    : "${CT_RPC_ADDR:?}" "${CT_RPC_PORT:?}"
    args+=(--mem-fraction-static 0.8
      --speculative-algorithm CLEAR_TREE_REMOTE --clear-tree-role target
      --speculative-verify-mode greedy
      --clear-tree-width 8 --clear-tree-tau 0.5
      --clear-tree-addr "$CT_RPC_ADDR" --clear-tree-port "$CT_RPC_PORT")
    ;;
esac
cd "$CT_ROOT"
case "$action" in
  print) printf '%s\n' "${args[@]}" ;;
  serve) exec python3 -m sglang.launch_server "${args[@]}" ;;
esac
