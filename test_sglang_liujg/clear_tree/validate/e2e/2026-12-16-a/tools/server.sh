#!/usr/bin/env bash
# 2026-12-16-a CUDA ClearTree. action is parse or serve. No credentials.
set -euo pipefail
role=${1:?role}; mode=${2:?prefit or reuse}; group=${3:?prefit or main}; action=${4:?parse or serve}
: "${CT_ROOT:?}" "${CT_MODEL:?}" "${CT_DEVICE:?}" "${CT_TP:?}" "${CT_HTTP_PORT:?}"
: "${CT_RPC_ADDR:?}" "${CT_RPC_PORT:?}" "${CT_PARSER:?}"
case "$role" in draft|target) ;; *) exit 2 ;; esac
case "$mode" in prefit|reuse) ;; *) exit 2 ;; esac
case "$group" in prefit|main) ;; *) exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
if [[ $group == prefit && $mode != prefit ]]; then exit 2; fi
if [[ $group == main && $mode != reuse ]]; then exit 2; fi
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_NPU_TREE_GRAPH_@} ${!SGLANG_FORK_@}; do unset "$key"; done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CT_ROOT/python:${PYTHONPATH:-}"
export SGLANG_CLEAR_LEDGER=1 SGLANG_CLEAR_BONUS_PREDICTION=1
export SGLANG_CLEAR_TREE_KV_REUSE=1 SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000
args=(--model-path "$CT_MODEL" --host 127.0.0.1 --port "$CT_HTTP_PORT"
  --tp "$CT_TP" --attention-backend triton --page-size 1
  --max-running-requests 4 --cuda-graph-bs 1 2 4
  --speculative-algorithm CLEAR_TREE_REMOTE --clear-tree-role "$role"
  --clear-tree-width 8 --clear-tree-tau 0.5
  --clear-tree-max-depth 10 --speculative-num-steps 10
  --clear-tree-addr "$CT_RPC_ADDR" --clear-tree-port "$CT_RPC_PORT"
  --speculative-verify-mode greedy)
case "$role" in
  draft)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE"
    export SGLANG_CLEAR_DRAFT_LOOKAHEAD=1
    if [[ $group == main ]]; then
      export SGLANG_CLEAR_W_CPG=1
    fi
    args+=(--mem-fraction-static 0.6 --speculative-num-draft-tokens 64)
    ;;
  target)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE"
    export SGLANG_CLEAR_DRAFT_LOOKAHEAD=0
    if [[ $mode == reuse ]]; then
      export SGLANG_CLEAR_AUTO_PREFIT=0
    fi
    args+=(--mem-fraction-static 0.8 --speculative-num-draft-tokens 65)
    ;;
esac
cd "$CT_ROOT"
case "$action" in
  parse) exec python3 -B "$CT_PARSER" --role "$role" -- "${args[@]}" ;;
  serve) exec python3 -B -m sglang.launch_server "${args[@]}" ;;
esac
