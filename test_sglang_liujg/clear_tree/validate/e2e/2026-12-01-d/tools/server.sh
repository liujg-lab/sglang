#!/usr/bin/env bash
set -euo pipefail
role=${1:?role}; depth=${2:?depth}; lock=${3:?lock or -}; action=${4:?parse or serve}
: "${CT_ROOT:?}" "${CT_MODEL:?}" "${CT_DEVICE:?}" "${CT_RPC_ADDR:?}" "${CT_RPC_PORT:?}" "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_PARSER:?}" "${CT_TP:?}"
case "$role" in draft|target) ;; *) exit 2 ;; esac
case "$depth" in 5|6|7|8) ;; *) exit 2 ;; esac
case "$lock" in 8|16|32|-) ;; *) exit 2 ;; esac
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_NPU_TREE_GRAPH_@} ${!SGLANG_FORK_@}; do unset "$key"; done
export SGLANG_CLEAR_LEDGER=1 SGLANG_CLEAR_TREE_KV_REUSE=1 SGLANG_CLEAR_BONUS_PREDICTION=1
export SGLANG_CLEAR_AUTO_PREFIT=0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CT_ROOT/python:${PYTHONPATH:-}"
tau=0.5
if [[ $role == draft ]]; then tau=-1; fi
args=(--model-path "$CT_MODEL" --speculative-algorithm CLEAR_TREE_REMOTE --clear-tree-role "$role"
  --clear-tree-width 8 --clear-tree-tau "$tau" --clear-tree-max-depth "$depth" --speculative-num-steps "$depth"
  --clear-tree-addr "$CT_RPC_ADDR" --clear-tree-port "$CT_RPC_PORT" --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT"
  --max-running-requests 4 --cuda-graph-bs 1 2 4)
case "$role" in
  draft)
    [[ $lock != - ]]
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE" SGLANG_CLEAR_DRAFT_LOOKAHEAD=1 SGLANG_CLEAR_TARGET_BACKEND=npu
    export SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000 SGLANG_CLEAR_FREEZE_W=1 SGLANG_CLEAR_LOCK_K="$lock"
    args+=(--speculative-num-draft-tokens 64 --tp 1 --attention-backend triton --page-size 1 --mem-fraction-static 0.6)
    if [[ -n ${CT_MM:-} ]]; then args+=(--mm-attention-backend "$CT_MM"); fi
    ;;
  target)
    [[ $lock == - ]]
    export ASCEND_RT_VISIBLE_DEVICES="$CT_DEVICE" SGLANG_CLEAR_DRAFT_LOOKAHEAD=0
    export SGLANG_NPU_SR_TARGET_TREE_FIA=1 SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1
    export SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1 SGLANG_NPU_SR_TARGET_BAKED_KV=0
    args+=(--speculative-num-draft-tokens 65 --tp "$CT_TP" --attention-backend ascend --mm-attention-backend ascend_attn
      --page-size 128 --mem-fraction-static 0.8 --speculative-verify-mode greedy)
    ;;
esac
cd "$CT_ROOT"
case "$action" in
  parse) exec python3 "$CT_PARSER" --role "$role" -- "${args[@]}" ;;
  serve) exec python3 -m sglang.launch_server "${args[@]}" ;;
  *) exit 2 ;;
esac
