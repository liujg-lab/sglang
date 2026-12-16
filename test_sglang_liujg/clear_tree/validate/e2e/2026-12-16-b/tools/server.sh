#!/usr/bin/env bash
# ClearTree server for 2026-12-16-b. CT_VERIFY is greedy, rpd02, or rpd04.
set -euo pipefail
role=${1:?role}; mode=${2:?prefit or reuse}; group=${3:?group}; init=${4:?none}; action=${5:?parse or serve}
: "${CT_ROOT:?}" "${CT_MODEL:?}" "${CT_DEVICE:?}" "${CT_RPC_ADDR:?}" "${CT_RPC_PORT:?}" "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_PARSER:?}" "${CT_TP:?}"
verify=${CT_VERIFY:-greedy}
case "$role" in draft|target) ;; *) exit 2 ;; esac
case "$mode" in prefit|reuse) ;; *) exit 2 ;; esac
case "$group" in prefit|fixed|online|group|main) ;; *) exit 2 ;; esac
case "$init" in none) ;; *) exit 2 ;; esac
case "$verify" in greedy|rpd02|rpd04) ;; *) exit 2 ;; esac
if [[ $group == prefit && $mode != prefit ]]; then exit 2; fi
if [[ $group != prefit && $mode != reuse ]]; then exit 2; fi
if [[ $group == prefit && $verify == greedy ]]; then exit 2; fi
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_NPU_SR_@} ${!SGLANG_NPU_TREE_GRAPH_@} ${!SGLANG_FORK_@}; do unset "$key"; done
export SGLANG_CLEAR_LEDGER=1 SGLANG_CLEAR_TREE_KV_REUSE=1 SGLANG_CLEAR_BONUS_PREDICTION=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CT_ROOT/python:${PYTHONPATH:-}"
args=(--model-path "$CT_MODEL" --speculative-algorithm CLEAR_TREE_REMOTE --clear-tree-role "$role"
  --clear-tree-width 8 --clear-tree-tau 0.5
  --clear-tree-max-depth 10 --speculative-num-steps 10
  --clear-tree-addr "$CT_RPC_ADDR" --clear-tree-port "$CT_RPC_PORT" --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT"
  --max-running-requests 4 --cuda-graph-bs 1 2 4)
case "$role" in
  draft)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE" SGLANG_CLEAR_DRAFT_LOOKAHEAD=1 SGLANG_CLEAR_TARGET_BACKEND=npu
    export SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000
    if [[ $group == fixed || $group == online || $group == group ]]; then
      export SGLANG_CLEAR_FREEZE_W=1
    fi
    if [[ $group == fixed ]]; then
      export SGLANG_CLEAR_FIXED_DEPTH=5
      : "${CT_LOCK_K:?}"
      export SGLANG_CLEAR_LOCK_K="$CT_LOCK_K"
    fi
    if [[ $group == online || $group == group || $group == main ]]; then
      export SGLANG_CLEAR_W_CPG=1
    fi
    if [[ $group == group ]]; then
      export SGLANG_CLEAR_GROUP_SELECT=1
    fi
    if [[ -n ${CT_PRICE_SCALE:-} ]]; then
      export SGLANG_CLEAR_PRICE_SCALE="$CT_PRICE_SCALE"
    fi
    args+=(--speculative-num-draft-tokens 64 --tp 1 --attention-backend triton --page-size 1 --mem-fraction-static 0.6)
    if [[ -n ${CT_MM:-} ]]; then args+=(--mm-attention-backend "$CT_MM"); fi
    ;;
  target)
    if [[ $mode == reuse ]]; then export SGLANG_CLEAR_AUTO_PREFIT=0; fi
    export ASCEND_RT_VISIBLE_DEVICES="$CT_DEVICE" SGLANG_CLEAR_DRAFT_LOOKAHEAD=0
    export SGLANG_NPU_SR_TARGET_TREE_FIA=1 SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1
    export SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1 SGLANG_NPU_SR_TARGET_BAKED_KV=0
    args+=(--speculative-num-draft-tokens 65 --tp "$CT_TP" --attention-backend ascend --mm-attention-backend ascend_attn
      --page-size 128 --mem-fraction-static 0.8)
    case "$verify" in
      greedy) args+=(--speculative-verify-mode greedy) ;;
      rpd02) args+=(--speculative-verify-mode rpd --speculative-rpd-tau 0.2) ;;
      rpd04) args+=(--speculative-verify-mode rpd --speculative-rpd-tau 0.4) ;;
    esac
    ;;
esac
cd "$CT_ROOT"
case "$action" in
  parse) exec python3 "$CT_PARSER" --role "$role" -- "${args[@]}" ;;
  serve) exec python3 -m sglang.launch_server "${args[@]}" ;;
  *) exit 2 ;;
esac
