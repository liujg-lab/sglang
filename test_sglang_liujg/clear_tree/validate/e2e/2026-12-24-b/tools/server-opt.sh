#!/usr/bin/env bash
# OPT-Tree server with the switches of 2026-12-02-e (start-draft.sh, start-target.sh).
set -euo pipefail
role=${1:?role}; action=${2:?parse or serve}
: "${CT_ROOT:?}" "${CT_MODEL:?}" "${CT_DEVICE:?}" "${CT_RPC_ADDR:?}" "${CT_RPC_PORT:?}" "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_TP:?}" "${CT_OPT_WIDTH:?}" "${CT_OPT_TAU:?}"
case "$role" in draft|target) ;; *) exit 2 ;; esac
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_NPU_SR_@} ${!SGLANG_NPU_TREE_GRAPH_@} ${!SGLANG_FORK_@} ${!SGLANG_OPT_@}; do unset "$key"; done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CT_ROOT/python:${PYTHONPATH:-}"
args=(--model-path "$CT_MODEL" --speculative-algorithm OPT_TREE_REMOTE --opt-tree-role "$role"
  --opt-tree-width "$CT_OPT_WIDTH" --opt-tree-tau "$CT_OPT_TAU" --opt-tree-max-depth 10
  --speculative-verify-mode greedy
  --opt-tree-addr "$CT_RPC_ADDR" --opt-tree-port "$CT_RPC_PORT" --host "$CT_HTTP_ADDR" --port "$CT_HTTP_PORT"
  --max-running-requests 4 --cuda-graph-bs 1 2 4 --log-level info)
case "$role" in
  draft)
    export CUDA_VISIBLE_DEVICES="$CT_DEVICE" SGLANG_OPT_DRAFT_LOOKAHEAD=1 SGLANG_OPT_TREE_KV_REUSE=1
    args+=(--device cuda --tp 1 --attention-backend triton --page-size 1 --mem-fraction-static 0.6)
    if [[ -n ${CT_MM:-} ]]; then args+=(--mm-attention-backend "$CT_MM"); fi
    ;;
  target)
    export ASCEND_RT_VISIBLE_DEVICES="$CT_DEVICE"
    export SGLANG_NPU_SR_TARGET_TREE_FIA=1 SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1
    export SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1 SGLANG_NPU_SR_TARGET_BAKED_KV=0
    args+=(--device npu --tp "$CT_TP" --attention-backend ascend --mm-attention-backend ascend_attn
      --page-size 128 --mem-fraction-static 0.8)
    ;;
esac
cd "$CT_ROOT"
case "$action" in
  parse) exec python3 -B "${CT_PARSER_DIR:?}/parse_opt_argv.py" --role "$role" -- "${args[@]}" ;;
  serve) exec python3 -B -m sglang.launch_server "${args[@]}" ;;
  *) exit 2 ;;
esac
