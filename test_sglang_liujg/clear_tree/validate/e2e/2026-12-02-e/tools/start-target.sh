#!/usr/bin/env bash
# OPT_TREE_REMOTE target for 2026-12-02-e. Run inside the NPU container.
# --opt-tree-tau is recorded for the handshake shape check. The running target
# does not read tau; draft-only tau changes keep this value at 0.3.
set -euo pipefail
kind=${1:?kind}
width=${2:?width}
tau=${3:?tau}
logdir=${4:?logdir}
action=${5:?parse or serve}
case "$kind" in vl|qwen3|qwen25) ;; *) echo "unknown kind $kind" >&2; exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
root=/mnt/user/liujg/sglang
parser=/mnt/user/liujg/e2e-2026-12-02-e/tools/argv_check.py
mkdir -p "$logdir"
if [[ $action == serve ]]; then echo $$ > "$logdir/pid"; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_OPT_@} ${!SGLANG_NPU_SR_@}; do
  unset "$key"
done
unset SGLANG_OPT_PROBE_LAYER_WAIT || true
export SGLANG_NPU_SR_TARGET_TREE_FIA=1
export SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1
export SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1
export SGLANG_NPU_SR_TARGET_BAKED_KV=0
case "$kind" in
  vl)
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    model=/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct
    tp=2
    ;;
  qwen3)
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    model=/mnt/user/liujg/Downloads/Qwen3-32B
    tp=2
    ;;
  qwen25)
    export ASCEND_RT_VISIBLE_DEVICES=2
    model=/mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct
    tp=1
    ;;
esac
args=(
  --model-path "$model"
  --device npu
  --tp "$tp"
  --host 127.0.0.1
  --port 30000
  --attention-backend ascend
  --mm-attention-backend ascend_attn
  --page-size 128
  --mem-fraction-static 0.8
  --speculative-algorithm OPT_TREE_REMOTE
  --opt-tree-role target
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
echo "target_env tree_fia=1 update_overlap=1 graph_warmup=1 baked_kv=0 width=$width tau=$tau tp=$tp"
python3 -B "$parser" --role target -- "${args[@]}"
if [[ $action == parse ]]; then exit 0; fi
exec python3 -B -m sglang.launch_server "${args[@]}"
