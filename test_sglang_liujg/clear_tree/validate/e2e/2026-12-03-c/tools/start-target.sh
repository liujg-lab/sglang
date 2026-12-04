#!/usr/bin/env bash
# STANDALONE_REMOTE EAGLE-2 target for 2026-12-03-c. Run inside the NPU container.
set -euo pipefail
kind=${1:?kind}
topk=${2:?topk}
steps=${3:?steps}
draft_tokens=${4:?draft_tokens}
logdir=${5:?logdir}
action=${6:?parse or serve}
case "$kind" in vl|qwen3|qwen25) ;; *) echo "unknown kind $kind" >&2; exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
root=/mnt/user/liujg/sglang
parser=/mnt/user/liujg/e2e-2026-12-03-c/tools/argv_check.py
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
export SGLANG_NPU_SR_FIXED_ACCEPT=0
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
  --speculative-algorithm STANDALONE_REMOTE
  --standalone-remote-role target
  --speculative-eagle-topk "$topk"
  --speculative-num-steps "$steps"
  --speculative-num-draft-tokens "$draft_tokens"
  --speculative-verify-mode greedy
  --standalone-remote-addr localhost
  --standalone-remote-port 30019
  --max-running-requests 4
  --cuda-graph-bs 1 2 4
  --log-level info
)
cd "$root"
echo "target_env tree_fia=1 update_overlap=1 graph_warmup=1 baked_kv=0 fixed_accept=0 topk=$topk steps=$steps draft_tokens=$draft_tokens tp=$tp"
python3 -B "$parser" --role target -- "${args[@]}"
if [[ $action == parse ]]; then exit 0; fi
exec python3 -B -m sglang.launch_server "${args[@]}"
