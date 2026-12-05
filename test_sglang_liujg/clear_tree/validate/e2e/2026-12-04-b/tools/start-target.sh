#!/usr/bin/env bash
# CLEAR_TREE_REMOTE target for 2026-12-04-b. Run inside sglang-cann8_5_0-liujg.
# auto_prefit is "on" for the prefit launch and "off" for the resident launch.
set -euo pipefail
kind=${1:?kind}
logdir=${2:?logdir}
auto_prefit=${3:?on or off}
action=${4:?parse or serve}
case "$kind" in vl|qwen3|qwen25) ;; *) echo "unknown kind $kind" >&2; exit 2 ;; esac
case "$auto_prefit" in on|off) ;; *) echo "auto_prefit must be on or off" >&2; exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
root=/mnt/user/liujg/sglang
parser=/mnt/user/liujg/e2e-2026-12-04-b/tools/parse_argv.py
mkdir -p "$logdir"
if [[ $action == serve ]]; then echo $$ > "$logdir/pid"; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
case "$kind" in
  vl|qwen3)
    export ASCEND_RT_VISIBLE_DEVICES=2,3
    tp=2
    ;;
  qwen25)
    export ASCEND_RT_VISIBLE_DEVICES=2
    tp=1
    ;;
esac
case "$kind" in
  vl) model=/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct ;;
  qwen3) model=/mnt/user/liujg/Downloads/Qwen3-32B ;;
  qwen25) model=/mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct ;;
esac
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_NPU_TREE_GRAPH_@}; do
  unset "$key"
done
export SGLANG_CLEAR_LEDGER=1
export SGLANG_CLEAR_TREE_KV_REUSE=1
export SGLANG_CLEAR_BONUS_PREDICTION=1
export SGLANG_CLEAR_DRAFT_LOOKAHEAD=0
export SGLANG_CLEAR_ACCEPT_HALF_LIFE=1000
export SGLANG_NPU_SR_TARGET_TREE_FIA=1
export SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1
export SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1
export SGLANG_NPU_SR_TARGET_BAKED_KV=0
if [[ $auto_prefit == off ]]; then
  export SGLANG_CLEAR_AUTO_PREFIT=0
fi
args=(
  --model-path "$model"
  --speculative-algorithm CLEAR_TREE_REMOTE
  --clear-tree-role target
  --clear-tree-width 8
  --clear-tree-tau 0.5
  --clear-tree-max-depth 10
  --speculative-num-steps 10
  --clear-tree-addr localhost
  --clear-tree-port 30019
  --host 127.0.0.1
  --port 30000
  --max-running-requests 4
  --cuda-graph-bs 1 2 4
  --speculative-num-draft-tokens 65
  --tp "$tp"
  --attention-backend ascend
  --mm-attention-backend ascend_attn
  --page-size 128
  --mem-fraction-static 0.8
  --speculative-verify-mode greedy
)
cd "$root"
echo "target_env auto_prefit=$auto_prefit bonus_env=1 lookahead=0 fia=1 overlap=1 warmup=1 baked_kv=0"
python3 -B "$parser" --role target -- "${args[@]}"
if [[ $action == parse ]]; then exit 0; fi
exec python3 -B -m sglang.launch_server "${args[@]}"
