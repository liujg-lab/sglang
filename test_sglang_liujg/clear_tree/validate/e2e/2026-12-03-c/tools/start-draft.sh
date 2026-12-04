#!/usr/bin/env bash
# STANDALONE_REMOTE EAGLE-2 draft for 2026-12-03-c. Run inside the local draft container.
set -euo pipefail
kind=${1:?kind}
topk=${2:?topk}
steps=${3:?steps}
draft_tokens=${4:?draft_tokens}
logdir=${5:?logdir}
action=${6:?parse or serve}
case "$kind" in vl|qwen3|qwen25) ;; *) echo "unknown kind $kind" >&2; exit 2 ;; esac
case "$action" in parse|serve) ;; *) exit 2 ;; esac
root=/home/liujg/workspace/sglang
parser=$root/test_sglang_liujg/clear_tree/validate/e2e/2026-12-03-c/tools/argv_check.py
mkdir -p "$logdir"
if [[ $action == serve ]]; then echo $$ > "$logdir/pid"; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
for key in ${!SGLANG_CLEAR_@} ${!SGLANG_FORK_@} ${!SGLANG_NPU_SR_@} ${!SGLANG_OPT_@}; do
  unset "$key"
done
unset SGLANG_OPT_PROBE_LAYER_WAIT || true
case "$kind" in
  vl)
    model=/home_18T/liujg/Hugging_Face/mllmTeam/Qwen3-VL-2B-Instruct-W8A8-INT8
    mm=(--mm-attention-backend triton_attn)
    ;;
  qwen3)
    model=/home_18T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-0.6B
    mm=()
    ;;
  qwen25)
    model=/home_18T/liujg/Hugging_Face/Qwen/Qwen2.5/Qwen2.5-0.5B-Instruct
    mm=()
    ;;
esac
args=(
  --model-path "$model"
  --device cuda
  --tp 1
  --host 127.0.0.1
  --port 30001
  --attention-backend triton
  "${mm[@]}"
  --page-size 1
  --mem-fraction-static 0.6
  --speculative-algorithm STANDALONE_REMOTE
  --standalone-remote-role draft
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
echo "draft_env page=1 triton topk=$topk steps=$steps draft_tokens=$draft_tokens"
python3 -B "$parser" --role draft -- "${args[@]}"
if [[ $action == parse ]]; then exit 0; fi
exec python3 -B -m sglang.launch_server "${args[@]}"
