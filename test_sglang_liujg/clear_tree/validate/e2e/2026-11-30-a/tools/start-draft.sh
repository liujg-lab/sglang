#!/usr/bin/env bash
# STANDALONE_REMOTE draft for 2026-11-30-a. Run inside the local draft container.
set -euo pipefail
kind=${1:?kind}
steps=${2:?steps}
logdir=${3:?logdir}
draft_tokens=$((steps + 1))
mkdir -p "$logdir"
echo $$ > "$logdir/pid"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/home/liujg/workspace/sglang/python:${PYTHONPATH:-}"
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
  *)
    echo "unknown kind $kind" >&2
    exit 2
    ;;
esac
cd /home/liujg/workspace/sglang
exec python3 -m sglang.launch_server \
  --model-path "$model" \
  --device cuda \
  --tp 1 \
  --host 127.0.0.1 \
  --port 30001 \
  --attention-backend triton \
  "${mm[@]}" \
  --page-size 1 \
  --mem-fraction-static 0.6 \
  --speculative-algorithm STANDALONE_REMOTE \
  --standalone-remote-role draft \
  --speculative-num-steps "$steps" \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens "$draft_tokens" \
  --speculative-verify-mode auto \
  --standalone-remote-addr localhost \
  --standalone-remote-port 30019 \
  --max-running-requests 4 \
  --cuda-graph-max-bs 4 \
  --log-level info
