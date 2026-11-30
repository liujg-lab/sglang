#!/usr/bin/env bash
# STANDALONE_REMOTE target for 2026-11-30-a. Run inside the NPU container.
set -euo pipefail
kind=${1:?kind}
steps=${2:?steps}
logdir=${3:?logdir}
draft_tokens=$((steps + 1))
mkdir -p "$logdir"
echo $$ > "$logdir/pid"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/mnt/user/liujg/sglang/python:${PYTHONPATH:-}"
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
  *)
    echo "unknown kind $kind" >&2
    exit 2
    ;;
esac
cd /mnt/user/liujg/sglang
exec python3 -m sglang.launch_server \
  --model-path "$model" \
  --device npu \
  --tp "$tp" \
  --host 127.0.0.1 \
  --port 30000 \
  --attention-backend ascend \
  --mm-attention-backend ascend_attn \
  --page-size 128 \
  --speculative-algorithm STANDALONE_REMOTE \
  --standalone-remote-role target \
  --speculative-num-steps "$steps" \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens "$draft_tokens" \
  --speculative-verify-mode auto \
  --standalone-remote-addr localhost \
  --standalone-remote-port 30019 \
  --max-running-requests 4 \
  --cuda-graph-max-bs 4 \
  --log-level info
