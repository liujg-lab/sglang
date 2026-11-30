#!/usr/bin/env bash
# Autoregressive server for 2026-11-29-c. Run inside the NPU container.
set -euo pipefail
kind=${1:?kind}
logdir=${2:?logdir}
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
  --page-size 128
