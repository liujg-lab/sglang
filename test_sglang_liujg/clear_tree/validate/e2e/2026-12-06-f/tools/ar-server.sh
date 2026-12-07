#!/usr/bin/env bash
# Greedy autoregressive Target for 2026-12-06-f. No Draft and no speculative algorithm.
set -euo pipefail
: "${CT_ROOT:?}" "${CT_MODEL:?}" "${CT_DEVICE:?}" "${CT_HTTP_ADDR:?}" "${CT_HTTP_PORT:?}" "${CT_TP:?}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CT_ROOT/python:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES="$CT_DEVICE"
cd "$CT_ROOT"
exec python3 -m sglang.launch_server \
  --model-path "$CT_MODEL" \
  --device npu \
  --tp "$CT_TP" \
  --host "$CT_HTTP_ADDR" \
  --port "$CT_HTTP_PORT" \
  --attention-backend ascend \
  --mm-attention-backend ascend_attn \
  --page-size 128 \
  --mem-fraction-static 0.8 \
  --max-running-requests 4 \
  --cuda-graph-bs 1 2 4
