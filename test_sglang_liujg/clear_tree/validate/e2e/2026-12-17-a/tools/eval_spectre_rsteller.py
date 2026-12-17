#!/usr/bin/env python3
"""SPECTRE 图文 caption 评测客户端（默认 RSTeller）。

功能
    HTTP 客户端，打已启动的 SPECTRE Target（默认 :30000），不拉起服务。
    闭式并发：每个 chunk 同时发出 batch_size 条独立 POST，等全部返回再发下一批。
    每次运行创建带唯一 run_id 的 jsonl、CSV、.run.json；不覆盖历史文件。
    逐条把结果追加到本轮 jsonl；全部结束后写汇总 CSV，并 subprocess 调用
    eval_rsteller_metrics.py 补 BLEU / ROUGE。

支持的数据集
    JSON 数组。每条至少包含：
      image          相对 img_dir 的图片路径
      question       用户问题；其中的 <image> 会被去掉
      ground_truth   参考 caption（精度脚本用；本脚本只原样写入 jsonl）
    默认 RSTeller：
      --data-file  .../USFM_UAV_training_data/json/test/test_RSTeller.json
      --img-dir    .../USFM_UAV_training_data
    其它同结构的 caption JSON 也可通过上述两个参数切换。
    Prompt 套 Qwen3-VL chat 模板：
      <|im_start|>user
      <|vision_start|><|image_pad|><|vision_end|>{question}<|im_end|>
      <|im_start|>assistant

并发
    主请求全部 stream=true，含 batch_size>=2。warmup 仍非流式并丢弃。
    batch-size=1  串行，一个 chunk 一条。
    batch-size>=2 线程池同时发 N 条独立 POST，各自读 SSE；服务端 continuous
                  batching 收成 GPU batch。不是一条 HTTP 里塞 text[]。
                  一组全部返回后再发下一组。

单条时间轴（全部使用客户端 time.perf_counter，与 WaterCaption serving 相同）
    t_send              t_first                 t_last           t_end
    发起 HTTP ────────── 首次 token 事件 ──────── 最后新增 token ── 响应结束
              TTFT                  Decode Time
    TTFT = t_first - t_send。Decode Time = t_last - t_first。
    Client E2E = t_end - t_send。Server E2E 单独保存，不与 TTFT 相减。
    吞吐分子是 N-K。Decode tok/s = sum(N-K) / sum(decode_s)，与墙钟定义无关。
    Output tok/s (wall) 的分母是各 chunk 墙钟之和，不是开放到达的整段墙钟。

jsonl 每条字段（在原始 sample 上追加）
    model_output / output_ids / token_ids_complete / finish_reason
    response_meta_info        服务端原始元数据
    completion_tokens         生成 token 数；计数不可用时为空
    ttft_s / first_text_s / first_chunk_tokens
    decode_s / decode_tokens / decode_tok_s
    client_e2e_s / server_e2e_s
    token_events / itl        交付间隔估计，不表示 chunk 内部生成时间
    request_fingerprint       prompt、图片内容和采样参数的 SHA256
    request_started_at / request_finished_at  客户端 UTC 请求时间
    run_id / cache_policy / cache_flush / warmup_enabled / batch_size
    spec_accept_rate          投机接受率（不含 Target bonus）
    spec_accept_length        平均接受长度 = toks / verify；含 prefill 首 token，有偏
    spec_verify_ct            Target verify 次数；全程回退时为 0
    spec_draft_token_num      草稿 token 总数（verify × (num_draft_tokens-1)）
    draft_tokens_per_verify   每步草稿长度 = spec_draft_token_num / verify
    spec_fallback_ct          SR 的 AR 回退步数；服务端未给出时为空，不当成 0
    total_retractions         请求被 retract 的次数；服务端未给出时为空，加权时按 0
    batch_wall_s / chunk_index / global_index
    error                     缺图、HTTP 失败或流在 finish_reason 之前断开；精度脚本会跳过

CSV 汇总列含义
    Test Time                     评测结束墙钟
    batch_size / mode             并发度；serial 或 concurrent
    Total Items                   实际跑的条数（含失败）
    Total Generated Tokens        成功且 completion_tokens 有值的条之和
    其余时间列与 WaterCaption serving 相同：
    Output tok/s (wall)           sum(completion_tokens) / 各 chunk 墙钟之和
    Mean/P99 TTFT、Mean/P99 Decode Time、Decode tok/s、Decode Samples、
    Mean TPOT、Mean Post-first Delivery、客户端 E2E 百分位、Mean Server E2E。
    旧表头的 CSV 会拒绝追加。
    Avg Accept Length / Rate      逐条比值的等权均值，含 prefill 首 token，有偏
    Accept Length (weighted) 等   见 serving 脚本；树模式 Accept Rate 上限约为 steps/(ndt-1)
    Avg BLEU / ROUGE-1/2/L        本脚本先留空，精度脚本补上

运行（仓库根目录，Target + Draft 已启动）
    python test_sglang_liujg/evaluation/eval_spectre_rsteller.py \
      --port 30000 --batch-size 1 --max-items 100
    python test_sglang_liujg/evaluation/eval_spectre_rsteller.py \
      --port 30000 --batch-size 4 --max-items 100

参数
    --host / --port           Target HTTP，默认 127.0.0.1:30000
    --batch-size              闭式并发度，默认 1
    --max-items               最多评几条，默认 100
    --max-new-tokens          默认 1024
    --temperature             默认 0.0
    --timeout                 单条 HTTP 超时秒，默认 600
    --data-file / --img-dir   数据集 JSON 与图片根目录
    --output-jsonl            输出路径模板；文件名追加 UTC 时间和唯一 run_id
    --output-csv              汇总路径模板；追加与 jsonl 相同的 run_id
    --compare-jsonl           可选：与历史 JSONL 对照，首个 token 差异写入 .run.json
    --no-warmup               跳过用第一条做的丢弃 warmup
    --flush-cache             warmup 后以及每个 chunk 前 POST /flush_cache
    --skip-metrics            生成结束后不调用精度脚本
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import mimetypes
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path(
    "/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/"
    "test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"
)
DEFAULT_IMG_DIR = Path(
    "/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/test_RSTeller"
)
DEFAULT_RESULT_DIR = HERE.parent / "result"
CLOSED_CSV_PREFIX = [
    "Test Time",
    "batch_size",
    "mode",
    "Algorithm",
    "Spec Config",
    "Total Items",
    "Total Generated Tokens",
]


def closed_csv_fields() -> list[str]:
    """Closed-loop traffic columns plus the shared client-clock metric columns."""
    from eval_spectre_rsteller_serving import METRIC_CSV_FIELDS

    return [*CLOSED_CSV_PREFIX, *METRIC_CSV_FIELDS]


def strip_image_tag(question: str) -> str:
    text = question.replace("<image>", "")
    return text.strip()


def build_prompt(question: str) -> str:
    user_text = strip_image_tag(question)
    return (
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>"
        f"{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def image_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime is None:
        mime = "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def post_json(
    url: str,
    payload: dict[str, Any] | None,
    timeout: float,
    method: str = "POST",
) -> Any:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            if not raw.strip():
                return None
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from e


def _as_result_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "error" in raw:
        raise RuntimeError(f"server error: {raw['error']}")
    return [raw]


def _load_serving_metrics():
    """Import after this module finishes loading. rsteller_serving imports us."""
    from eval_spectre_rsteller_serving import (
        StreamAccumulator,
        _blank_stream_fields,
        apply_stream_observation,
        parse_sse_payload,
    )

    return (
        StreamAccumulator,
        apply_stream_observation,
        parse_sse_payload,
        _blank_stream_fields,
    )


def consume_sse_lines(
    lines: list[tuple[float, str]], client_e2e_s: float
) -> Any:
    """Fold already-timed SSE lines with the shared client-clock accumulator."""
    StreamAccumulator, _, parse_sse_payload, _ = _load_serving_metrics()
    acc = StreamAccumulator()
    for t_rel, line in lines:
        payload = parse_sse_payload(line)
        if payload is None:
            continue
        acc.add_event(t_rel, payload)
    return acc.finish(client_e2e_s)


def post_generate_stream(url: str, payload: dict[str, Any], timeout: float) -> Any:
    """Stream /generate and return a client-clock StreamObservation."""
    StreamAccumulator, _, parse_sse_payload, _ = _load_serving_metrics()
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    acc = StreamAccumulator()
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace")
            parsed = parse_sse_payload(line)
            if parsed is None:
                continue
            acc.add_event(time.perf_counter() - t0, parsed)
    return acc.finish(time.perf_counter() - t0)


def post_generate(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return _as_result_list(post_json(url, payload, timeout))[0]


def flush_cache(base_url: str, timeout: float) -> dict[str, Any]:
    """Wait until Target is idle, then flush. A zero-timeout flush races the warmup request."""
    url = f"{base_url}/flush_cache?timeout=30"
    print(f"  flush_cache -> {url}")
    try:
        response = post_json(url, None, timeout, method="POST")
    except Exception as e:
        raise RuntimeError(f"flush_cache failed: {e}") from e
    if isinstance(response, dict) and response.get("success") is False:
        raise RuntimeError(f"flush_cache rejected: {response}")
    return {"status": "http_success", "response": response}


def load_dataset(path: Path, max_items: int | None) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(raw)}")
    if max_items is not None and max_items > 0:
        return raw[:max_items]
    return raw


def chunks(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _num(meta: dict[str, Any], key: str) -> float | None:
    value = meta.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def extract_perf(
    item: dict[str, Any],
    generate_result: dict[str, Any],
    *,
    ttft_s: float | None,
    client_e2e_s: float | None,
) -> dict[str, Any]:
    meta = generate_result.get("meta_info") or {}
    text = generate_result.get("text") or ""
    toks = _num(meta, "completion_tokens")
    e2e = _num(meta, "e2e_latency")
    if e2e is None:
        e2e = client_e2e_s
    prefill_s = ttft_s
    decode_s: float | None = None
    if e2e is not None and prefill_s is not None and e2e > prefill_s:
        decode_s = e2e - prefill_s
    decode_tok_s: float | None = None
    if toks is not None and decode_s and decode_s > 0:
        decode_tok_s = toks / decode_s

    draft_num = _num(meta, "spec_draft_token_num")
    verify_ct = _num(meta, "spec_verify_ct")
    draft_per_verify: float | None = None
    if draft_num is not None and verify_ct and verify_ct > 0:
        draft_per_verify = draft_num / verify_ct

    rec = dict(item)
    rec["model_output"] = text
    ids = generate_result.get("output_ids")
    rec["output_ids"] = ids if isinstance(ids, list) else None
    rec["token_ids_complete"] = (
        isinstance(ids, list)
        and all(type(token) is int for token in ids)
        and toks is not None
        and len(ids) == toks
    )
    rec["finish_reason"] = meta.get("finish_reason")
    rec["response_meta_info"] = meta
    rec["completion_tokens"] = toks
    rec["e2e_latency"] = e2e
    rec["prefill_s"] = prefill_s
    rec["decode_s"] = decode_s
    rec["decode_tok_s"] = decode_tok_s
    rec["e2e_tok_s"] = toks / e2e if toks is not None and e2e and e2e > 0 else None
    rec["spec_accept_rate"] = _num(meta, "spec_accept_rate")
    rec["spec_accept_length"] = _num(meta, "spec_accept_length")
    rec["spec_verify_ct"] = verify_ct
    rec["spec_draft_token_num"] = draft_num
    rec["draft_tokens_per_verify"] = draft_per_verify
    rec["spec_accept_token_num"] = _num(meta, "spec_accept_token_num")
    # Missing means the server did not report fallback steps. Do not store 0.
    rec["spec_fallback_ct"] = _num(meta, "spec_fallback_ct")
    # Missing stays None. Weighted totals treat that as zero retractions.
    rec["total_retractions"] = _num(meta, "total_retractions")
    return rec


def one_payload(
    prompt: str, data_uri: str, sampling: dict[str, Any], stream: bool
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "text": prompt,
        "image_data": data_uri,
        "sampling_params": sampling,
    }
    if stream:
        payload["stream"] = True
    return payload


def prepare_request(
    item: dict[str, Any], img_dir: Path
) -> tuple[str, str] | tuple[None, str]:
    image_rel = item.get("image") or ""
    img_path = img_dir / image_rel
    if not image_rel or not img_path.is_file():
        return None, f"image not found: {img_path}"
    question = item.get("question") or ""
    return build_prompt(question), image_data_uri(img_path)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def print_item(idx: int, rec: dict[str, Any]) -> None:
    from eval_spectre_rsteller_serving import print_serving_item

    print_serving_item(idx, rec)


def append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def run_one(
    generate_url: str,
    item: dict[str, Any],
    img_dir: Path,
    sampling: dict[str, Any],
    timeout: float,
    stream: bool,
) -> dict[str, Any]:
    prompt, extra = prepare_request(item, img_dir)
    if prompt is None:
        rec = dict(item)
        rec["error"] = extra
        rec["model_output"] = ""
        _, _, _, blank_stream_fields = _load_serving_metrics()
        blank_stream_fields(rec)
        return rec
    payload = one_payload(prompt, extra, sampling, stream=stream)
    evidence = {
        "request_started_at": datetime.now(timezone.utc).isoformat(),
        "sampling_params": dict(sampling),
        "stream": stream,
        "request_fingerprint": hashlib.sha256(
            json.dumps(
                {"prompt": prompt, "image": extra, "sampling": sampling},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest(),
    }
    t0 = time.perf_counter()
    try:
        if stream:
            obs = post_generate_stream(generate_url, payload, timeout)
            _, apply_stream_observation, _, _ = _load_serving_metrics()
            result = {
                "text": obs.text,
                "output_ids": obs.output_ids,
                "meta_info": obs.meta_info,
            }
            rec = extract_perf(item, result, ttft_s=None, client_e2e_s=None)
            rec = apply_stream_observation(rec, obs)
        else:
            result = post_generate(generate_url, payload, timeout)
            client_e2e = time.perf_counter() - t0
            rec = extract_perf(item, result, ttft_s=None, client_e2e_s=client_e2e)
    except Exception as e:  # noqa: BLE001 — keep eval going
        rec = dict(item)
        rec["error"] = str(e)
        rec["model_output"] = ""
        elapsed = time.perf_counter() - t0
        rec["e2e_latency"] = elapsed
        _, _, _, blank_stream_fields = _load_serving_metrics()
        blank_stream_fields(rec)
        rec["client_e2e_s"] = elapsed
    rec.update(evidence)
    rec["request_finished_at"] = datetime.now(timezone.utc).isoformat()
    return rec


def run_chunk_concurrent(
    generate_url: str,
    chunk: list[tuple[int, dict[str, Any]]],
    img_dir: Path,
    sampling: dict[str, Any],
    timeout: float,
) -> tuple[float, list[tuple[int, dict[str, Any]]]]:
    n = len(chunk)
    out: list[tuple[int, dict[str, Any]] | None] = [None] * n

    def work(local_i: int) -> tuple[int, dict[str, Any]]:
        idx, item = chunk[local_i]
        rec = run_one(generate_url, item, img_dir, sampling, timeout, stream=True)
        return local_i, rec

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futs = [pool.submit(work, i) for i in range(n)]
        for fut in concurrent.futures.as_completed(futs):
            local_i, rec = fut.result()
            out[local_i] = (chunk[local_i][0], rec)
    wall = time.perf_counter() - t0
    results = [item for item in out if item is not None]
    return wall, results


def write_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    fields = closed_csv_fields()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header != fields:
            raise SystemExit(
                f"CSV header in {csv_path} does not match the current columns. "
                "Refusing to append. Use a new --output-csv."
            )
    with csv_path.open("a" if file_exists else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def create_run_paths(jsonl: Path, csv_path: Path) -> tuple[str, Path, Path, Path]:
    """Treat CLI output paths as stems; never truncate another run's files."""
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    result = jsonl.with_name(f"{jsonl.stem}.{run_id}{jsonl.suffix}")
    summary = csv_path.with_name(f"{csv_path.stem}.{run_id}{csv_path.suffix}")
    manifest = result.with_suffix(".run.json")
    for path in (result, summary, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Reserve exclusively, including CSV: parallel runs cannot share it.
        with path.open("x", encoding="utf-8"):
            pass
    return run_id, result, summary, manifest


def server_snapshot(base_url: str, timeout: float) -> dict[str, Any]:
    """Best-effort configuration evidence; exclude credentials/internal state."""
    fields = (
        "version",
        "model_path",
        "tokenizer_path",
        "revision",
        "dtype",
        "quantization",
        "kv_cache_dtype",
        "device",
        "tp_size",
        "page_size",
        "random_seed",
        "enable_deterministic_inference",
        "disable_radix_cache",
        "disable_cuda_graph",
        "cuda_graph_bs",
        "attention_backend",
        "speculative_algorithm",
        "speculative_verify_mode",
        "speculative_rpd_tau",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "standalone_remote_max_batch_size",
        "stream_interval",
        "disable_overlap_schedule",
        "incremental_streaming_output",
    )
    try:
        info = post_json(
            f"{base_url}/server_info", None, min(timeout, 10), method="GET"
        )
        return {
            "status": "available",
            "settings": {k: info[k] for k in fields if k in info},
        }
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc)}


def spec_condition_columns(snapshot: dict[str, Any]) -> dict[str, str]:
    """Algorithm is AR when a readable snapshot has speculative decoding off.

    A failed ``/server_info`` is unknown. Recording it as AR would hide an
    SR run whose configuration could not be read.
    """
    if snapshot.get("status") != "available":
        return {"Algorithm": "unknown", "Spec Config": ""}
    settings = snapshot.get("settings") or {}
    algorithm = settings.get("speculative_algorithm") or "AR"
    if algorithm == "AR":
        config = ""
    else:
        config = (
            f"steps={settings.get('speculative_num_steps')}"
            f"/topk={settings.get('speculative_eagle_topk')}"
            f"/ndt={settings.get('speculative_num_draft_tokens')}"
        )
    return {"Algorithm": str(algorithm), "Spec Config": config}


def warn_eval_conditions(
    snapshot: dict[str, Any], max_concurrency: int | None, flush_cache: bool
) -> None:
    """Warn only. Callers keep their existing defaults."""
    if not flush_cache:
        print(
            "WARNING: --flush-cache is off. Item 0 can hit the radix cache "
            "and understate TTFT."
        )
    if snapshot.get("status") != "available":
        print(
            "WARNING: server snapshot unavailable; cannot check whether an "
            "SR batch will silently fall back to AR."
        )
        return
    settings = snapshot.get("settings") or {}
    if settings.get("speculative_algorithm") != "STANDALONE_REMOTE":
        return
    limit = settings.get("standalone_remote_max_batch_size")
    if not isinstance(limit, int):
        print(
            "WARNING: standalone_remote_max_batch_size is missing from the "
            "server snapshot; cannot check SR fallback risk."
        )
        return
    if max_concurrency is None or max_concurrency > limit:
        shown = "unlimited" if max_concurrency is None else str(max_concurrency)
        print(
            "WARNING: SR max_concurrency="
            f"{shown} is above standalone_remote_max_batch_size={limit}. "
            "Larger batches skip the draft RPC and the measured rows are AR."
        )


def compare_records(
    baseline: list[dict[str, Any]], current: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compare complete server token IDs. Never infer IDs from decoded text."""

    def indexed(rows):
        result = {}
        for row in rows:
            key = row["global_index"]
            if key in result:
                raise ValueError(f"duplicate global_index in comparison: {key}")
            result[key] = row
        return result

    before, after = indexed(baseline), indexed(current)
    comparisons = []
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        entry = {"global_index": key}
        if old is None or new is None:
            entry["status"] = "missing_request"
        elif old.get("error") or new.get("error"):
            entry["status"] = "request_failed"
        elif not old.get("request_fingerprint") or not new.get("request_fingerprint"):
            entry["status"] = "request_identity_unavailable"
        elif old["request_fingerprint"] != new["request_fingerprint"]:
            entry["status"] = "request_mismatch"
        else:
            context_fields = (
                "batch_size",
                "cache_policy",
                "warmup_enabled",
                "stream",
                "chunk_index",
            )
            entry["context_differences"] = {
                k: {"baseline": old.get(k), "current": new.get(k)}
                for k in context_fields
                if old.get(k) != new.get(k)
            }
            entry["text_equal"] = old.get("model_output") == new.get("model_output")
            entry["finish_reason_equal"] = old.get("finish_reason") == new.get(
                "finish_reason"
            )
            if not old.get("token_ids_complete") or not new.get("token_ids_complete"):
                entry["status"] = "token_ids_unavailable"
            else:
                left, right = old["output_ids"], new["output_ids"]
                pos = next(
                    (i for i, (a, b) in enumerate(zip(left, right)) if a != b), None
                )
                if pos is None and len(left) != len(right):
                    pos = min(len(left), len(right))
                entry.update(
                    status="equal_tokens" if pos is None else "different_tokens",
                    baseline_length=len(left),
                    current_length=len(right),
                    first_difference_index=pos,
                    baseline_token=(
                        left[pos] if pos is not None and pos < len(left) else None
                    ),
                    current_token=(
                        right[pos] if pos is not None and pos < len(right) else None
                    ),
                )
        comparisons.append(entry)
    return comparisons


def call_metrics_script(jsonl: Path, csv_path: Path) -> None:
    script = HERE / "eval_rsteller_metrics.py"
    cmd = [sys.executable, str(script), "--jsonl", str(jsonl), "--csv", str(csv_path)]
    print(f"running accuracy script: {' '.join(cmd)}")
    try:
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            print(f"accuracy script exited {completed.returncode}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001 — perf CSV already written
        print(f"accuracy script failed: {e}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPECTRE RSTeller evaluation client")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=1, help="Closed-loop concurrency")
    p.add_argument("--max-items", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--data-file", type=Path, default=DEFAULT_DATA)
    p.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    p.add_argument(
        "--output-jsonl",
        type=Path,
        default=DEFAULT_RESULT_DIR / "RSTeller_spectre_results.jsonl",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_RESULT_DIR / "RSTeller_spectre_statistics.csv",
    )
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument(
        "--compare-jsonl", type=Path, help="Compare token IDs with a previous run"
    )
    p.add_argument(
        "--flush-cache",
        action="store_true",
        help="POST /flush_cache after warmup and before each chunk",
    )
    p.add_argument(
        "--skip-metrics",
        action="store_true",
        help="Do not call eval_rsteller_metrics.py after generation",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.max_items < 1:
        raise SystemExit("--max-items must be >= 1")

    mode = "serial" if args.batch_size == 1 else "concurrent"
    generate_url = f"http://{args.host}:{args.port}/generate"
    base_url = f"http://{args.host}:{args.port}"
    sampling = {
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }
    baseline = None
    if args.compare_jsonl is not None:
        with args.compare_jsonl.open(encoding="utf-8") as previous:
            baseline = [json.loads(line) for line in previous if line.strip()]
        # Reject malformed/duplicate request keys before sending any requests.
        compare_records(baseline, [])

    dataset = load_dataset(args.data_file, args.max_items)
    print(f"loaded {len(dataset)} items from {args.data_file}")
    print(
        f"target={generate_url}  batch_size={args.batch_size}  mode={mode}  "
        f"max_new_tokens={args.max_new_tokens}"
    )

    cli_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    run_id, args.output_jsonl, args.output_csv, manifest_path = create_run_paths(
        args.output_jsonl, args.output_csv
    )
    cache_policy = (
        "flush_after_warmup_and_before_chunk"
        if args.flush_cache
        else "reuse_uncontrolled_initial_cache"
    )
    manifest = {
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "arguments": cli_args,
        "sampling_params": sampling,
        "cache_policy": cache_policy,
        "server": server_snapshot(base_url, args.timeout),
        "request_order": list(range(len(dataset))),
        "concurrent_order_note": "Dataset submission order; server scheduling order is not controlled.",
        "results_jsonl": str(args.output_jsonl),
        "summary_csv": str(args.output_csv),
        "flush_events": [],
    }

    def save_manifest():
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def record_flush(stage):
        event = dict(flush_cache(base_url, args.timeout), stage=stage)
        manifest["flush_events"].append(event)
        save_manifest()
        return event

    save_manifest()
    print(f"run_id={run_id}  manifest={manifest_path}")
    warn_eval_conditions(manifest["server"], args.batch_size, bool(args.flush_cache))

    if not args.no_warmup and dataset:
        print("=== warmup (first item, discarded) ===")
        manifest["warmup_result"] = run_one(
            generate_url,
            dataset[0],
            args.img_dir,
            sampling,
            args.timeout,
            stream=False,
        )
        save_manifest()
        if args.flush_cache:
            record_flush("after_warmup")

    records: list[dict[str, Any]] = []
    total_wall = 0.0
    indexed = list(enumerate(dataset))
    groups = chunks(indexed, args.batch_size)
    n_groups = len(groups)

    for g_i, group in enumerate(groups):
        print(f"=== chunk {g_i + 1}/{n_groups}  n={len(group)} ===")
        flush_event = None
        if args.flush_cache:
            flush_event = record_flush(f"before_chunk_{g_i}")

        if args.batch_size == 1:
            idx, item = group[0]
            t0 = time.perf_counter()
            rec = run_one(
                generate_url,
                item,
                args.img_dir,
                sampling,
                args.timeout,
                stream=True,
            )
            wall = time.perf_counter() - t0
            chunk_results = [(idx, rec)]
        else:
            wall, chunk_results = run_chunk_concurrent(
                generate_url, group, args.img_dir, sampling, args.timeout
            )

        total_wall += wall
        chunk_recs = []
        for idx, rec in chunk_results:
            rec["batch_wall_s"] = wall
            rec["chunk_index"] = g_i
            rec["global_index"] = idx
            rec["run_id"] = run_id
            rec["batch_size"] = args.batch_size
            rec["cache_policy"] = cache_policy
            rec["cache_flush"] = flush_event
            rec["warmup_enabled"] = not args.no_warmup
            print_item(idx, rec)
            append_jsonl(args.output_jsonl, rec)
            records.append(rec)
            chunk_recs.append(rec)
        toks = sum(
            r["completion_tokens"]
            for r in chunk_recs
            if isinstance(r.get("completion_tokens"), (int, float))
        )
        print(
            f"  chunk wall={wall:.3f}s  toks={toks}  tok/s={toks / wall if wall else 0:.2f}"
        )

    from eval_spectre_rsteller_serving import (
        format_serving_summary,
        metric_csv_values,
        summarize_serving,
    )

    stats = summarize_serving(records, total_wall)
    row = {
        "Test Time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "batch_size": args.batch_size,
        "mode": mode,
        **spec_condition_columns(manifest["server"]),
    }
    row.update(metric_csv_values(stats))
    write_csv_row(args.output_csv, row)
    print(
        format_serving_summary(stats, total_wall).replace(
            "summary ",
            f"summary mode={mode} batch_size={args.batch_size}  ",
            1,
        )
    )
    print(f"wrote {args.output_jsonl}")
    print(f"wrote {args.output_csv}")

    manifest.update(
        status="generation_complete",
        finished_at=datetime.now(timezone.utc).isoformat(),
        total_chunk_wall_s=total_wall,
        summary=stats,
    )
    if baseline is not None:
        manifest["comparison"] = {
            "baseline": str(args.compare_jsonl),
            "note": "Token equality only; inspect both run manifests and flush outcomes before attributing differences.",
            "requests": compare_records(baseline, records),
        }
        print(f"comparison saved in {manifest_path}")
    save_manifest()

    if not args.skip_metrics:
        call_metrics_script(args.output_jsonl, args.output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
