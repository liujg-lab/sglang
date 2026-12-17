#!/usr/bin/env python3
"""SR 调参混合集 serving 客户端（开放到达 + 流式百分位）。

功能
    HTTP 客户端，打已启动的 Target（默认 :30000），不拉起服务。
    到达模型和客户端计时与 eval_spectre_textbench_serving.py 相同：Poisson / burst
    到达、客户端 TTFT / Decode / E2E、服务端投机 meta_info。
    一次运行打完读入的全部条目，四个来源在同一段开放到达里，不拆成四轮。

数据集
    默认 /home_18T/liujg/alpaca_and_MT_bench_and_humaneval/sr_tune_mix10.jsonl。
    每行使用已经写好的 prompt 作为 /generate 的 text，不再套模板。
    dataset 只接受 alpaca、humaneval、mtbench、gsm8k。

采样
    Alpaca、HumanEval、MT-bench 不设 stop，也不做重复行中止。
    GSM8K 使用 eval_spectre_gsm8k_serving.py 的 stop "\\nQuestion:"、长行重复
    3 次则中止，并用该行的 answer 做 #### 计分。准确率分母只计无 error 的
    GSM8K 行。

运行（仓库根目录，Target 已启动）
    python test_sglang_liujg/evaluation/eval_spectre_sr_tune_mix_serving.py \\
      --port 30000 --max-concurrency 1
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_spectre_gsm8k_serving import (  # noqa: E402
    _ACCURACY_FIELDS,
    STOP_STRING,
    async_run_one as gsm8k_run_one,
    format_accuracy,
    print_gsm8k_item,
    summarize_accuracy,
)
from eval_spectre_rsteller import (  # noqa: E402
    _fmt,
    append_jsonl,
    create_run_paths,
    extract_perf,
    flush_cache,
    server_snapshot,
    spec_condition_columns,
    warn_eval_conditions,
)
from eval_spectre_rsteller_serving import (  # noqa: E402
    AIOHTTP_READ_BUFSIZE,
    CSV_FIELDS as SERVING_CSV_FIELDS,
    _blank_stream_fields,
    _csv_num,
    apply_stream_observation,
    async_post_generate_stream,
    format_serving_summary,
    get_request,
    metric_csv_values,
    print_serving_item,
    summarize_serving,
)

DATA_FILE = Path("/home_18T/liujg/alpaca_and_MT_bench_and_humaneval/sr_tune_mix10.jsonl")
DATASET_ORDER = ("alpaca", "humaneval", "mtbench", "gsm8k")
DATASET_LABEL = "sr_tune_mix10"
DEFAULT_RESULT_DIR = HERE.parent / "result"
DEFAULT_MAX_ITEMS = 40
PROMPT_PREFIX = "<|im_start|>user"

_DROPPED_METRIC_FIELDS = (
    "Avg BLEU",
    "Avg ROUGE-1",
    "Avg ROUGE-2",
    "Avg ROUGE-L",
)
CSV_FIELDS: list[str] = []
for _name in SERVING_CSV_FIELDS:
    if _name in _DROPPED_METRIC_FIELDS:
        continue
    CSV_FIELDS.append(_name)
    if _name == "traffic":
        CSV_FIELDS.append("Dataset")
CSV_FIELDS.extend(_ACCURACY_FIELDS)


def load_mix(path: Path, max_items: int) -> list[dict[str, Any]]:
    """First ``max_items`` objects. ``prompt`` is sent unchanged."""
    if not path.is_file():
        raise SystemExit(f"data file not found: {path}")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if len(items) >= max_items:
                break
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_number}: expected a JSON object")
            items.append(_parse_row(row, path, line_number))
    return items


def _parse_row(row: dict[str, Any], path: Path, line_number: int) -> dict[str, Any]:
    dataset = row.get("dataset")
    if dataset not in DATASET_ORDER:
        raise SystemExit(
            f"{path}:{line_number}: dataset must be one of {', '.join(DATASET_ORDER)}"
        )
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise SystemExit(f"{path}:{line_number}: sample_id must be a non-empty string")
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.startswith(PROMPT_PREFIX):
        raise SystemExit(
            f"{path}:{line_number}: prompt must be a string starting with {PROMPT_PREFIX}"
        )
    if dataset == "gsm8k":
        answer = row.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise SystemExit(f"{path}:{line_number}: answer must be a non-empty string")
    item = dict(row)
    item["id"] = f"{dataset}/{sample_id}"
    return item


def sampling_for(item: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    sampling: dict[str, Any] = {
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }
    if item["dataset"] == "gsm8k":
        sampling["stop"] = [STOP_STRING]
    return sampling


def metric_row(stats: dict[str, Any]) -> dict[str, str]:
    values = metric_csv_values(stats)
    for name in _DROPPED_METRIC_FIELDS:
        values.pop(name, None)
    return values


def accuracy_cells(accuracy: dict[str, Any]) -> dict[str, str]:
    return {
        "Accuracy": _csv_num(accuracy["accuracy"], 4),
        "Correct": str(accuracy["correct"]),
        "Wrong": str(accuracy["wrong"]),
        "Invalid Answers": str(accuracy["invalid"]),
        "Truncated": str(accuracy["truncated"]),
        "Scored": str(accuracy["scored"]),
    }


def write_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), None)
        if header != CSV_FIELDS:
            raise SystemExit(
                f"CSV header in {csv_path} does not match the current columns. "
                "Refusing to append. Use a new --output-csv."
            )
    mode = "a" if file_exists else "w"
    with csv_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def format_dataset_decode(dataset: str, stats: dict[str, Any]) -> str:
    """Request-level decode speed. Wall throughput belongs to the mixed run."""
    return (
        f"dataset={dataset}  items={stats['n_ok']}/{stats['n_total']}  "
        f"toks={stats['total_tokens']:.0f}  "
        f"decode_tok/s={_fmt(stats['decode_tok_s'])}"
    )


async def async_run_text(
    session: Any,
    generate_url: str,
    item: dict[str, Any],
    sampling: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "text": item["prompt"],
        "sampling_params": sampling,
        "stream": True,
    }
    t0 = time.perf_counter()
    try:
        obs = await async_post_generate_stream(session, generate_url, payload)
        result = {
            "text": obs.text,
            "output_ids": obs.output_ids,
            "meta_info": obs.meta_info,
        }
        rec = extract_perf(item, result, ttft_s=None, client_e2e_s=None)
        return apply_stream_observation(rec, obs)
    except Exception as exc:  # noqa: BLE001 — keep eval going
        rec = dict(item)
        rec["error"] = str(exc)
        rec["model_output"] = ""
        elapsed = time.perf_counter() - t0
        rec["e2e_latency"] = elapsed
        _blank_stream_fields(rec)
        rec["client_e2e_s"] = elapsed
        return rec


async def async_run_one(
    session: Any,
    generate_url: str,
    abort_url: str,
    item: dict[str, Any],
    sampling: dict[str, Any],
) -> dict[str, Any]:
    if item["dataset"] == "gsm8k":
        return await gsm8k_run_one(session, generate_url, abort_url, item, sampling)
    return await async_run_text(session, generate_url, item, sampling)


async def run_benchmark(args: argparse.Namespace) -> int:
    import aiohttp

    generate_url = f"http://{args.host}:{args.port}/generate"
    base_url = f"http://{args.host}:{args.port}"
    abort_url = f"{base_url}/abort_request"
    items = load_mix(args.data_file, args.max_items)
    if not items:
        raise SystemExit(f"no items loaded from {args.data_file}")
    indexed = list(enumerate(items))
    conc = args.max_concurrency if args.max_concurrency else "not set"
    rate_s = "inf" if args.request_rate == float("inf") else str(args.request_rate)
    counts = {name: sum(item["dataset"] == name for item in items) for name in DATASET_ORDER}
    print(
        f"loaded {len(items)} items from {args.data_file}  "
        + "  ".join(f"{name}={counts[name]}" for name in DATASET_ORDER)
    )
    print(
        f"target={generate_url}  traffic=open  request_rate={rate_s}  "
        f"max_concurrency={conc}  max_new_tokens={args.max_new_tokens}"
    )
    snapshot = server_snapshot(base_url, args.timeout)
    warn_eval_conditions(snapshot, args.max_concurrency, bool(args.flush_cache))
    conditions = spec_condition_columns(snapshot)
    run_id, jsonl_path, csv_path, manifest_path = create_run_paths(
        args.output_jsonl, args.output_csv
    )
    print(f"run_id={run_id}  manifest={manifest_path}")

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(
        timeout=timeout, read_bufsize=AIOHTTP_READ_BUFSIZE
    ) as session:
        if not args.no_warmup:
            print("=== warmup (first item, discarded) ===")
            warmup = await async_run_one(
                session,
                generate_url,
                abort_url,
                items[0],
                sampling_for(items[0], args),
            )
            if warmup.get("error"):
                raise RuntimeError(f"Warmup failed: {warmup['error']}")
            print("warmup ok")
            if args.flush_cache:
                flush_cache(base_url, args.timeout)

        semaphore = (
            asyncio.Semaphore(args.max_concurrency) if args.max_concurrency else None
        )

        async def limited(idx: int, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            sampling = sampling_for(item, args)

            async def run() -> dict[str, Any]:
                return await async_run_one(
                    session, generate_url, abort_url, item, sampling
                )

            if semaphore is None:
                rec = await run()
            else:
                async with semaphore:
                    rec = await run()
            return idx, rec

        print("=== main run ===")
        t0 = time.perf_counter()
        tasks: list[asyncio.Task[tuple[int, dict[str, Any]]]] = []
        async for idx, item in get_request(indexed, args.request_rate):
            tasks.append(asyncio.create_task(limited(idx, item)))
        paired = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    records: list[dict[str, Any]] = []
    for idx, rec in sorted(paired, key=lambda pair: pair[0]):
        rec["global_index"] = idx
        if rec.get("dataset") == "gsm8k":
            print_gsm8k_item(idx, rec)
        else:
            print_serving_item(idx, rec)
        append_jsonl(jsonl_path, rec)
        records.append(rec)

    stats = summarize_serving(records, wall)
    gsm_records = [rec for rec in records if rec.get("dataset") == "gsm8k"]
    accuracy = summarize_accuracy(gsm_records)
    row = {
        "Test Time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "request_rate": rate_s,
        "max_concurrency": args.max_concurrency if args.max_concurrency else "",
        "traffic": "open",
        "Dataset": DATASET_LABEL,
        **conditions,
    }
    row.update(metric_row(stats))
    row.update(accuracy_cells(accuracy))
    write_csv_row(csv_path, row)
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "dataset": DATASET_LABEL,
                "data_file": str(args.data_file),
                "max_items": args.max_items,
                "loaded_items": len(items),
                "loaded_by_dataset": counts,
                "server": snapshot,
                "results_jsonl": str(jsonl_path),
                "summary_csv": str(csv_path),
                "summary": stats,
                "gsm8k_accuracy": accuracy,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(format_serving_summary(stats, wall))
    print(format_accuracy(accuracy))
    for name in DATASET_ORDER:
        subset = [rec for rec in records if rec.get("dataset") == name]
        if not subset:
            continue
        # wall_s is unused for decode_tok_s. Pass 0 so wall rates stay empty.
        subset_stats = summarize_serving(subset, 0.0)
        print(format_dataset_decode(name, subset_stats))
    print(f"wrote {jsonl_path}")
    print(f"wrote {csv_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SR tune-mix serving evaluation (open-loop, one mixed run)"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--request-rate",
        type=float,
        default=float("inf"),
        help="Arrivals per second. inf sends all requests immediately (burst). "
        "Finite values use a Poisson process. Default: inf.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Cap on in-flight requests (asyncio.Semaphore). Default: unlimited.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=DEFAULT_MAX_ITEMS,
        help="Upper bound on items, in file order. Default: 40.",
    )
    parser.add_argument("--data-file", type=Path, default=DATA_FILE)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=DEFAULT_RESULT_DIR / "sr_tune_mix10_spectre_serving_results.jsonl",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_RESULT_DIR / "sr_tune_mix10_spectre_serving_statistics.csv",
    )
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--flush-cache",
        action="store_true",
        help="POST /flush_cache after warmup, once before the main run",
    )
    parser.add_argument("--seed", type=int, default=1, help="RNG seed for Poisson arrivals")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_items < 1:
        raise SystemExit("--max-items must be >= 1")
    if args.max_concurrency is not None and args.max_concurrency < 1:
        raise SystemExit("--max-concurrency must be >= 1")
    if args.request_rate <= 0:
        raise SystemExit("--request-rate must be > 0")
    random.seed(args.seed)
    return asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    raise SystemExit(main())
