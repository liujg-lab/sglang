#!/usr/bin/env python3
"""Alpaca / HumanEval / MT-bench serving 评测客户端（开放到达 + 流式百分位）。

功能
    HTTP 客户端，打已启动的 Target（默认 :30000），不拉起服务。
    到达模型和客户端计时与 eval_spectre_rsteller_serving.py 相同：Poisson / burst
    到达、客户端 TTFT / Decode / E2E、服务端投机 meta_info。
    三个数据集都是纯文本，不传 image_data，不设置 ignore_eos。
    不调用精度脚本，CSV 不含 BLEU / ROUGE，也不计算准确率、pass@k 或裁判分。

    --max-items 默认 100，是上限。数据集不少于 100 条时取文件顺序的前 100 条；
    不足 100 条时测完全部，不补样本。当前文件：Alpaca 52002 取 100，
    HumanEval 164 取 100，MT-bench 80 题全测。

数据集
    根目录 /home_18T/liujg/alpaca_and_MT_bench_and_humaneval。
    Prompt 套与 eval_spectre_text_serving.py 相同的 Qwen 模板。
    Alpaca     instruction；input 非空时追加空行和 Input:。不写入参考 output。
    HumanEval  该条 prompt 原文。不设官方 stop，不停在函数结束。不写入
               canonical_solution 和 test。
    MT-bench   只用 turns[0]。每题一条独立请求。jsonl 另记 question_id、category。

    --dataset all 按 alpaca、humaneval、mtbench 各跑一轮，各自 warmup、墙钟和输出文件。

运行（仓库根目录，Target 已启动）
    python test_sglang_liujg/evaluation/eval_spectre_textbench_serving.py \\
      --dataset mtbench --port 30000 --max-concurrency 4
    python test_sglang_liujg/evaluation/eval_spectre_textbench_serving.py \\
      --dataset all --port 30000 --max-concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_spectre_rsteller import (  # noqa: E402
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
    apply_stream_observation,
    async_post_generate_stream,
    format_serving_summary,
    get_request,
    metric_csv_values,
    print_serving_item,
    summarize_serving,
)

DATA_ROOT = Path(
    os.environ.get("CT_TEXT_ROOT", "/home_18T/liujg/alpaca_and_MT_bench_and_humaneval")
)
DATASET_FILES = {
    "alpaca": DATA_ROOT / "alpaca_data_transform.jsonl",
    "humaneval": DATA_ROOT / "HumanEval.jsonl",
    "mtbench": DATA_ROOT / "mt_bench" / "question.jsonl",
}
DATASET_ORDER = ("alpaca", "humaneval", "mtbench")
DEFAULT_RESULT_DIR = HERE.parent / "result"
DEFAULT_MAX_ITEMS = 100

_DROPPED_METRIC_FIELDS = (
    "Avg BLEU",
    "Avg ROUGE-1",
    "Avg ROUGE-2",
    "Avg ROUGE-L",
)
CSV_FIELDS = []
for _name in SERVING_CSV_FIELDS:
    if _name in _DROPPED_METRIC_FIELDS:
        continue
    CSV_FIELDS.append(_name)
    if _name == "traffic":
        CSV_FIELDS.append("Dataset")


def build_text_prompt(question: str) -> str:
    return (
        "<|im_start|>user\n"
        f"{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _require_text(value: Any, path: Path, line_number: int, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"{path}:{line_number}: {field} must be a non-empty string")
    return value


def _alpaca_question(row: dict[str, Any], path: Path, line_number: int) -> str:
    instruction = _require_text(row.get("instruction"), path, line_number, "instruction")
    extra = row.get("input") or ""
    if not isinstance(extra, str):
        raise SystemExit(f"{path}:{line_number}: input must be a string")
    if extra.strip():
        return f"{instruction}\n\nInput:\n{extra.strip()}"
    return instruction


def _parse_row(
    dataset: str, row: dict[str, Any], path: Path, line_number: int, index: int
) -> dict[str, Any]:
    if dataset == "alpaca":
        return {
            "dataset": dataset,
            "sample_id": str(index),
            "question": _alpaca_question(row, path, line_number),
        }
    if dataset == "humaneval":
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise SystemExit(f"{path}:{line_number}: task_id must be a non-empty string")
        return {
            "dataset": dataset,
            "sample_id": task_id,
            "question": _require_text(row.get("prompt"), path, line_number, "prompt"),
        }
    question_id = row.get("question_id")
    if type(question_id) is not int:
        raise SystemExit(f"{path}:{line_number}: question_id must be an int")
    turns = row.get("turns")
    if not isinstance(turns, list) or not turns:
        raise SystemExit(f"{path}:{line_number}: turns must be a non-empty list")
    category = row.get("category")
    if category is not None and not isinstance(category, str):
        raise SystemExit(f"{path}:{line_number}: category must be a string")
    return {
        "dataset": dataset,
        "sample_id": str(question_id),
        "question_id": question_id,
        "category": category,
        "question": _require_text(turns[0], path, line_number, "turns[0]"),
    }


def load_dataset(dataset: str, max_items: int) -> list[dict[str, Any]]:
    """First ``max_items`` rows, or the whole file when it is shorter."""
    if dataset not in DATASET_FILES:
        raise SystemExit(f"unknown dataset {dataset!r}")
    path = DATASET_FILES[dataset]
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
                raise SystemExit(
                    f"{path}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_number}: expected a JSON object")
            items.append(_parse_row(dataset, row, path, line_number, len(items)))
    return items


def default_output_paths(dataset: str) -> tuple[Path, Path]:
    return (
        DEFAULT_RESULT_DIR / f"{dataset}_spectre_serving_results.jsonl",
        DEFAULT_RESULT_DIR / f"{dataset}_spectre_serving_statistics.csv",
    )


def resolve_output_paths(
    dataset: str, output_jsonl: Path | None, output_csv: Path | None, multi: bool
) -> tuple[Path, Path]:
    """Per-dataset files. ``all`` inserts the dataset name into an explicit path."""
    jsonl, csv_path = default_output_paths(dataset)
    if output_jsonl is not None:
        jsonl = output_jsonl
        if multi and dataset not in jsonl.stem:
            jsonl = jsonl.with_name(f"{jsonl.stem}.{dataset}{jsonl.suffix}")
    if output_csv is not None:
        csv_path = output_csv
        if multi and dataset not in csv_path.stem:
            csv_path = csv_path.with_name(f"{csv_path.stem}.{dataset}{csv_path.suffix}")
    return jsonl, csv_path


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


def metric_row(stats: dict[str, Any]) -> dict[str, str]:
    values = metric_csv_values(stats)
    for name in _DROPPED_METRIC_FIELDS:
        values.pop(name, None)
    return values


async def async_run_one(
    session: Any,
    generate_url: str,
    item: dict[str, Any],
    sampling: dict[str, Any],
) -> dict[str, Any]:
    question = item.get("question") or ""
    if not str(question).strip():
        rec = dict(item)
        rec["error"] = "empty question"
        rec["model_output"] = ""
        _blank_stream_fields(rec)
        return rec
    payload = {
        "text": build_text_prompt(str(question)),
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


async def run_benchmark(args: argparse.Namespace, dataset: str) -> int:
    import aiohttp

    generate_url = f"http://{args.host}:{args.port}/generate"
    base_url = f"http://{args.host}:{args.port}"
    sampling = {
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }
    items = load_dataset(dataset, args.max_items)
    if not items:
        raise SystemExit(f"no items loaded for {dataset}")
    indexed = list(enumerate(items))
    conc = args.max_concurrency if args.max_concurrency else "not set"
    rate_s = "inf" if args.request_rate == float("inf") else str(args.request_rate)
    jsonl_path, csv_path = resolve_output_paths(
        dataset,
        args.output_jsonl,
        args.output_csv,
        multi=args.dataset == "all",
    )
    print(
        f"loaded {len(items)} {dataset} items from {DATASET_FILES[dataset]}  "
        f"max_items={args.max_items}"
    )
    print(
        f"target={generate_url}  traffic=open  request_rate={rate_s}  "
        f"max_concurrency={conc}  max_new_tokens={args.max_new_tokens}"
    )
    snapshot = server_snapshot(base_url, args.timeout)
    warn_eval_conditions(snapshot, args.max_concurrency, bool(args.flush_cache))
    conditions = spec_condition_columns(snapshot)
    run_id, jsonl_path, csv_path, manifest_path = create_run_paths(jsonl_path, csv_path)
    print(f"run_id={run_id}  manifest={manifest_path}")

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(
        timeout=timeout, read_bufsize=AIOHTTP_READ_BUFSIZE
    ) as session:
        if not args.no_warmup:
            print("=== warmup (first item, discarded) ===")
            warmup = await async_run_one(session, generate_url, items[0], sampling)
            if warmup.get("error"):
                raise RuntimeError(f"Warmup failed: {warmup['error']}")
            print("warmup ok")
            if args.flush_cache:
                flush_cache(base_url, args.timeout)

        semaphore = (
            asyncio.Semaphore(args.max_concurrency) if args.max_concurrency else None
        )

        async def limited(idx: int, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            if semaphore is None:
                rec = await async_run_one(session, generate_url, item, sampling)
            else:
                async with semaphore:
                    rec = await async_run_one(session, generate_url, item, sampling)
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
        print_serving_item(idx, rec)
        append_jsonl(jsonl_path, rec)
        records.append(rec)

    stats = summarize_serving(records, wall)
    row = {
        "Test Time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "request_rate": rate_s,
        "max_concurrency": args.max_concurrency if args.max_concurrency else "",
        "traffic": "open",
        "Dataset": dataset,
        **conditions,
    }
    row.update(metric_row(stats))
    write_csv_row(csv_path, row)
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "dataset": dataset,
                "data_file": str(DATASET_FILES[dataset]),
                "max_items": args.max_items,
                "loaded_items": len(items),
                "server": snapshot,
                "results_jsonl": str(jsonl_path),
                "summary_csv": str(csv_path),
                "summary": stats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(format_serving_summary(stats, wall))
    print(f"wrote {jsonl_path}")
    print(f"wrote {csv_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Alpaca, HumanEval, and MT-bench serving evaluation (open-loop)"
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=[*DATASET_ORDER, "all"],
        help="alpaca, humaneval, mtbench, or all three in that order.",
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
        help="Upper bound on items. A shorter dataset is used in full. Default: 100.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Result jsonl stem. Default: result/<dataset>_spectre_serving_results.jsonl. "
        "With --dataset all, the dataset name is inserted into an explicit stem.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Summary CSV stem. Default: result/<dataset>_spectre_serving_statistics.csv.",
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
    datasets = DATASET_ORDER if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        random.seed(args.seed)
        status = asyncio.run(run_benchmark(args, dataset))
        if status != 0:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
