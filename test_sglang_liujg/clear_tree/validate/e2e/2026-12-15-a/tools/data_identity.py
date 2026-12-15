#!/usr/bin/env python3
"""Hash the NPU text files this run reads. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

FILES = {
    "GSM8K-test": Path("/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl"),
    "GSM8K-train": Path("/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl"),
    "Alpaca": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl"),
    "HumanEval": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/HumanEval.jsonl"),
    "MT-bench": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl"),
}
EXACT = {"MT-bench": 80}
MINIMUM = {
    "GSM8K-test": 100,
    "GSM8K-train": 4,
    "Alpaca": 100,
    "HumanEval": 100,
}


def item_count(raw):
    stripped = raw.lstrip()
    lines = [line for line in raw.splitlines() if line.strip()]
    if stripped.startswith(b"["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise SystemExit("dataset file is not a JSON array")
        return lines, data
    rows = [json.loads(line) for line in lines]
    return lines, rows


def main():
    result = {}
    for label, path in FILES.items():
        raw = path.read_bytes()
        lines, rows = item_count(raw)
        items = len(rows)
        if label in EXACT and items != EXACT[label]:
            raise SystemExit(f"{label} has {items} items, expected {EXACT[label]}")
        need = MINIMUM.get(label)
        if need is not None and items < need:
            raise SystemExit(f"{label} has {items} items, need at least {need}")
        result[label] = {
            "path": str(path),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "lines": len(lines),
            "items": items,
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
