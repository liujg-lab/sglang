#!/usr/bin/env python3
"""Hash the NPU datasets this run reads. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

FILES = {
    "mtbench": Path(
        "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl"
    ),
    "gsm8k_test": Path(
        "/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl"
    ),
    "gsm8k_train": Path(
        "/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl"
    ),
}


def rows_of(raw):
    lines = [line for line in raw.splitlines() if line.strip()]
    for line in lines:
        json.loads(line)
    return lines


def main():
    result = {}
    expected = {"mtbench": 80, "gsm8k_test": 1319, "gsm8k_train": 7473}
    for name, path in FILES.items():
        raw = path.read_bytes()
        lines = rows_of(raw)
        if len(lines) != expected[name]:
            raise SystemExit(f"{name} has {len(lines)} rows, expected {expected[name]}")
        result[name] = {
            "path": str(path),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "rows": len(lines),
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
