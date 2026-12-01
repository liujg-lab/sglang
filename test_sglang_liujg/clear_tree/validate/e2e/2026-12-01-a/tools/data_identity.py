#!/usr/bin/env python3
"""Hash the NPU text files this run will read. No network and no metric packages."""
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
MINIMUM = {"GSM8K-test": 100, "GSM8K-train": 4, "Alpaca": 100, "HumanEval": 100, "MT-bench": 80}


def main():
    result = {}
    for label, path in FILES.items():
        raw = path.read_bytes()
        lines = [line for line in raw.splitlines() if line.strip()]
        need = MINIMUM[label]
        if label == "MT-bench":
            if len(lines) != need:
                raise SystemExit(f"{label} has {len(lines)} rows, expected {need}")
        elif len(lines) < need:
            raise SystemExit(f"{label} has {len(lines)} rows, need at least {need}")
        result[label] = {
            "path": str(path),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "lines": len(lines),
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
