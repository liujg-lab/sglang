#!/usr/bin/env python3
"""SHA-256 and row counts of the NPU copies used by this session."""
import hashlib
import json
from pathlib import Path

FILES = {
    "gsm8k_test": Path("/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl"),
    "gsm8k_train": Path("/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl"),
    "math500_test": Path("/mnt/user/liujg/Downloads/MATH-500/test.jsonl"),
}


def identity(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise SystemExit(f"missing regular file: {path}")
    data = path.read_bytes()
    rows = sum(1 for line in data.splitlines() if line.strip())
    return {"sha256": hashlib.sha256(data).hexdigest(), "rows": rows, "bytes": len(data)}


def main() -> None:
    print(json.dumps({name: identity(path) for name, path in FILES.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
