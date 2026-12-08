#!/usr/bin/env python3
"""Hash the NPU datasets this run reads. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

FILES = {
    "mtbench": Path(
        "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl"
    ),
    "RSTeller-official": Path(
        "/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"
    ),
}


def main():
    mt_raw = FILES["mtbench"].read_bytes()
    mt_lines = [line for line in mt_raw.splitlines() if line.strip()]
    if len(mt_lines) != 80:
        raise SystemExit(f"mtbench has {len(mt_lines)} rows, expected 80")
    for line in mt_lines:
        json.loads(line)
    rs_raw = FILES["RSTeller-official"].read_bytes()
    rs_rows = json.loads(rs_raw)
    if not isinstance(rs_rows, list) or len(rs_rows) != 100:
        raise SystemExit("official RSTeller is not 100 rows")
    result = {
        "mtbench": {
            "path": str(FILES["mtbench"]),
            "file_sha256": hashlib.sha256(mt_raw).hexdigest(),
            "rows": 80,
        },
        "RSTeller-official": {
            "path": str(FILES["RSTeller-official"]),
            "file_sha256": hashlib.sha256(rs_raw).hexdigest(),
            "rows": 100,
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
