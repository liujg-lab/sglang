#!/usr/bin/env python3
"""Hash the NPU files this run reads. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

IMG = Path("/mnt/user/liujg/Downloads/test_RSTeller")
FILES = {
    "RSTeller-official": Path("/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"),
    "Alpaca": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl"),
}


def alpaca_rows(raw):
    return [line for line in raw.splitlines() if line.strip()]


def main():
    result = {}
    official_raw = FILES["RSTeller-official"].read_bytes()
    official = json.loads(official_raw)
    if not isinstance(official, list) or len(official) != 100:
        raise SystemExit(f"RSTeller-official has {len(official) if isinstance(official, list) else 'non-list'} rows, expected 100")
    missing = [row.get("image") for row in official if not (IMG / str(row.get("image") or "")).is_file()]
    if missing:
        raise SystemExit(f"RSTeller-official missing {len(missing)} images, first {missing[0]}")
    result["RSTeller-official"] = {
        "path": str(FILES["RSTeller-official"]),
        "file_sha256": hashlib.sha256(official_raw).hexdigest(),
        "rows": len(official),
        "images": len({row["image"] for row in official}),
    }
    alpaca_raw = FILES["Alpaca"].read_bytes()
    rows = alpaca_rows(alpaca_raw)
    if len(rows) < 100:
        raise SystemExit(f"Alpaca has {len(rows)} rows, expected at least 100")
    result["Alpaca"] = {
        "path": str(FILES["Alpaca"]),
        "file_sha256": hashlib.sha256(alpaca_raw).hexdigest(),
        "rows": len(rows),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
