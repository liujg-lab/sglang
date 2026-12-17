#!/usr/bin/env python3
"""Hash the NPU dataset files this run will read. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

FILES = {
    "GSM8K-test": Path("/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl"),
    "GSM8K-train": Path("/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl"),
    "Alpaca": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl"),
    "HumanEval": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/HumanEval.jsonl"),
    "MT-bench": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl"),
    "RSTeller": Path("/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"),
    "WaterCaption": Path("/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json"),
    "mix": Path("/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/sr_tune_mix10.jsonl"),
}
EXACT = {"MT-bench": 80, "mix": 40}
SHA = {
    "mix": "fd9c43ae32e759a0d0e2bb296865b35da2ac2b807bc46863ac90ea81ce324db2",
    "RSTeller": "f9a74112455c63c67e566e68d7b7c520769c67bcb27a7f960054ca6e1beabbbc",
}
MINIMUM = {
    "GSM8K-test": 100,
    "GSM8K-train": 4,
    "Alpaca": 100,
    "HumanEval": 100,
    "RSTeller": 100,
    "WaterCaption": 100,
}
IMAGES = {
    "RSTeller": Path("/mnt/user/liujg/Downloads/test_RSTeller"),
    "WaterCaption": Path("/mnt/user/liujg/Downloads/test_WaterCaption"),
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
        digest = hashlib.sha256(raw).hexdigest()
        expect = SHA.get(label)
        if expect is not None and digest != expect:
            raise SystemExit(f"{label} sha256 is {digest}")
        entry = {
            "path": str(path),
            "file_sha256": digest,
            "lines": len(lines),
            "items": items,
        }
        root = IMAGES.get(label)
        if root is not None:
            sample = rows[:100]
            missing = [
                row.get("image")
                for row in sample
                if not isinstance(row, dict) or not (root / str(row.get("image") or "")).is_file()
            ]
            if missing:
                raise SystemExit(f"{label} missing {len(missing)} images, first {missing[0]}")
            entry["images_checked"] = len(sample)
        result[label] = entry
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
