#!/usr/bin/env python3
"""Hash the NPU dataset files this run will read. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

FILES = {
    "RSTeller": Path("/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"),
}
EXACT = {}
MINIMUM = {"RSTeller": 100}
IMAGES = {"RSTeller": Path("/mnt/user/liujg/Downloads/test_RSTeller")}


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
        entry = {
            "path": str(path),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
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
