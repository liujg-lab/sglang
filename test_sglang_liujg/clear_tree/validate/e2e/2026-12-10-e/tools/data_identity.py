#!/usr/bin/env python3
"""Hash the NPU RSTeller files this run reads. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

IMG = Path("/mnt/user/liujg/Downloads/test_RSTeller")
FILES = {
    "RSTeller-official": Path("/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"),
    "RSTeller-tune": Path("/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_tune_101_150.json"),
}
EXPECTED = {"RSTeller-official": 100, "RSTeller-tune": 50}


def main():
    result = {}
    for label, path in FILES.items():
        raw = path.read_bytes()
        rows = json.loads(raw)
        need = EXPECTED[label]
        if not isinstance(rows, list) or len(rows) != need:
            raise SystemExit(f"{label} has {len(rows) if isinstance(rows, list) else 'non-list'} rows, expected {need}")
        missing = [row.get("image") for row in rows if not (IMG / str(row.get("image") or "")).is_file()]
        if missing:
            raise SystemExit(f"{label} missing {len(missing)} images, first {missing[0]}")
        images = {row["image"] for row in rows}
        result[label] = {
            "path": str(path),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "rows": len(rows),
            "images": len(images),
        }
    official = json.loads(FILES["RSTeller-official"].read_bytes())
    tune = json.loads(FILES["RSTeller-tune"].read_bytes())
    overlap = {row["image"] for row in official} & {row["image"] for row in tune}
    if overlap:
        raise SystemExit(f"tune overlaps official images: {len(overlap)}")
    result["overlap"] = 0
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
