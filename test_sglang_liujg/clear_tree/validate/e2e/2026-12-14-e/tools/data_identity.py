#!/usr/bin/env python3
"""Hash the NPU files this run reads. No network and no metric packages."""
import hashlib
import json
from pathlib import Path

IMG = Path("/mnt/user/liujg/Downloads/test_RSTeller")
FILES = {
    "RSTeller-official": Path("/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json"),
}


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
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
