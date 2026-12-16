#!/usr/bin/env python3
"""Check the five text files used by 2026-12-07-a. Stdlib only."""
import hashlib
import sys
from pathlib import Path

FILES = (
    ("alpaca_data_transform.jsonl", "8a752e792250510d2271085ce06eaef584ce03ecd94e47947fbc1942f949fd4b"),
    ("HumanEval.jsonl", "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2"),
    ("mt_bench/question.jsonl", "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"),
    ("grade_school_math/data/test.jsonl", "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    ("grade_school_math/data/train.jsonl", "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"),
)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: data_identity.py <text-root> <gsm8k-root>")
    text_root, gsm_root = Path(sys.argv[1]), Path(sys.argv[2])
    failed = False
    for rel, expected in FILES:
        root = gsm_root if rel.startswith("grade_school_math/") else text_root
        path = root / rel
        if not path.is_file():
            print(f"MISSING {rel}")
            failed = True
            continue
        found = digest(path)
        state = "OK" if found == expected else "DIFF"
        if state != "OK":
            failed = True
        print(f"{state} {found}  {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
