#!/usr/bin/env python3
"""Seal the regular raw artifacts for this run only. Invoke with python3 -B."""
import hashlib
import stat
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "raw"
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-11-a")


def main():
    manifest = RAW / "SHA256SUMS"
    entries = []
    try:
        if RAW.is_symlink() or not RAW.is_dir():
            raise OSError("raw/ must be a real directory")
        if manifest.exists() or manifest.is_symlink():
            raise FileExistsError(f"refusing to overwrite {manifest}")
        for path in sorted(RAW.rglob("*")):
            name_path = path
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                resolved = path.resolve(strict=True)
                try:
                    resolved.relative_to(SPILL)
                except ValueError:
                    # A link that stays inside raw/ is not a spilled artifact.
                    resolved.relative_to(RAW)
                    continue
                path = resolved
                mode = path.stat().st_mode
            if not stat.S_ISREG(mode):
                continue
            name = name_path.relative_to(RAW).as_posix()
            if any(c in name for c in "\r\n\\"):
                raise ValueError(f"path cannot be represented in SHA256SUMS: {name!r}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            entries.append(f"{digest.hexdigest()}  {name}\n")
        if not entries:
            raise ValueError("no regular raw artifacts to seal")
        with manifest.open("x", encoding="utf-8") as stream:
            stream.writelines(entries)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"seal: {exc}", file=sys.stderr)
        return 1
    print(f"Sealed {len(entries)} raw artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
