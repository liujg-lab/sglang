#!/usr/bin/env python3
"""Run accept_logs.py on this session. A fresh prefit is not required."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from supervisor_base import RAW, RUN, TOOLS, guard_output

ACCEPT_LOGS = TOOLS / "accept_logs.py"
META = json.loads((RUN / "meta.json").read_text())


def main():
    try:
        guard_output()
        checks = json.loads((RUN / "checks.json").read_text())
        if checks.get("run_id") != RUN.name or checks.get("passed") is not True:
            raise RuntimeError("offline review did not pass")
        RAW.mkdir(exist_ok=True)
        path = RAW / "accept-logs.txt"
        expected = {row["trial"]: int(row["items"]) for row in META["trials"]}
        with path.open("x", encoding="utf-8") as output, tempfile.TemporaryDirectory(prefix="ct-accept-") as temp:
            view = Path(temp)
            missing = []
            for role in ("draft", "target"):
                source = RAW / f"{role}.log"
                if not source.is_file() or not source.stat().st_size:
                    missing.append(f"{role}.log")
                else:
                    (view / f"{role}.log").symlink_to(source)
            for trial in expected:
                source = RAW / trial
                if len(list(source.glob("client.*.jsonl"))) != 1:
                    missing.append(f"{trial}/client.*.jsonl")
                else:
                    (view / trial).symlink_to(source, target_is_directory=True)
            result = subprocess.run([sys.executable, "-B", str(ACCEPT_LOGS), "--raw", temp],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", check=False)
            output.write(result.stdout)
            if result.stdout and not result.stdout.endswith("\n"):
                output.write("\n")
            problems = [f"missing or ambiguous {name}" for name in missing]
            if result.returncode:
                problems.append(f"shared log utility exited {result.returncode}")
            found = {}
            for match in re.finditer(
                    r"^client (\d+) .* rows=(\d+) ok=(\d+) .* fallback=(\d+) ", result.stdout, re.M):
                found[match.group(1)] = (int(match.group(2)), int(match.group(3)), int(match.group(4)))
            for trial, items in expected.items():
                if found.get(trial) != (items, items, 0):
                    problems.append(f"{trial} expected {items}/{items} with no fallback, got {found.get(trial)}")
            if re.findall(r"^(?:target|draft)_log .* parse_errors=(\d+)$", result.stdout, re.M) != ["0", "0"]:
                problems.append("missing log summary or shared log parse errors")
            if "prefit_status reused " not in result.stdout:
                problems.append("reused fit state was not observed")
            if "prefit started" in result.stdout or "wrote fit file" in result.stdout:
                problems.append("ablation logs contain a prefit or a fit write")
            if "forwards=" not in result.stdout:
                problems.append("bonus counters were not printed")
            for issue in problems:
                output.write(f"accept_error: {issue}\n")
            output.write(f"accept_status: {'incomplete_or_unverified' if problems else 'passed'}\n")
        print(f"accept: {'passed' if not problems else 'incomplete_or_unverified'}")
        return 0 if not problems else 1
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"accept: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
