#!/usr/bin/env python3
"""Run the local log diagnostic per 29-a mode. Invoke with python3 -B.

Run after review.py. Only accept-logs.txt is written in each current mode.
A blocked or failed review or log diagnostic produces a failure receipt and
still attempts the other mode. The full verdict remains in checks.json.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from supervisor_base import RAW, RUN, TOOLS, guard_output

ACCEPT_LOGS = TOOLS / "accept_logs.py"


def review_error():
    try:
        report = json.loads((RUN / "checks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"review did not produce usable checks.json: {exc}"
    if not isinstance(report, dict) or report.get("run_id") != RUN.name or report.get("passed") is not True:
        return "offline experiment review did not pass; see checks.json"
    return None


def accept_mode(mode, trials, blocked):
    root = RAW / mode
    if root.is_symlink():
        raise OSError(f"refusing to write into linked {mode} directory")
    root.mkdir(exist_ok=True)
    path = root / "accept-logs.txt"
    with path.open("x", encoding="utf-8") as output:
        try:
            with tempfile.TemporaryDirectory(prefix=f"ct-accept-{mode}-") as temp:
                view = Path(temp)
                missing = []
                for role in ("draft", "target"):
                    name = f"{role}.log"
                    source = root / name
                    if not source.is_file() or not source.stat().st_size:
                        missing.append(f"{mode}/{name}")
                    (view / name).symlink_to(source)
                for trial in trials:
                    source = RAW / trial
                    if len(list(source.glob("client.*.jsonl"))) != 1:
                        missing.append(f"{trial}/client.*.jsonl")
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
            client_rows = re.findall(r"^client (\d+) .* rows=100 ok=100 .* fallback=0 ", result.stdout, re.M)
            if client_rows != list(trials):
                problems.append("expected four client summaries with 100/100 requests and no fallback")
            if re.findall(r"^(?:target|draft)_log .* parse_errors=(\d+)$", result.stdout, re.M) != ["0", "0"]:
                problems.append("missing log summary or shared log parse errors")
            if "\nprefit_status scanned_ready " not in result.stdout:
                problems.append("fresh prefit was not observed by the shared utility")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            problems = [f"could not run shared log utility: {exc}"]
        if blocked:
            problems.insert(0, blocked)
        for issue in problems:
            output.write(f"accept_error: {issue}\n")
        output.write(f"accept_status: {'incomplete_or_unverified' if problems else 'passed'}\n")
    return not problems


def main():
    try:
        guard_output()
        if ACCEPT_LOGS.resolve(strict=True) != ACCEPT_LOGS or not ACCEPT_LOGS.is_file():
            raise OSError("accept_logs.py must be a regular file in this run's tools/")
        RAW.mkdir(exist_ok=True)
    except (OSError, RuntimeError) as exc:
        print(f"accept: {exc}", file=sys.stderr)
        return 2
    blocked = review_error()
    results = []
    for mode, trials in (("greedy", ("01", "02", "03", "04")), ("rpd", ("05", "06", "07", "08"))):
        try:
            passed = accept_mode(mode, trials, blocked)
        except OSError as exc:
            print(f"accept {mode}: {exc}", file=sys.stderr)
            results.append(2)
        else:
            print(f"accept {mode}: {'passed' if passed else 'incomplete_or_unverified'} ({mode}/accept-logs.txt)")
            results.append(0 if passed else 1)
    return max(results)


if __name__ == "__main__":
    sys.exit(main())
