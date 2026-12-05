#!/usr/bin/env python3
"""Run accept_logs.py once per model block. Invoke with python3 -B."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from supervisor_base import RAW, RUN, TOOLS, guard_output

ACCEPT_LOGS = TOOLS / "accept_logs.py"
META = json.loads((RUN / "meta.json").read_text())


def review_error():
    try:
        report = json.loads((RUN / "checks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"review did not produce usable checks.json: {exc}"
    if not isinstance(report, dict) or report.get("run_id") != RUN.name or report.get("passed") is not True:
        return "offline experiment review did not pass; see checks.json"
    return None


def accept_model(model_id, trials, blocked):
    root = RAW / model_id
    if root.is_symlink():
        raise OSError(f"refusing to write into linked {model_id} directory")
    root.mkdir(exist_ok=True)
    path = root / "accept-logs.txt"
    expected = {row["trial"]: int(row["items"]) for row in trials}
    with path.open("x", encoding="utf-8") as output:
        try:
            with tempfile.TemporaryDirectory(prefix=f"ct-accept-{model_id}-") as temp:
                view = Path(temp)
                missing = []
                for role in ("draft", "target"):
                    name = f"{role}.log"
                    source = root / name
                    if not source.is_file() or not source.stat().st_size:
                        missing.append(f"{model_id}/{name}")
                    (view / name).symlink_to(source)
                for trial in trials:
                    source = RAW / trial["trial"]
                    if len(list(source.glob("client.*.jsonl"))) != 1:
                        missing.append(f"{trial['trial']}/client.*.jsonl")
                    (view / trial["trial"]).symlink_to(source, target_is_directory=True)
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
                got = found.get(trial)
                if got != (items, items, 0):
                    problems.append(f"{trial} expected {items}/{items} with no fallback, got {got}")
            if re.findall(r"^(?:target|draft)_log .* parse_errors=(\d+)$", result.stdout, re.M) != ["0", "0"]:
                problems.append("missing log summary or shared log parse errors")
            if "\nprefit_status scanned_ready " not in result.stdout:
                problems.append("fresh prefit was not observed by the shared utility")
            if "opt_bonus_forwards" not in result.stdout and "forwards=" not in result.stdout:
                problems.append("bonus counters were not printed")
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
    for model in META["models"]:
        trials = [row for row in META["trials"] if row["model"] == model["id"]]
        try:
            passed = accept_model(model["id"], trials, blocked)
        except OSError as exc:
            print(f"accept {model['id']}: {exc}", file=sys.stderr)
            results.append(2)
        else:
            print(f"accept {model['id']}: {'passed' if passed else 'incomplete_or_unverified'}")
            results.append(0 if passed else 1)
    return max(results)


if __name__ == "__main__":
    sys.exit(main())
