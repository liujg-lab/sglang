#!/usr/bin/env python3
"""Offline checks for the two fresh-prefit continuation-ratio blocks."""
import json
import re
from collections import Counter
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
LEDGER = re.compile(r"\[CLEAR ledger d_round\]\s*(\{.*\})\s*$")
WROTE = "wrote fit file"
PIN = "[CLEAR] continuation gain ratio pinned at 1.0"


def load_jsonl(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def formal_rounds(log_text):
    last = -1
    lines = log_text.splitlines()
    for index, line in enumerate(lines):
        if WROTE in line:
            last = index
    rounds = []
    for line in lines[last + 1:]:
        match = LEDGER.search(line)
        if not match:
            continue
        record = json.loads(match.group(1))
        if record.get("prefit") is True:
            continue
        rounds.append(record)
    return rounds, last


def trial_numbers(mode):
    return [row["trial"] for row in META["trials"] if row["mode"] == mode]


def review_trial(row):
    directory = RAW / row["trial"]
    paths = list(directory.glob("client.*.jsonl"))
    manifest = list(directory.glob("client.*.run.json"))
    errors = []
    if len(paths) != 1 or len(manifest) != 1:
        return {"status": "missing"}, ["missing client artifacts"]
    rows = load_jsonl(paths[0])
    summary = json.loads(manifest[0].read_text())["summary"]
    tokens = int(summary["total_tokens"])
    rate = float(summary["output_tok_s"])
    accepted = sum(int(item.get("spec_accept_token_num") or 0) for item in rows)
    drafted = sum(int(item.get("spec_draft_token_num") or 0) for item in rows)
    ids = [item.get("response_meta_info", {}).get("id") for item in rows]
    if len(rows) != 100 or any(item.get("error") for item in rows):
        errors.append("not 100/100")
    if any(item.get("spec_fallback_ct") != 0 for item in rows):
        errors.append("fallback")
    if len(set(ids)) != 100:
        errors.append("response ids are not unique inside the trial")
    return dict(
        id=row["trial"], mode=row["mode"], dataset="RSTeller", concurrency=row["concurrency"],
        status="verified" if not errors else "failed", success=f"{sum(not item.get('error') for item in rows)}/100",
        output_tokens=tokens, wall_s=tokens / rate, tok_s=rate, accept_tokens=accepted, draft_tokens=drafted,
        response_ids=ids,
    ), errors


def review_mode(mode):
    root = RAW / mode
    errors = []
    draft = (root / "draft.log").read_text(errors="replace")
    target = (root / "target.log").read_text(errors="replace")
    rounds, wrote_at = formal_rounds(draft)
    ratios = [float(item["gain_ratio"]) for item in rounds if "gain_ratio" in item]
    depths = Counter(int(item.get("tree_depth") or 0) for item in rounds)
    pins = draft.count(PIN)
    if draft.count(WROTE) != 1 or wrote_at < 0:
        errors.append("fit file was not written exactly once")
    if target.count("[CLEAR] prefit started") != 1 or "prefit driver finished state=ready" not in target:
        errors.append("prefit did not finish ready")
    if mode == "fixed" and pins != 1:
        errors.append("fixed block did not log the pin once")
    if mode == "formula" and pins != 0:
        errors.append("formula block logged a pinned ratio")
    if not ratios:
        errors.append("no formal gain_ratio values")
    elif mode == "fixed" and any(value != 1.0 for value in ratios):
        errors.append("fixed formal gain_ratio left 1.0")
    elif mode == "formula" and not any(value < 1.0 for value in ratios):
        errors.append("formula formal gain_ratio never fell below 1")
    if any(value > 1.0 for value in ratios):
        errors.append("gain_ratio exceeded 1")
    warmup = json.loads((root / "target-warmup.json").read_text())
    if warmup.get("baked") != 0 or warmup.get("tree") != 90:
        errors.append("warmup gate receipt is not baked=0 tree=90")
    return dict(
        gain_ratio_min=min(ratios) if ratios else None,
        gain_ratio_max=max(ratios) if ratios else None,
        formal_rounds=len(rounds),
        tree_depth=dict(sorted(depths.items())),
        pin_lines=pins,
        warmup=warmup,
    ), errors


def main():
    errors = []
    trials = []
    modes = {}
    ids = []
    for row in META["trials"]:
        trial, trial_errors = review_trial(row)
        trials.append({key: value for key, value in trial.items() if key != "response_ids"})
        ids.extend(trial.get("response_ids") or [])
        errors.extend(f"{row['trial']}: {item}" for item in trial_errors)
    if len(ids) != len(set(ids)):
        errors.append("response ids repeat across trials")
    for mode in ("formula", "fixed"):
        try:
            summary, mode_errors = review_mode(mode)
        except (OSError, ValueError, KeyError) as exc:
            summary, mode_errors = {}, [str(exc)]
        modes[mode] = summary
        errors.extend(f"{mode}: {item}" for item in mode_errors)
    passed = not errors
    checks = dict(run_id=META["run_id"], commit=META["commit"], passed=passed, modes=modes,
                  trials={row["id"]: row["status"] for row in trials}, errors=errors)
    summary = dict(run_id=META["run_id"], commit=META["commit"], status="verified" if passed else "incomplete_or_unverified",
                   trials=trials, modes=modes, errors=errors)
    for name, payload in (("checks.json", checks), ("summary.json", summary)):
        path = RUN / name
        with path.open("x") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
    print(f"review: {summary['status']} ({sum(row['status'] == 'verified' for row in trials)}/4 trials)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
