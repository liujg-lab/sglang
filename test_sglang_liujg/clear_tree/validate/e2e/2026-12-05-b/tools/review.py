#!/usr/bin/env python3
"""Offline checks for the three Greedy text blocks. Invoke with python3 -B."""
import json
import math
import re
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
LEDGER = re.compile(r"\[CLEAR ledger d_round\]\s*(\{.*\})\s*$")
WROTE = "wrote fit file"
BIN = "[CLEAR] accept ratio binned by tree mass, width 1.5"
ABLATION = ("[CLEAR] ablation switches frozen=False init=flat stop=joint "
            "group=whole_batch rho=1.0 depth=online")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def review_trial(row):
    directory = RAW / row["trial"]
    expected = int(row["items"])
    paths = list(directory.glob("client.*.jsonl"))
    manifest = list(directory.glob("client.*.run.json"))
    errors = []
    if len(paths) != 1 or len(manifest) != 1:
        return {"status": "missing", "id": row["trial"]}, ["missing client artifacts"]
    rows = load_jsonl(paths[0])
    summary = json.loads(manifest[0].read_text())["summary"]
    tokens = int(summary["total_tokens"])
    rate = float(summary["output_tok_s"])
    accepted = sum(int(item.get("spec_accept_token_num") or 0) for item in rows)
    drafted = sum(int(item.get("spec_draft_token_num") or 0) for item in rows)
    ids = [item.get("response_meta_info", {}).get("id") for item in rows]
    ok = sum(not item.get("error") for item in rows)
    if len(rows) != expected or ok != expected:
        errors.append(f"not {expected}/{expected}")
    if any(item.get("spec_fallback_ct") != 0 for item in rows):
        errors.append("fallback")
    if len(set(ids)) != expected:
        errors.append("response ids are not unique inside the trial")
    if not drafted:
        errors.append("draft token count is zero")
    return dict(
        id=row["trial"], model=row["model"], dataset=row["dataset"], concurrency=row["concurrency"],
        status="verified" if not errors else "failed", success=f"{ok}/{expected}",
        output_tokens=tokens, wall_s=tokens / rate, tok_s=rate,
        accept_tokens=accepted, draft_tokens=drafted, response_ids=ids,
    ), errors


def review_model(model_id):
    root = RAW / model_id
    errors = []
    draft = (root / "draft.log").read_text(errors="replace")
    target = (root / "target.log").read_text(errors="replace")
    rounds, wrote_at = formal_rounds(draft)
    keys = []
    checked = 0
    bad = 0
    for record in rounds:
        rows = record.get("e_rid")
        if not rows:
            continue
        if not isinstance(rows, dict):
            bad += 1
            continue
        for item in rows.values():
            checked += 1
            if not isinstance(item, dict) or not finite_number(item.get("c")) or item.get("c") <= 0 or not finite_number(item.get("c_key")):
                bad += 1
                continue
            keys.append(float(item["c_key"]))
    bins = sorted({math.floor(key / META["accept_bin_width"]) for key in keys})
    if draft.count(WROTE) != 1 or wrote_at < 0:
        errors.append("fit file was not written exactly once")
    if draft.count(BIN) != 1:
        errors.append("accept-bin log was not emitted once")
    if draft.count(ABLATION) != 1 or "group=select" in draft or "GROW_WHOLE_BATCH was removed" in draft:
        errors.append("whole-batch switch line missing, repeated, or group select is present")
    if target.count("[CLEAR] prefit started") != 1 or "prefit driver finished state=ready" not in target:
        errors.append("prefit did not finish ready")
    if checked == 0 or bad:
        errors.append(f"formal e_rid rows missing finite positive c or finite c_key ({checked} checked, {bad} bad)")
    warmup = json.loads((root / "target-warmup.json").read_text())
    if warmup.get("baked") != 0 or warmup.get("tree") != warmup.get("expected_tree"):
        errors.append("warmup gate receipt does not match its own expected tree count")
    return dict(
        formal_rounds=len(rounds), e_rid_rows=checked, accept_bins=bins,
        c_key_min=min(keys) if keys else None, c_key_max=max(keys) if keys else None, warmup=warmup,
    ), errors


def main():
    errors = []
    trials = []
    models = {}
    ids = []
    for row in META["trials"]:
        trial, trial_errors = review_trial(row)
        trials.append({key: value for key, value in trial.items() if key != "response_ids"})
        ids.extend(trial.get("response_ids") or [])
        errors.extend(f"{row['trial']}: {item}" for item in trial_errors)
    if len(ids) != len(set(ids)):
        errors.append("response ids repeat across trials")
    for model in META["models"]:
        try:
            summary, model_errors = review_model(model["id"])
        except (OSError, ValueError, KeyError) as exc:
            summary, model_errors = {}, [str(exc)]
        models[model["id"]] = summary
        errors.extend(f"{model['id']}: {item}" for item in model_errors)
    passed = not errors
    checks = dict(run_id=META["run_id"], commit=META["commit"], passed=passed, models=models,
                  trials={row["id"]: row["status"] for row in trials}, errors=errors)
    summary = dict(run_id=META["run_id"], commit=META["commit"],
                   status="verified" if passed else "incomplete_or_unverified",
                   trials=trials, models=models, errors=errors)
    for name, payload in (("checks.json", checks), ("summary.json", summary)):
        path = RUN / name
        path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"passed": passed, "errors": errors}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
