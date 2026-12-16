#!/usr/bin/env python3
"""Rescore this run on the local container. Reads 2026-12-06-e, never writes there."""
import csv
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
TOOLS = RUN / "tools"
PRIOR = RUN.parent / "2026-12-06-e"
MARKER = "[CLEAR ledger d_round] "
DROP = {"prefill", "finish", "new_rid", "warmup"}
SCRIPTS = {
    "gsm8k": TOOLS / "eval_spectre_gsm8k_serving.py",
    "math500": TOOLS / "eval_spectre_math500_serving.py",
}
CELLS = [
    {"trial": "01", "mode": "greedy", "dataset": "gsm8k"},
    {"trial": "02", "mode": "greedy", "dataset": "math500"},
    {"trial": "03", "mode": "rpd02", "dataset": "gsm8k"},
    {"trial": "04", "mode": "rpd02", "dataset": "math500"},
    {"trial": "05", "mode": "rpd04", "dataset": "gsm8k"},
    {"trial": "06", "mode": "rpd04", "dataset": "math500"},
]
AR = {
    "gsm8k": PRIOR / "raw" / "01",
    "math500": PRIOR / "raw" / "02",
}
AR_SPEED = {"gsm8k": 30.650, "math500": 30.560}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def client_jsonl(directory, rescored=False):
    paths = sorted(directory.glob("client.*.jsonl"))
    if rescored:
        found = [path for path in paths if ".rescored." in path.name]
    else:
        found = [path for path in paths if ".rescored." not in path.name]
    if len(found) != 1:
        raise SystemExit(f"{directory} has {len(found)} {'rescored' if rescored else 'client'} jsonl files")
    return found[0]


def rescore(directory, dataset):
    source = client_jsonl(directory)
    dest = source.with_name(f"{source.stem}.rescored{source.suffix}")
    if dest.is_file():
        return load_jsonl(dest)
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS[dataset]), "--rescore-jsonl", str(source)],
        check=False, text=True, capture_output=True,
    )
    (directory / "rescore.txt").write_text(result.stdout + result.stderr)
    if result.returncode != 0 or not dest.is_file():
        raise SystemExit(f"{directory.name} rescore failed\n{result.stderr}")
    return load_jsonl(dest)


def csv_speed(directory):
    path = client_jsonl(directory).with_suffix(".csv")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise SystemExit(f"{directory.name} has no speed row")
    return float(rows[0]["Decode tok/s"])


def accuracy(rows):
    ok = [row for row in rows if not row.get("error")]
    correct = sum(1 for row in ok if row.get("answer_status") == "correct")
    return {
        "scored": len(ok),
        "correct": correct,
        "accuracy": (correct / len(ok)) if ok else None,
        "truncated": sum(1 for row in ok if length_stop(row)),
        "repeated": sum(1 for row in ok if row.get("stopped_repeat") is True),
    }


def length_stop(row):
    reason = row.get("finish_reason")
    return isinstance(reason, dict) and reason.get("type") == "length"


def repeated(row):
    return row.get("stopped_repeat") is True or length_stop(row)


def key_of(row, dataset):
    if dataset == "math500":
        return str(row.get("unique_id"))
    return str(row.get("question"))


def ids_of(rows):
    found = set()
    for row in rows:
        meta = row.get("response_meta_info")
        rid = meta.get("id") if isinstance(meta, dict) else None
        if isinstance(rid, str) and rid:
            found.add(rid)
    return found


def formal_rounds(text, rows):
    owned_ids = ids_of(rows)
    owned = []
    for line in text.splitlines():
        if MARKER not in line:
            continue
        record = json.loads(line.split(MARKER, 1)[1])
        rids = record.get("rids")
        if not isinstance(rids, list) or not rids or not all(isinstance(rid, str) and rid in owned_ids for rid in rids):
            continue
        if record.get("excluded") or record.get("prefit") is True:
            continue
        reasons = record.get("exclude_reason") or []
        if isinstance(reasons, list) and any(reason in DROP for reason in reasons):
            continue
        owned.append(record)
    return owned


def mean(values):
    return None if not values else sum(values) / len(values)


def continuation(records):
    by_request = defaultdict(list)
    for record in records:
        rids = record.get("rids") or []
        if len(rids) == 1 and isinstance(record.get("t_send"), (int, float)):
            by_request[rids[0]].append(record["t_send"])
    deltas = []
    for sends in by_request.values():
        ordered = sorted(sends)
        deltas.extend((right - left) * 1000 for left, right in zip(ordered, ordered[1:]))
    holds = [record["hold_ms"] for record in records if isinstance(record.get("hold_ms"), (int, float))]
    same = [record["hold_ms"] for record in records
            if record.get("k") == 32 and isinstance(record.get("hold_ms"), (int, float))]
    cycle = mean(deltas)
    return {
        "rounds": len(records),
        "cycle_ms": cycle,
        "rounds_per_s": None if not cycle else 1000 / cycle,
        "depth": mean([record.get("tree_depth") for record in records if isinstance(record.get("tree_depth"), int)]),
        "k": mean([record.get("k") for record in records if isinstance(record.get("k"), int)]),
        "w": mean([record.get("w") for record in records if isinstance(record.get("w"), int)]),
        "build_ms": mean([record.get("layer_wall_ms") for record in records
                          if isinstance(record.get("layer_wall_ms"), (int, float))]),
        "hold_ms": None if not holds else statistics.median(holds),
        "hold_k32_ms": None if not same else statistics.median(same),
        "accept": mean([record.get("accepted") for record in records if isinstance(record.get("accepted"), int)]),
    }


def pair(group, reference, dataset):
    by_key = {key_of(row, dataset): row for row in reference if not row.get("error")}
    both = wrong = right = same = 0
    for row in group:
        if row.get("error"):
            continue
        other = by_key.get(key_of(row, dataset))
        if other is None or other.get("error"):
            continue
        both += 1
        if other.get("answer_status") == "correct" and row.get("answer_status") != "correct":
            wrong += 1
        if other.get("answer_status") != "correct" and row.get("answer_status") == "correct":
            right += 1
        if row.get("output_ids") == other.get("output_ids") and isinstance(row.get("output_ids"), list):
            same += 1
    return {
        "paired": both,
        "ar_right_group_wrong": wrong,
        "ar_wrong_group_right": right,
        "token_match": (same / both) if both else None,
    }


def mcnemar(wrong, right):
    discordant = wrong + right
    if discordant == 0:
        return 1.0
    small = min(wrong, right)
    total = sum(math.comb(discordant, index) for index in range(small + 1))
    return min(1.0, 2 * total / (2 ** discordant))


def public_subset(groups, dataset):
    """Drop a question from every group when any group truncated or repeated."""
    flagged = set()
    keyed = []
    for rows in groups:
        table = {}
        for row in rows:
            if row.get("error"):
                continue
            key = key_of(row, dataset)
            table[key] = row
            if repeated(row):
                flagged.add(key)
        keyed.append(table)
    shared = set.intersection(*(set(table) for table in keyed)) - flagged
    return [{key: table[key] for key in shared} for table in keyed], len(shared)


def main():
    reference = {}
    for dataset, directory in AR.items():
        path = client_jsonl(directory, rescored=True)
        reference[dataset] = load_jsonl(path)
    summary = []
    by_dataset = defaultdict(dict)
    for cell in CELLS:
        directory = RAW / cell["trial"]
        if not directory.is_dir() or not any(directory.glob("client.*.jsonl")):
            summary.append({**cell, "missing": True})
            continue
        rows = rescore(directory, cell["dataset"])
        draft = directory / "draft.log"
        records = formal_rounds(draft.read_text(encoding="utf-8", errors="replace"), rows) if draft.is_file() else []
        speed = csv_speed(directory)
        scored = accuracy(rows)
        item = {
            **cell,
            "decode_tok_s": speed,
            "relative_to_ar": speed / AR_SPEED[cell["dataset"]],
            **scored,
            "pair": pair(rows, reference[cell["dataset"]], cell["dataset"]),
            "continuation": continuation(records),
        }
        summary.append(item)
        by_dataset[cell["dataset"]][cell["mode"]] = rows
    subset = {}
    for dataset, modes in by_dataset.items():
        needed = ("greedy", "rpd02", "rpd04")
        if any(mode not in modes for mode in needed):
            continue
        groups = [reference[dataset], *(modes[mode] for mode in needed)]
        kept, count = public_subset(groups, dataset)
        labels = ("ar", *needed)
        rows = []
        base = kept[0]
        for label, table in zip(labels, kept):
            correct = sum(1 for row in table.values() if row.get("answer_status") == "correct")
            entry = {
                "mode": label,
                "kept": count,
                "correct": correct,
                "accuracy": correct / count if count else None,
            }
            if label == "ar":
                entry["ar_right_group_wrong"] = None
                entry["ar_wrong_group_right"] = None
                entry["p"] = None
            else:
                wrong = right = 0
                for key, row in table.items():
                    other = base[key]
                    if other.get("answer_status") == "correct" and row.get("answer_status") != "correct":
                        wrong += 1
                    if other.get("answer_status") != "correct" and row.get("answer_status") == "correct":
                        right += 1
                entry["ar_right_group_wrong"] = wrong
                entry["ar_wrong_group_right"] = right
                entry["p"] = mcnemar(wrong, right)
            rows.append(entry)
        subset[dataset] = {"kept": count, "rows": rows}
    payload = {"cells": summary, "subset": subset}
    (RUN / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
