#!/usr/bin/env python3
"""Extra width statistics for tables 9 and 11, read from a run's raw logs.

    python3 -I -B width_followup.py RUN_DIR --timing 05 03 09 16 13 21 \
        --online 25 26 31 32 --extra 06 07 17 18 > width_followup.json

--timing   table 11 columns. The post-window column is close_ms + post_ms, as in
           the paper; concurrency 4 trials keep only rounds with batch size >= 2.
--pool     NAME=T1,T2,...: the same table 11 columns over the rounds of repeated
           trials taken together, for the rows reported as one configuration.
--online   online trials that start from a wrong width (meta.json init_w). Their
           share of rounds served before the first switch is also pooled.
--extra    more online trials: same per-cell report, not pooled.

Reads RUN_DIR/meta.json and RUN_DIR/raw/NN/{draft.log,client.*.jsonl} line by
line. Writes only to stdout.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROUNDS = "[CLEAR ledger d_round] "
PAIRS = "[CLEAR ledger d_wpair] "
KV_BUCKETS = (256, 512, 1024, 2048, 4096)
PARTS = ("policy_recv_ms", "policy_plan_ms", "policy_grow_ms", "policy_final_k_ms")
KEEP = PARTS + ("policy_ms", "close_ms", "post_ms", "price_ms", "price_tokens",
                "b", "max_ell", "w", "w_kind", "rpc_seq", "draft_floor")


def formal_ids(directory):
    paths = [path for path in directory.glob("client.*.jsonl") if ".rescored." not in path.name]
    if len(paths) != 1:
        raise RuntimeError(f"{directory}: expected one client file, found {len(paths)}")
    ids = set()
    with paths[0].open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                meta = json.loads(line).get("response_meta_info") or {}
                if meta.get("id"):
                    ids.add(meta["id"])
    return ids


def load(directory):
    """Formal rounds (trimmed to the fields used here) and width decisions."""
    ids = formal_ids(directory)
    rounds, pairs = [], []
    with (directory / "draft.log").open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if ROUNDS in line:
                record = json.loads(line.split(ROUNDS, 1)[1])
                rids = record.get("rids")
                if not rids or not all(rid in ids for rid in rids):
                    continue
                if record.get("excluded") or record.get("prefit") is not None:
                    continue
                rounds.append({name: record.get(name) for name in KEEP})
            elif PAIRS in line:
                pairs.append(json.loads(line.split(PAIRS, 1)[1]))
    return rounds, pairs


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def batch_bucket(batch):
    return 1 if batch <= 1 else 2 if batch <= 4 else 5


def cell(record):
    need = int(record["max_ell"]) + 1
    return batch_bucket(record["b"]), next((item for item in KV_BUCKETS if item >= need), -1)


def timing(rounds, concurrency):
    if concurrency > 1:
        rounds = [record for record in rounds if record["b"] >= 2]
    column = {name: [r[name] for r in rounds if number(r[name])] for name in PARTS + ("close_ms", "post_ms")}
    price = mean([r["price_ms"] for r in rounds if number(r["price_ms"]) and r["price_ms"] > 0])
    decision = [r["policy_ms"] for r in rounds if number(r["policy_ms"])]
    closing = [r["close_ms"] + r["post_ms"] for r in rounds if number(r["close_ms"]) and number(r["post_ms"])]
    return {
        "rounds": len(rounds),
        **{name: mean(values) for name, values in column.items()},
        "decision_mean_ms": mean(decision),
        "decision_p99_ms": percentile(decision, 0.99),
        "share": mean(decision) / price if decision and price else None,
        "close_plus_post_ms": mean(closing),
        "draft_not_ready": mean([1.0 if r["draft_floor"] is True else 0.0 for r in rounds]),
    }


def rate(rounds):
    priced = [r for r in rounds if number(r["price_tokens"]) and number(r["price_ms"]) and r["price_ms"] > 0]
    millis = sum(r["price_ms"] for r in priced)
    return sum(r["price_tokens"] for r in priced) * 1000.0 / millis if millis else None


def width_report(rounds, pairs, start):
    """Per cell: ordinary rounds and rates by width, and every width decision."""
    grouped = {}
    for record in rounds:
        grouped.setdefault(cell(record), []).append(record)
    before = 0
    cells = []
    for key in sorted(grouped):
        rows = sorted(grouped[key], key=lambda r: r["rpc_seq"])
        left = None
        if start is not None:
            left = next((r["rpc_seq"] for r in rows
                         if r["w_kind"] == "ordinary" and r["w"] not in (None, start)), None)
            before += sum(1 for r in rows if r["w"] == start and (left is None or r["rpc_seq"] < left))
        ordinary = {}
        for record in rows:
            if record["w_kind"] == "ordinary" and record["w"] is not None:
                ordinary.setdefault(record["w"], []).append(record)
        decisions = [p for p in pairs if (p.get("bucket"), p.get("kv_bucket")) == key]
        targets = [p["target"] for p in decisions if p.get("target") is not None]
        cells.append({
            "batch_bucket": key[0],
            "kv_bucket": key[1],
            "rounds": len(rows),
            "left_start_at_rpc": left,
            "ordinary": {str(w): {"rounds": len(items), "tok_s": rate(items)}
                         for w, items in sorted(ordinary.items())},
            "last_target": targets[-1] if targets else None,
            "decisions": [{name: p.get(name) for name in (
                "w", "target", "decision", "capped", "rounds", "metric", "n_up", "n_down",
                "r_up", "rse_up", "r_dn", "rse_dn",
                "g_up", "se_up", "g_dn", "se_dn")} for p in decisions],
        })
    return {
        "rounds": len(rounds),
        "start_w": start,
        "served_before_switch_rounds": None if start is None else before,
        "served_before_switch": None if start is None or not rounds else before / len(rounds),
        "non_ordinary_rounds": sum(1 for r in rounds if r["w_kind"] != "ordinary"),
        "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--timing", nargs="*", default=[])
    parser.add_argument("--pool", nargs="*", default=[], metavar="NAME=T1,T2")
    parser.add_argument("--online", nargs="*", default=[])
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()
    trials = {row["trial"]: row for row in json.loads((args.run_dir / "meta.json").read_text())["trials"]}
    out = {"run": args.run_dir.resolve().name, "timing": {}, "width": {}}
    for item in args.pool:
        name, _, members = item.partition("=")
        members = members.split(",")
        levels = {int(trials[trial]["concurrency"]) for trial in members}
        if len(levels) != 1:
            raise RuntimeError(f"{name}: trials mix concurrency {sorted(levels)}")
        print(f"pooling {name}", file=sys.stderr)
        rounds = []
        for trial in members:
            rounds += load(args.run_dir / "raw" / trial)[0]
        if not rounds:
            raise RuntimeError(f"{name}: no formal rounds")
        out.setdefault("pooled_timing", {})[name] = {"trials": members, **timing(rounds, levels.pop())}
    before = other = total = 0
    for trial in dict.fromkeys(args.timing + args.online + args.extra):
        print(f"reading {trial}", file=sys.stderr)
        rounds, pairs = load(args.run_dir / "raw" / trial)
        if not rounds:
            raise RuntimeError(f"{trial}: no formal rounds")
        if trial in args.timing:
            out["timing"][trial] = {"init_w": trials[trial].get("init_w"), "group": trials[trial]["group"],
                                    **timing(rounds, int(trials[trial]["concurrency"]))}
        if trial in args.online or trial in args.extra:
            report = width_report(rounds, pairs, trials[trial].get("init_w"))
            out["width"][trial] = report
            if trial in args.online:
                before += report["served_before_switch_rounds"] or 0
                other += report["non_ordinary_rounds"]
                total += report["rounds"]
    if total:
        out["pooled_online"] = {"trials": args.online, "rounds": total,
                                "served_before_switch": before / total, "non_ordinary": other / total}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
