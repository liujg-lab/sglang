#!/usr/bin/env python3
"""Table 10 skip rate over rounds whose whole batch carried bonus guesses.

``table_metrics.py`` divides the batch-skip count by every formal round. A
request carries no guess in its first decoding round, because no earlier tree
exists, so the paper divides by the rounds in which every request of the batch
carried guesses instead. This script recomputes both rates for every trial
with prediction on, in 2026-12-10-d and 2026-12-10-e, using each run's own
``tools/table_metrics.py`` for round selection. It checks that the old rate
and the hit rate match the saved ``metrics.json`` and that every request round
without a guess is that request's first STEP.

Run from anywhere: ``python3 -I -B tools/skip_ready.py``.
"""
import importlib.util
import json
from pathlib import Path

E2E = Path(__file__).resolve().parents[2]
TRIALS = [
    ("2026-12-10-d", ["01", "04", "05", "08"]),
    ("2026-12-10-e", ["02", "04"]),
]


def load_module(run):
    path = E2E / run / "tools" / "table_metrics.py"
    spec = importlib.util.spec_from_file_location("table_metrics_" + run.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(tm, trial_dir):
    text = (trial_dir / "draft.log").read_text(encoding="utf-8", errors="replace")
    ids = tm.formal_ids(tm.load_jsonl(next(trial_dir.glob("client.*.jsonl"))))
    rounds = tm.load_rounds(text)
    first = tm._first_steps(rounds)
    owned = [
        record
        for record in rounds
        if tm.classify(record, ids) == "formal"
        and not record.get("excluded")
        and record.get("prefit") is None
    ]
    ready_requests = hit_requests = skipped = all_ready = 0
    width = 0
    for record in owned:
        ready = set(tm._ids_of(record, "bonus_ready_rids"))
        hits = set(tm._ids_of(record, "bonus_hit_rids"))
        rids = list(record.get("rids") or [])
        width = max(width, len(rids))
        ready_requests += len(ready)
        hit_requests += len(hits & ready)
        skipped += bool(tm._batch_skipped(rids, ready, hits))
        if rids and set(rids) <= ready:
            all_ready += 1
        for rid in rids:
            if rid not in ready:
                tm.require(
                    first.get(rid) == (record.get("session_id"), record.get("rpc_seq")),
                    f"round {record.get('rpc_seq')} rid {rid} has no guess after its first STEP",
                )
    saved = json.loads((trial_dir / "metrics.json").read_text())
    hit_rate = hit_requests / ready_requests
    old_rate = skipped / len(owned)
    tm.require(abs(hit_rate - saved["bonus_hit_rate"]) < 1e-12, "hit rate differs from metrics.json")
    tm.require(abs(old_rate - saved["ingest_skip_rate"]) < 1e-12, "skip rate differs from metrics.json")
    return {
        "concurrency": width,
        "rounds": len(owned),
        "ready_rounds": all_ready,
        "skipped_rounds": skipped,
        "hit_rate": hit_rate,
        "skip_rate_all_rounds": old_rate,
        "skip_rate_ready_rounds": skipped / all_ready,
    }


def main():
    cells = {}
    for run, trials in TRIALS:
        tm = load_module(run)
        for trial in trials:
            row = measure(tm, E2E / run / "raw" / trial)
            cells.setdefault(row["concurrency"], []).append(row)
            print(
                f"{run} {trial} c={row['concurrency']} rounds={row['rounds']} "
                f"ready={row['ready_rounds']} skipped={row['skipped_rounds']} "
                f"hit={row['hit_rate']:.4f} skip_all={row['skip_rate_all_rounds']:.4f} "
                f"skip_ready={row['skip_rate_ready_rounds']:.4f}"
            )
    for concurrency, rows in sorted(cells.items()):
        def mean(key):
            return sum(row[key] for row in rows) / len(rows)

        print(
            f"c={concurrency} mean of {len(rows)} trials: hit={mean('hit_rate'):.2%} "
            f"skip_all={mean('skip_rate_all_rounds'):.2%} skip_ready={mean('skip_rate_ready_rounds'):.2%}"
        )


if __name__ == "__main__":
    main()
