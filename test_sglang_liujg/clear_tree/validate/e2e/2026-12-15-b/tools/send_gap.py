#!/usr/bin/env python3
"""Wait for verification versus Draft work after sending, for table 11.

The paper says the work the Draft does after sending a verification window,
including last-layer KV completion and extra-token precomputation, is far
shorter than the wait for the verification result. For the two ClearTree rows
of table 11 (trials 05 at concurrency 1 and 16 at concurrency 4), this script
reports:

- the wait, ``t_recv - t_send``: from sending the window to receiving the
  next STEP;
- the time to finish all post-send work, ``t_post - t_send``;
- the bookkeeping and replay part of that work, the mean of ``close_ms``
  plus the mean of ``post_ms``, as table 11 reports it.

Rounds are selected with this run's ``tools/table_metrics.py``, as in
``table11()``: owned formal rounds, and at concurrency 4 only rounds with
batch size at least 2.

Run from anywhere: ``python3 -I -B tools/send_gap.py``.
"""
import importlib.util
import statistics
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
TRIALS = {"05": 1, "16": 4}


def load_module():
    path = RUN / "tools" / "table_metrics.py"
    spec = importlib.util.spec_from_file_location("table_metrics_15b", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def percentile(values, p):
    ordered = sorted(values)
    return ordered[int(p * (len(ordered) - 1))]


def main():
    tm = load_module()
    rows = {row["trial"]: row for row in tm.all_trials()}
    for trial, concurrency in TRIALS.items():
        row = rows[trial]
        assert row["concurrency"] == concurrency, (trial, row["concurrency"])
        assert row.get("group") == "online", (trial, row.get("group"))
        records = tm.owned_rounds(row)["owned"]
        if concurrency == 4:
            records = [r for r in records if type(r.get("b")) is int and r["b"] >= 2]
        wait = []
        done = []
        close = []
        post = []
        for record in records:
            t_send = record.get("t_send")
            if not isinstance(t_send, (int, float)):
                continue
            if isinstance(record.get("t_recv"), (int, float)):
                wait.append((record["t_recv"] - t_send) * 1000.0)
            if isinstance(record.get("t_post"), (int, float)):
                done.append((record["t_post"] - t_send) * 1000.0)
        for record in records:
            if isinstance(record.get("close_ms"), (int, float)):
                close.append(float(record["close_ms"]))
            if isinstance(record.get("post_ms"), (int, float)):
                post.append(float(record["post_ms"]))
        print(
            f"trial {trial} conc {concurrency} rounds {len(records)}: "
            f"wait mean {statistics.mean(wait):.1f} ms, p1 {percentile(wait, 0.01):.1f} ms; "
            f"post-send done mean {statistics.mean(done):.1f} ms; "
            f"bookkeeping and replay {statistics.mean(close) + statistics.mean(post):.2f} ms"
        )


if __name__ == "__main__":
    main()
