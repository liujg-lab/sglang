#!/usr/bin/env python3
"""Post-send bookkeeping and replay, the last column of the overhead table.

The column covers everything the Draft does after sending the nodes, except
last-layer KV completion and bonus-token precomputation. Two parts add up:

- recorded: ``close_ms + post_ms`` of each ``d_round``, over the table's
  rounds (formal, not excluded, not prefit; at concurrency 4 only b >= 2);
- unrecorded: the rest of ``t_post - t_send`` once the recorded part and
  ``opt_post_reply_us`` are taken off. For the online configurations this is
  mostly the update of the gain statistics.

``opt_post_reply_us`` (last-layer KV completion and bonus-token
precomputation) is only logged as a sum over 32 rounds, on ``[SR Draft
round]`` lines. The unrecorded part is therefore computed per window, and only
windows whose 32 rounds all belong to the table are used.

The ClearTree rows come from ``2026-12-15-b``; the rest from this run.

Run from anywhere: ``python3 -I -B tools/post_send.py``.
"""
import json
import re
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WIDTH_RUN = HERE.parent / "2026-12-15-b"
WINDOW = 32
GROUPS = (
    (1, "fixed", HERE, "01 04 06 07"),
    (1, "w/o width", HERE, "02 03 05 08"),
    (1, "ClearTree", WIDTH_RUN, "05"),
    (4, "fixed", HERE, "09 14 17 18"),
    (4, "w/o width", HERE, "10 13 16 19"),
    (4, "w/o width (in-batch)", HERE, "11 12 15 20"),
    (4, "ClearTree", WIDTH_RUN, "16"),
)


def formal_ids(directory):
    paths = [p for p in directory.glob("client.*.jsonl") if ".rescored." not in p.name]
    assert len(paths) == 1, directory
    ids = set()
    with paths[0].open() as lines:
        for line in lines:
            meta = json.loads(line).get("response_meta_info")
            if isinstance(meta, dict) and meta.get("id"):
                ids.add(meta["id"])
    return ids


def trial(job):
    directory, concurrency = job
    ids = formal_ids(directory)
    rounds, windows = [], []
    with (directory / "draft.log").open(errors="replace") as lines:
        for line in lines:
            if "CLEAR ledger d_round]" in line:
                rec = json.loads(line[line.index("{"):])
                if not rec.get("t_send") or not rec.get("t_post"):
                    continue
                kept = (
                    bool(rec["rids"])
                    and all(rid in ids for rid in rec["rids"])
                    and not rec.get("excluded")
                    and rec.get("prefit") is None
                    and (concurrency == 1 or rec["b"] >= 2)
                )
                span = (rec["t_post"] - rec["t_send"]) * 1000.0
                recorded = (rec.get("close_ms") or 0.0) + (rec.get("post_ms") or 0.0)
                rounds.append((rec["t_send"], span, recorded, kept))
            elif "[SR Draft round]" in line:
                count = int(re.search(r"rounds=(\d+)", line).group(1))
                spent = re.search(r"'opt_post_reply_us': (\d+)", line)
                windows.append((count, int(spent.group(1)) / 1000.0 if spent else 0.0))
    rounds.sort()
    recorded = [row[2] for row in rounds if row[3]]
    rest, start = [], 0
    for count, forward in windows:
        chunk = rounds[start:start + count]
        start += count
        if count == WINDOW and len(chunk) == WINDOW and all(row[3] for row in chunk):
            rest.append((sum(row[1] - row[2] for row in chunk) - forward) / WINDOW)
    return recorded, rest


def mean(values):
    return sum(values) / len(values)


def main():
    jobs = [(run / "raw" / n, c) for c, _, run, ids in GROUPS for n in ids.split()]
    with Pool(2) as pool:
        done = iter(pool.map(trial, jobs, chunksize=1))
    for concurrency, name, _, ids in GROUPS:
        parts = [next(done) for _ in ids.split()]
        recorded = [v for part in parts for v in part[0]]
        rest = [v for part in parts for v in part[1]]
        print(
            f"c{concurrency} {name}: total {mean(recorded) + mean(rest):.2f} ms = "
            f"recorded {mean(recorded):.3f} ({len(recorded)} rounds) + "
            f"unrecorded {mean(rest):.3f} ({len(rest)} windows); per trial "
            + " ".join(f"{mean(a) + mean(b):.2f}" for a, b in parts)
        )


if __name__ == "__main__":
    main()
