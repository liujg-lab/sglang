#!/usr/bin/env python3
"""Table 13 columns. Formal rounds are selected by request id."""
import json
import statistics
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
ROUNDS = "[CLEAR ledger d_round] "


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def formal_ids(rows):
    found = set()
    for record in rows:
        meta = record.get("response_meta_info")
        rid = meta.get("id") if isinstance(meta, dict) else None
        if isinstance(rid, str) and rid:
            found.add(rid)
    return found


def load_rounds(text):
    rows = []
    for line in text.splitlines():
        if ROUNDS not in line:
            continue
        rows.append(json.loads(line.split(ROUNDS, 1)[1]))
    return rows


def classify(record, ids):
    """formal when every rid is a formal request; mixed when only some are."""
    rids = record.get("rids")
    if not isinstance(rids, list) or not rids or not all(isinstance(rid, str) and rid for rid in rids):
        return "unmatched"
    inside = [rid in ids for rid in rids]
    if all(inside):
        return "formal"
    if any(inside):
        return "mixed"
    return "unmatched"


def _mean(values):
    return None if not values else sum(values) / len(values)


def _median(values):
    return None if not values else statistics.median(values)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def depth_cap_stats(owned):
    rows = capped = 0
    for record in owned:
        by_rid = record.get("e_rid")
        if not isinstance(by_rid, dict):
            continue
        for item in by_rid.values():
            if not isinstance(item, dict):
                continue
            depth, cap = item.get("depth"), item.get("depth_cap")
            if type(depth) is int and type(cap) is int:
                rows += 1
                if depth == cap:
                    capped += 1
    return {
        "depth_cap_rows": rows,
        "depth_cap_hits": capped,
        "depth_cap_ratio": None if not rows else capped / rows,
    }


def theta_report(owned, rho, concurrency):
    """Median of theta/rho against each group's measured tokens per millisecond.

    Concurrency 1 uses one group. Concurrency 4 splits by batch size, because
    theta is estimated per batch. A group needs 10 priced rounds to count.
    """
    rows = []
    for record in owned:
        theta, tokens, ms, batch = (
            record.get("theta"), record.get("price_tokens"), record.get("price_ms"), record.get("b")
        )
        if not (_number(theta) and theta > 0 and _number(tokens) and _number(ms) and ms > 0):
            continue
        if type(batch) is not int or batch < 1:
            continue
        rows.append((batch, float(theta), float(tokens), float(ms)))
    groups = {"all": rows} if int(concurrency) == 1 else {}
    if int(concurrency) != 1:
        for batch, theta, tokens, ms in rows:
            groups.setdefault(str(batch), []).append((batch, theta, tokens, ms))
    ratios = {}
    ok = True
    checked = 0
    scale = float(rho)
    for key, group in groups.items():
        if len(group) < 10:
            continue
        rate = sum(item[2] for item in group) / sum(item[3] for item in group)
        if rate <= 0:
            continue
        samples = sorted(item[1] / scale / rate for item in group)
        ratio = samples[len(samples) // 2]
        ratios[key] = ratio
        checked += 1
        if not 0.5 <= ratio <= 2.0:
            ok = False
    if checked == 0:
        ok = False
    return {"theta_ratios": ratios, "theta_ok": ok}


def summarize_trial(row):
    directory = RAW / row["trial"]
    paths = list(directory.glob("client.*.jsonl"))
    if len(paths) != 1 or not (directory / "draft.log").is_file():
        return {"trial": row["trial"], "status": "missing"}
    clients = load_jsonl(paths[0])
    ids = formal_ids(clients)
    rounds = load_rounds((directory / "draft.log").read_text(encoding="utf-8", errors="replace"))
    classes = {"formal": [], "mixed": [], "unmatched": []}
    for record in rounds:
        classes[classify(record, ids)].append(record)
    owned = [
        record for record in classes["formal"]
        if not record.get("excluded") and record.get("prefit") is None
    ]
    depths = []
    missing_mass = 0
    mass_rows = 0
    uncovered = 0
    modes = {}
    target_fallback = 0
    for record in classes["formal"]:
        reasons = record.get("exclude_reason") or []
        if isinstance(reasons, list) and "target_fallback" in reasons:
            target_fallback += 1
    for record in owned:
        mode = record.get("k_mode")
        modes[str(mode)] = modes.get(str(mode), 0) + 1
        rows_by_rid = record.get("e_rid")
        if not isinstance(rows_by_rid, dict):
            continue
        for item in rows_by_rid.values():
            if not isinstance(item, dict):
                continue
            depth = item.get("depth")
            if isinstance(depth, int):
                depths.append(depth)
            mass = item.get("mass_d")
            if not isinstance(mass, list) or not mass:
                missing_mass += 1
                continue
            mass_rows += 1
            if mass[-1] == 0:
                uncovered += 1
    priced = [
        record for record in owned
        if isinstance(record.get("price_tokens"), (int, float))
        and isinstance(record.get("price_ms"), (int, float))
        and record["price_ms"] > 0
    ]
    price_tokens = sum(record["price_tokens"] for record in priced)
    price_ms = sum(record["price_ms"] for record in priced)
    accepted = [record["accepted"] for record in owned if isinstance(record.get("accepted"), (int, float))]
    def series(name):
        return [record[name] for record in owned if isinstance(record.get(name), (int, float))]

    csv_path = paths[0].with_suffix(".csv")
    csv_row = {}
    if csv_path.is_file():
        import csv
        with csv_path.open(newline="") as handle:
            found = list(csv.DictReader(handle))
        if len(found) == 1:
            csv_row = found[0]
    primary_name = "Decode tok/s" if int(row["concurrency"]) == 1 else "Output tok/s (wall)"
    primary = csv_row.get(primary_name)
    return {
        "trial": row["trial"],
        "table": row.get("table"),
        "label": row["label"],
        "concurrency": int(row["concurrency"]),
        "status": "measured",
        "requests": len(clients),
        "formal_ids": len(ids),
        "mixed_rounds": len(classes["mixed"]),
        "formal_rounds": len(classes["formal"]),
        "measured_rounds": len(owned),
        "target_fallback_rounds": target_fallback,
        "k_mode": modes,
        "primary_tok_s": None if primary in (None, "") else float(primary),
        "decode_tok_s": _float(csv_row.get("Decode tok/s")),
        "output_tok_s": _float(csv_row.get("Output tok/s (wall)")),
        "round_tok_s": None if not priced else price_tokens / (price_ms / 1000.0),
        "price_rounds": len(priced),
        "accepted_per_round": _mean(accepted),
        "mean_depth": _mean(depths),
        "depth_rows": len(depths),
        "mean_k": _mean(series("k")),
        "uncovered_ratio": None if not mass_rows else uncovered / mass_rows,
        "mass_rows": mass_rows,
        "mass_missing": missing_mass,
        "uncovered_rows": uncovered,
        "layer_ms": _mean(series("layer_wall_ms")),
        "hold_ms": _mean(series("hold_ms")),
        "q_ms": _mean(series("q_ms")),
        "hold_ms_median": _median(series("hold_ms")),
        "q_ms_median": _median(series("q_ms")),
        "draft_floor_rounds": sum(1 for record in owned if record.get("draft_floor") is True),
        "draft_floor_ratio": None if not owned else sum(1 for record in owned if record.get("draft_floor") is True) / len(owned),
        "delta_ms": row.get("delta_ms"),
        "direction": row.get("direction"),
        "repeat": row.get("repeat"),
        "rule": row.get("rule"),
        "w_kind": sorted({str(record.get("w_kind")) for record in owned}),
        **depth_cap_stats(owned),
    }


def _float(text):
    if text in (None, ""):
        return None
    return float(text)


def summarize():
    return [summarize_trial(row) for row in META["trials"]]


def owned_rounds(row):
    directory = RAW / row["trial"]
    paths = list(directory.glob("client.*.jsonl"))
    if len(paths) != 1 or not (directory / "draft.log").is_file():
        return []
    ids = formal_ids(load_jsonl(paths[0]))
    rounds = load_rounds((directory / "draft.log").read_text(encoding="utf-8", errors="replace"))
    owned = []
    for record in rounds:
        if classify(record, ids) != "formal" or record.get("excluded") or record.get("prefit") is not None:
            continue
        owned.append(record)
    return owned


def main():
    rows = summarize()
    (RAW / "table13.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
