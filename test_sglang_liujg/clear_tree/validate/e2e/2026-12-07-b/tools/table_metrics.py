#!/usr/bin/env python3
"""Table 7 and 8 columns. Formal rounds are selected by request id."""
import json
import sys
import types
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
REPO = RUN.parents[4]


def _load_width_functions():
    """Import the live helpers without executing ``sglang/__init__.py``."""
    root = REPO / "python" / "sglang"
    packages = {
        "sglang": root,
        "sglang.srt": root / "srt",
        "sglang.srt.speculative": root / "srt" / "speculative",
        "sglang.srt.speculative.clear_tree_remote": root / "srt" / "speculative" / "clear_tree_remote",
    }
    for name, path in packages.items():
        module = sys.modules.get(name)
        if module is None or not hasattr(module, "__path__"):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            module.__package__ = name
            sys.modules[name] = module
    sys.path.insert(0, str(REPO / "python"))
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import batch_bucket
    from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import width_kv_bucket
    return batch_bucket, width_kv_bucket


batch_bucket, width_kv_bucket = _load_width_functions()

ROUNDS = "[CLEAR ledger d_round] "
PAIRS = "[CLEAR ledger d_wpair] "
WIDTHS = (2, 4, 8, 16)
# (narrow, wide, which online run). 8→16 is reported from both starts.
PAIR_SOURCES = ((2, 4, None, 2), (4, 8, "flat", None), (8, 16, "flat", None), (8, 16, None, 16))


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


def _records(text, marker):
    rows = []
    for line in text.splitlines():
        if marker not in line:
            continue
        rows.append(json.loads(line.split(marker, 1)[1]))
    return rows


def load_rounds(text):
    return _records(text, ROUNDS)


def load_pairs(text):
    return _records(text, PAIRS)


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


def _float(text):
    if text in (None, ""):
        return None
    return float(text)


def owned_rounds(row):
    directory = RAW / row["trial"]
    paths = list(directory.glob("client.*.jsonl"))
    if len(paths) != 1 or not (directory / "draft.log").is_file():
        return None
    clients = load_jsonl(paths[0])
    text = (directory / "draft.log").read_text(encoding="utf-8", errors="replace")
    ids = formal_ids(clients)
    classes = {"formal": [], "mixed": [], "unmatched": []}
    for record in load_rounds(text):
        classes[classify(record, ids)].append(record)
    owned = [record for record in classes["formal"] if not record.get("excluded") and record.get("prefit") is None]
    return {"clients": clients, "ids": ids, "classes": classes, "owned": owned, "pairs": load_pairs(text), "csv": paths[0].with_suffix(".csv")}


def summarize_trial(row):
    loaded = owned_rounds(row)
    if loaded is None:
        return {"trial": row["trial"], "status": "missing"}
    owned = loaded["owned"]
    modes = {}
    target_fallback = 0
    for record in loaded["classes"]["formal"]:
        reasons = record.get("exclude_reason") or []
        if isinstance(reasons, list) and "target_fallback" in reasons:
            target_fallback += 1
    for record in owned:
        modes[str(record.get("k_mode"))] = modes.get(str(record.get("k_mode")), 0) + 1
    priced = [
        record for record in owned
        if isinstance(record.get("price_tokens"), (int, float)) and isinstance(record.get("price_ms"), (int, float)) and record["price_ms"] > 0
    ]
    tokens = sum(record["price_tokens"] for record in priced)
    millis = sum(record["price_ms"] for record in priced)
    accepted = [record["accepted"] for record in owned if isinstance(record.get("accepted"), (int, float))]
    import csv
    csv_row = {}
    if loaded["csv"].is_file():
        with loaded["csv"].open(newline="") as handle:
            found = list(csv.DictReader(handle))
        if len(found) == 1:
            csv_row = found[0]
    primary_name = "Decode tok/s" if int(row["concurrency"]) == 1 else "Output tok/s (wall)"
    primary = csv_row.get(primary_name)
    value = modes.get("value", 0)
    return {
        "trial": row["trial"],
        "label": row["label"],
        "group": row["group"],
        "init_w": row["init_w"],
        "repeat": row["repeat"],
        "concurrency": int(row["concurrency"]),
        "status": "measured",
        "requests": len(loaded["clients"]),
        "formal_ids": len(loaded["ids"]),
        "mixed_rounds": len(loaded["classes"]["mixed"]),
        "measured_rounds": len(owned),
        "target_fallback_rounds": target_fallback,
        "k_mode": modes,
        "value_majority": value > len(owned) - value,
        "primary_tok_s": None if primary in (None, "") else float(primary),
        "decode_tok_s": _float(csv_row.get("Decode tok/s")),
        "output_tok_s": _float(csv_row.get("Output tok/s (wall)")),
        "round_tok_s": None if not priced else tokens / (millis / 1000.0),
        "accepted_per_round": None if not accepted else sum(accepted) / len(accepted),
        "w_kind": sorted({str(record.get("w_kind")) for record in owned}),
        "wpair_rows": len(loaded["pairs"]),
        "wpair_rules": sorted({str(item.get("rule")) for item in loaded["pairs"]}),
        **depth_cap_stats(owned),
    }


def _buckets():
    fit = json.loads((RAW / "00" / "clear_tree_fit.json").read_text())
    return [int(item) for item in fit["header"]["buckets"]]


def _cell(record, buckets):
    batch = record.get("b")
    max_ell = record.get("max_ell")
    if type(batch) is not int or type(max_ell) is not int:
        return None
    bucket = batch_bucket(batch)
    if bucket not in (1, 2):
        return None
    return bucket, width_kv_bucket(max_ell, buckets)


def _rate(records):
    priced = [
        record for record in records
        if isinstance(record.get("price_tokens"), (int, float)) and isinstance(record.get("price_ms"), (int, float)) and record["price_ms"] > 0
    ]
    millis = sum(record["price_ms"] for record in priced)
    if millis <= 0:
        return None, len(priced)
    return sum(record["price_tokens"] for record in priced) / (millis / 1000.0), len(priced)


def _trial(concurrency, group, init_w, repeat=None):
    found = [
        row for row in META["trials"]
        if int(row["concurrency"]) == concurrency and row["group"] == group and row["init_w"] == init_w
        and (repeat is None or int(row["repeat"]) == repeat)
    ]
    return found


def _owned_by_cell(row, buckets):
    loaded = owned_rounds(row)
    grouped = {}
    if loaded is None:
        return grouped
    for record in loaded["owned"]:
        cell = _cell(record, buckets)
        if cell is None:
            continue
        grouped.setdefault(cell, []).append(record)
    return grouped


def _replay(records, bucket, kv, narrow, wide):
    total = weight = 0.0
    count = 0
    for record in records:
        if record.get("rule") != "simple" or record.get("metric") != "ratio":
            continue
        if record.get("bucket") != bucket or record.get("kv_bucket") != kv:
            continue
        served = record.get("w")
        if served == narrow:
            value, samples = record.get("r_up"), record.get("n_up")
        elif served == wide:
            raw, samples = record.get("r_dn"), record.get("n_down")
            value = None if not isinstance(raw, (int, float)) else (1.0 / (1.0 + float(raw)) - 1.0)
        else:
            continue
        if not isinstance(value, (int, float)) or type(samples) is not int or samples <= 0:
            continue
        total += float(value) * samples
        weight += samples
        count += samples
    return (None if weight <= 0 else total / weight), count


def table7(buckets):
    rows = []
    for concurrency in (1, 4):
        fixed = {}
        for width in WIDTHS:
            runs = []
            for repeat in (1, 2):
                trial = _trial(concurrency, "fixed", width, repeat)[0]
                runs.append(_owned_by_cell(trial, buckets))
            fixed[width] = runs
        cells = set()
        for runs in fixed.values():
            for grouped in runs:
                cells.update(grouped)
        for narrow, wide, source_name, source_init in PAIR_SOURCES:
            online = _trial(concurrency, "online", source_init)[0]
            loaded = owned_rounds(online)
            pairs = [] if loaded is None else loaded["pairs"]
            for bucket, kv in sorted(cells):
                left = fixed[narrow][0].get((bucket, kv), []) + fixed[narrow][1].get((bucket, kv), [])
                right = fixed[wide][0].get((bucket, kv), []) + fixed[wide][1].get((bucket, kv), [])
                left_n = len(left)
                right_n = len(right)
                replay, samples = _replay(pairs, bucket, kv, narrow, wide)
                if left_n < 200 or right_n < 200 or samples < 30 or replay is None:
                    continue
                left_rate, _ = _rate(left)
                right_rate, _ = _rate(right)
                if left_rate is None or right_rate is None or left_rate <= 0:
                    continue
                actual = right_rate / left_rate - 1.0
                gaps = []
                separable = True
                for width, runs in ((narrow, fixed[narrow]), (wide, fixed[wide])):
                    rates = []
                    for grouped in runs:
                        rate, count = _rate(grouped.get((bucket, kv), []))
                        if rate is None or rate <= 0 or count == 0:
                            separable = False
                        else:
                            rates.append(rate)
                    if len(rates) == 2 and rates[1] > 0:
                        gaps.append(abs(rates[0] / rates[1] - 1.0))
                    else:
                        separable = False
                gap = None if not gaps else max(gaps)
                if not separable or gap is None or abs(actual) < gap:
                    direction = "分不开"
                elif (replay > 0) == (actual > 0):
                    direction = "一致"
                else:
                    direction = "不一致"
                rows.append({
                    "concurrency": concurrency,
                    "bucket": bucket,
                    "kv_bucket": kv,
                    "pair": f"{narrow}->{wide}",
                    "source": "flat" if source_name == "flat" else f"init {source_init}",
                    "trial": online["trial"],
                    "pair_samples": samples,
                    "fixed_rounds": [left_n, right_n],
                    "replay_relative": replay,
                    "actual_relative": actual,
                    "replicate_gap": gap,
                    "direction": direction,
                })
    return rows


def table8(buckets):
    rows = []
    for concurrency in (1, 4):
        pooled = {width: {} for width in WIDTHS}
        separate = {width: [{}, {}] for width in WIDTHS}
        for width in WIDTHS:
            for index, repeat in enumerate((1, 2)):
                trial = _trial(concurrency, "fixed", width, repeat)[0]
                grouped = _owned_by_cell(trial, buckets)
                for cell, records in grouped.items():
                    separate[width][index].setdefault(cell, []).extend(records)
                    pooled[width].setdefault(cell, []).extend(records)
        cells = set()
        for width in WIDTHS:
            cells.update(pooled[width])
        online = {}
        for init in (2, 16):
            trial = _trial(concurrency, "online", init)[0]
            loaded = owned_rounds(trial)
            last = {}
            for record in ([] if loaded is None else loaded["pairs"]):
                key = (record.get("bucket"), record.get("kv_bucket"))
                if record.get("target") is not None:
                    last[key] = int(record["target"])
            online[init] = last
        for cell in sorted(cells):
            rates = {}
            for width in WIDTHS:
                rate, _count = _rate(pooled[width].get(cell, []))
                rates[width] = rate
            present = {width: rate for width, rate in rates.items() if rate is not None}
            best = None if not present else max(present, key=present.get)
            item = {
                "concurrency": concurrency,
                "bucket": cell[0],
                "kv_bucket": cell[1],
                "rates": rates,
                "best_w": best,
            }
            for init in (2, 16):
                chosen = online[init].get(cell)
                loss = None
                if chosen in present and best is not None and present[best] > 0:
                    loss = 100.0 * (1.0 - present[chosen] / present[best])
                item[f"from_{init}"] = chosen
                item[f"loss_from_{init}"] = loss
            rows.append(item)
    return rows


def summarize():
    return [summarize_trial(row) for row in META["trials"]]


def main():
    buckets = _buckets()
    payload = {"trials": summarize(), "table7": table7(buckets), "table8": table8(buckets)}
    (RAW / "tables.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
