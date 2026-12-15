#!/usr/bin/env python3
"""Tables 7, 8, 9 and the two online-width rows of table 11."""
import json
import sys
import types
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
REPO = RUN.parents[4]
W_CPG_LINE = "[CLEAR] width-wise child-scored paired gain (winning K)"
W_PGC_LINE = "[CLEAR] width-wise paired gain calibration (winning K)"
WIDTHS = (2, 4, 8, 16)
PAIR_SOURCES = ((2, 4, None, 2), (4, 8, "flat", None), (8, 16, "flat", None), (8, 16, None, 16))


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


def all_trials():
    rows = list(META["trials"])
    extra = RAW / "extra-trials.json"
    if extra.is_file():
        rows.extend(json.loads(extra.read_text()))
    return rows


def _directory(row):
    number = row["trial"]
    rerun = RAW / f"{number}r"
    if (RAW / number / "void.json").is_file() and (rerun / "metrics.json").is_file():
        return rerun
    return RAW / number


def owned_rounds(row):
    directory = _directory(row)
    paths = [path for path in directory.glob("client.*.jsonl") if ".rescored." not in path.name]
    if len(paths) != 1 or not (directory / "draft.log").is_file():
        return None
    clients = load_jsonl(paths[0])
    text = (directory / "draft.log").read_text(encoding="utf-8", errors="replace")
    ids = formal_ids(clients)
    classes = {"formal": [], "mixed": [], "unmatched": []}
    for record in load_rounds(text):
        classes[classify(record, ids)].append(record)
    owned = [
        record for record in classes["formal"]
        if not record.get("excluded") and record.get("prefit") is None
    ]
    return {"owned": owned, "pairs": load_pairs(text), "directory": directory}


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
        if isinstance(record.get("price_tokens"), (int, float))
        and isinstance(record.get("price_ms"), (int, float)) and record["price_ms"] > 0
    ]
    millis = sum(record["price_ms"] for record in priced)
    if millis <= 0:
        return None, len(priced)
    return sum(record["price_tokens"] for record in priced) / (millis / 1000.0), len(priced)


def _trial(concurrency, group, init_w, repeat=None, series="width"):
    found = [
        row for row in all_trials()
        if row.get("series") == series
        and int(row["concurrency"]) == concurrency
        and row["group"] == group
        and row.get("init_w") == init_w
        and (repeat is None or row.get("repeat") == repeat)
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


def _fixed_widths():
    widths = list(WIDTHS)
    for row in all_trials():
        if row.get("series") == "extra" and row.get("init_w") not in widths:
            widths.append(int(row["init_w"]))
    return widths


def table7(buckets):
    rows = []
    for concurrency in (1, 4):
        fixed = {}
        for width in WIDTHS:
            runs = []
            for repeat in (1, 2):
                found = _trial(concurrency, "fixed", width, repeat)
                runs.append({} if not found else _owned_by_cell(found[0], buckets))
            fixed[width] = runs
        cells = set()
        for runs in fixed.values():
            for grouped in runs:
                cells.update(grouped)
        for narrow, wide, source_name, source_init in PAIR_SOURCES:
            found = _trial(concurrency, "online", source_init)
            if not found:
                continue
            loaded = owned_rounds(found[0])
            pairs = [] if loaded is None else loaded["pairs"]
            for bucket, kv in sorted(cells):
                left = fixed[narrow][0].get((bucket, kv), []) + fixed[narrow][1].get((bucket, kv), [])
                right = fixed[wide][0].get((bucket, kv), []) + fixed[wide][1].get((bucket, kv), [])
                replay, samples = _replay(pairs, bucket, kv, narrow, wide)
                if len(left) < 200 or len(right) < 200 or samples < 30 or replay is None:
                    continue
                left_rate, _ = _rate(left)
                right_rate, _ = _rate(right)
                if left_rate is None or right_rate is None or left_rate <= 0:
                    continue
                actual = right_rate / left_rate - 1.0
                gaps = []
                separable = True
                for runs in (fixed[narrow], fixed[wide]):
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
                    "trial": found[0]["trial"],
                    "pair_samples": samples,
                    "fixed_rounds": [len(left), len(right)],
                    "replay_relative": replay,
                    "actual_relative": actual,
                    "replicate_gap": gap,
                    "direction": direction,
                })
    return rows


def table8(buckets):
    rows = []
    widths = _fixed_widths()
    for concurrency in (1, 4):
        pooled = {width: {} for width in widths}
        for width in widths:
            found = _trial(concurrency, "fixed", width, 1, "extra" if width not in WIDTHS else "width")
            second = _trial(concurrency, "fixed", width, 2, "extra" if width not in WIDTHS else "width")
            for row in found + second:
                for cell, records in _owned_by_cell(row, buckets).items():
                    pooled[width].setdefault(cell, []).extend(records)
        cells = set()
        for width in widths:
            cells.update(pooled[width])
        online = {}
        for init in (2, 16):
            found = _trial(concurrency, "online", init)
            loaded = None if not found else owned_rounds(found[0])
            last = {}
            for record in ([] if loaded is None else loaded["pairs"]):
                key = (record.get("bucket"), record.get("kv_bucket"))
                if record.get("target") is not None:
                    last[key] = int(record["target"])
            online[init] = last
        for cell in sorted(cells):
            rates = {}
            counts = {}
            for width in widths:
                rate, count = _rate(pooled[width].get(cell, []))
                rates[width] = rate
                counts[width] = count
            present = {width: rate for width, rate in rates.items() if rate is not None and counts[width] >= 100}
            best = None if not present else max(present, key=present.get)
            item = {
                "concurrency": concurrency,
                "bucket": cell[0],
                "kv_bucket": cell[1],
                "rates": {str(width): rate for width, rate in rates.items()},
                "counts": {str(width): counts[width] for width in widths},
                "best_w": best,
            }
            for init in (2, 16):
                chosen = online[init].get(cell)
                loss = None
                if chosen in present and best is not None and present[best] > 0:
                    loss = 1.0 - present[chosen] / present[best]
                item[f"from_{init}"] = chosen
                item[f"loss_from_{init}"] = loss
            rows.append(item)
    return rows


def _primary(metrics, concurrency):
    name = "decode_tok_s" if int(concurrency) == 1 else "output_tok_s"
    value = metrics.get(name)
    return None if not isinstance(value, (int, float)) else float(value)


def _metrics(row):
    path = _directory(row) / "metrics.json"
    if not path.is_file():
        return None
    item = json.loads(path.read_text())
    if str(item.get("verdict", "")).startswith("作废"):
        return None
    return item


def _mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return None if not values else sum(values) / len(values)


def _spread(values):
    if len(values) < 2 or _mean(values) in (None, 0):
        return None
    return (max(values) - min(values)) / _mean(values)


def table9_selected():
    rows = []
    for concurrency in (1, 4):
        fixed = {}
        gaps = []
        for width in _fixed_widths():
            series = "extra" if width not in WIDTHS else "width"
            values = []
            for repeat in (1, 2):
                found = _trial(concurrency, "fixed", width, repeat, series)
                item = None if not found else _metrics(found[0])
                if item is not None:
                    values.append(_primary(item, concurrency))
            fixed[width] = values
            gap = _spread(values)
            if gap is not None:
                gaps.append(gap)
        present = {width: _mean(values) for width, values in fixed.items() if len(values) == 2}
        best = None if not present else max(present, key=present.get)
        online = _trial(concurrency, "online", None)
        online_metrics = None if not online else _metrics(online[0])
        online_value = None if online_metrics is None else _primary(online_metrics, concurrency)
        gate = None if not gaps else max(gaps)
        relative = None
        if online_value is not None and best is not None and present[best] > 0:
            relative = online_value / present[best] - 1.0
        rows.append({
            "concurrency": concurrency,
            "fixed_means": {str(width): value for width, value in present.items()},
            "best_w": best,
            "best": None if best is None else present[best],
            "online_trial": None if not online else online[0]["trial"],
            "online": online_value,
            "G": gate,
            "relative": relative,
            "separable": None if relative is None or gate is None else abs(relative) > gate,
            "probe_share": None if online_metrics is None else online_metrics.get("probe_share"),
        })
    return rows


def table9_mismatch():
    groups = {"4": [], "16": [], "online": []}
    blocks = {}
    for row in all_trials():
        if row.get("series") != "mismatch":
            continue
        item = _metrics(row)
        if item is None:
            continue
        value = _primary(item, 4)
        if value is None:
            continue
        block = blocks.setdefault(int(row["block"]), {"4": [], "16": [], "online": []})
        if row["group"] == "online":
            groups["online"].append(value)
            block["online"].append(value)
        else:
            key = str(int(row["init_w"]))
            groups[key].append(value)
            block[key].append(value)
    mean4, mean16, mean_online = _mean(groups["4"]), _mean(groups["16"]), _mean(groups["online"])
    spreads = [_spread(groups[name]) for name in ("4", "16", "online")]
    spreads = [item for item in spreads if item is not None]
    repeat = None if not spreads else max(spreads)
    if None in (mean4, mean16, mean_online) or repeat is None:
        return {"verdict": "样本不足", "mean_w4": mean4, "mean_w16": mean16, "mean_online": mean_online}
    bar = max(repeat, float(META["noise"]))
    gap = (mean4 - mean16) / ((mean4 + mean16) / 2.0)
    delta = (mean_online - mean4) / ((mean_online + mean4) / 2.0)
    recovery = separable = None
    block_rows = []
    if gap > 0 and gap > bar:
        verdict = "形成错配"
        recovery = (mean_online - mean16) / (mean4 - mean16)
        signs = []
        for number, item in sorted(blocks.items()):
            left, right, online = _mean(item["4"]), _mean(item["16"]), _mean(item["online"])
            denom = None if None in (left, right) else left - right
            block_rows.append({
                "block": number,
                "T4": left,
                "T16": right,
                "Ton": online,
                "recovery": None if not denom else (online - right) / denom,
                "online_minus_4": None if None in (online, left) else online - left,
            })
            if online is not None and left is not None and online != left:
                signs.append(1 if online > left else -1)
        same = bool(signs) and all(sign == signs[0] for sign in signs) and len(signs) == len(blocks)
        separable = "分得开" if abs(delta) > bar and same else "分不开"
    elif gap < 0 and -gap > bar:
        verdict = "固定 W=4 比固定 W=16 更慢"
    else:
        verdict = "本场未形成错配"
    probe = []
    before = []
    for row in all_trials():
        if row.get("series") != "mismatch" or row["group"] != "online":
            continue
        item = _metrics(row)
        if item is None:
            continue
        if isinstance(item.get("probe_share"), (int, float)):
            probe.append(item["probe_share"])
    return {
        "mean_w4": mean4,
        "mean_w16": mean16,
        "mean_online": mean_online,
        "G": repeat,
        "threshold": float(META["noise"]),
        "D": gap,
        "delta": delta,
        "recovery": recovery,
        "blocks": block_rows,
        "verdict": verdict,
        "separable": separable,
        "probe_share": _mean(probe),
        "served_before_switch": before,
    }


def _percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def table11():
    rows = []
    for concurrency, init in ((1, None), (4, None)):
        found = _trial(concurrency, "online", init)
        if not found:
            continue
        loaded = owned_rounds(found[0])
        records = [] if loaded is None else loaded["owned"]
        if concurrency == 4:
            records = [record for record in records if type(record.get("b")) is int and record["b"] >= 2]
        sums = []
        parts = {name: [] for name in ("policy_recv_ms", "policy_plan_ms", "policy_grow_ms", "policy_final_k_ms", "post_ms", "price_ms")}
        late = 0
        for record in records:
            values = []
            complete = True
            for name in ("policy_recv_ms", "policy_plan_ms", "policy_grow_ms", "policy_final_k_ms"):
                value = record.get(name)
                if not isinstance(value, (int, float)):
                    complete = False
                    break
                parts[name].append(float(value))
                values.append(float(value))
            if complete:
                sums.append(sum(values))
            if isinstance(record.get("post_ms"), (int, float)):
                parts["post_ms"].append(float(record["post_ms"]))
            if isinstance(record.get("price_ms"), (int, float)) and record["price_ms"] > 0:
                parts["price_ms"].append(float(record["price_ms"]))
            if record.get("draft_floor") is True:
                late += 1
        price = _mean(parts["price_ms"])
        decision = _mean(sums)
        rows.append({
            "trial": found[0]["trial"],
            "concurrency": concurrency,
            "rounds": len(records),
            "recv_ms": _mean(parts["policy_recv_ms"]),
            "plan_ms": _mean(parts["policy_plan_ms"]),
            "grow_ms": _mean(parts["policy_grow_ms"]),
            "final_k_ms": _mean(parts["policy_final_k_ms"]),
            "decision_mean_ms": decision,
            "decision_p99_ms": _percentile(sums, 0.99),
            "share": None if not price or decision is None else decision / price,
            "post_ms": _mean(parts["post_ms"]),
            "draft_not_ready": None if not records else late / len(records),
        })
    return rows


def w16_notes():
    notes = []
    for row in all_trials():
        if row.get("init_w") != 16 or row.get("group") != "online":
            continue
        item = _metrics(row)
        if item is None:
            continue
        notes.append({
            "trial": row["trial"],
            "w16_pairs": item.get("w16_pairs"),
            "w16_capped": item.get("w16_capped"),
            "superset_32": item.get("superset_32"),
            "note": item.get("note"),
        })
    return notes


def main():
    buckets = _buckets()
    payload = {
        "table7": table7(buckets),
        "table8": table8(buckets),
        "table9_selected": table9_selected(),
        "table9_mismatch": table9_mismatch(),
        "table11": table11(),
        "w16": w16_notes(),
    }
    (RAW / "tables.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: (len(value) if isinstance(value, list) else value.get("verdict")) for key, value in payload.items()}, indent=2))


if __name__ == "__main__":
    main()
