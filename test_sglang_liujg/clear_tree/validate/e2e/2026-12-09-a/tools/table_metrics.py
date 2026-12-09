#!/usr/bin/env python3
"""Cell rates and the pre-registered mismatch decision. Formal rounds are selected by request id."""
import hashlib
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
SOURCE_FIT = RUN.parent / "2026-12-07-b" / "raw" / "00" / "clear_tree_fit.json"
FIT_SHA = "80f84c73cf22dfbfbcdd048545ee75c4d76ca9c32c062f4344cecb412b515243"


def kv_buckets():
    digest = hashlib.sha256(SOURCE_FIT.read_bytes()).hexdigest()
    if digest != FIT_SHA:
        raise RuntimeError(f"source fit sha is {digest}")
    header = json.loads(SOURCE_FIT.read_text())["header"]
    return [int(item) for item in header["buckets"]]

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



def client_paths(directory):
    return [path for path in directory.glob("client.*.jsonl") if ".rescored." not in path.name]


def round_log(directory):
    sliced = directory / "draft-slice.log"
    if sliced.is_file():
        return sliced
    full = directory / "draft.log"
    return full if full.is_file() else None


def load_trial(trial, buckets):
    directory = RAW / trial["trial"]
    paths = client_paths(directory)
    log = round_log(directory)
    if len(paths) != 1 or log is None:
        return None
    clients = load_jsonl(paths[0])
    text = log.read_text(encoding="utf-8", errors="replace")
    ids = formal_ids(clients)
    owned = []
    for record in load_rounds(text):
        if classify(record, ids) != "formal" or record.get("excluded") or record.get("prefit") is not None:
            continue
        owned.append(record)
    return {"trial": trial, "owned": owned, "pairs": load_pairs(text), "buckets": buckets}


def cell_of(record, buckets):
    batch = record.get("b")
    if type(batch) is not int:
        return None
    bucket = batch_bucket(batch)
    if bucket not in (1, 2):
        return None
    kv = record.get("width_kv")
    if kv is None:
        max_ell = record.get("max_ell")
        if type(max_ell) is not int:
            return None
        kv = width_kv_bucket(max_ell, buckets)
    if type(kv) is not int or kv < 0:
        return None
    return bucket, kv


def rate_of(records):
    priced = [
        record for record in records
        if isinstance(record.get("price_tokens"), (int, float))
        and isinstance(record.get("price_ms"), (int, float)) and record["price_ms"] > 0
    ]
    millis = sum(record["price_ms"] for record in priced)
    if millis <= 0:
        return None
    return sum(record["price_tokens"] for record in priced) / (millis / 1000.0)


def mean(values):
    return sum(values) / len(values)


def spread(values):
    if len(values) < 2:
        return 0.0
    mid = mean(values)
    if mid == 0:
        return None
    return (max(values) - min(values)) / mid


def primary(row):
    return row["decode_tok_s"] if row["scenario"] == "B" else row["output_tok_s"]


def start_width(trial, bucket):
    if trial.get("init_w") is not None:
        return int(trial["init_w"])
    return 8 if int(bucket) == 1 else 4


def pair_view(pairs):
    found = []
    for item in pairs:
        found.append({
            "bucket": item.get("bucket"),
            "kv_bucket": item.get("kv_bucket"),
            "w": item.get("w"),
            "r_dn": item.get("r_dn"),
            "r_up": item.get("r_up"),
            "decision": item.get("decision"),
            "target": item.get("target"),
            "n_up": item.get("n_up"),
            "n_down": item.get("n_down"),
        })
    return found


def last_targets(pairs):
    found = {}
    for item in pairs:
        if item.get("target") is None:
            continue
        found[(item.get("bucket"), item.get("kv_bucket"))] = int(item["target"])
    return found


def switch_rows(loaded):
    grouped = {}
    buckets = loaded["buckets"]
    for record in loaded["owned"]:
        cell = cell_of(record, buckets)
        if cell is not None:
            grouped.setdefault(cell, []).append(record)
    rows = []
    first = {}
    for bucket, kv in sorted(grouped):
        ordered = sorted(grouped[(bucket, kv)], key=lambda item: item.get("rpc_seq") if type(item.get("rpc_seq")) is int else 0)
        start = start_width(loaded["trial"], bucket)
        change = next((item for item in ordered if item.get("w") not in (None, start)), None)
        seq = None if change is None else change.get("rpc_seq")
        first[(bucket, kv)] = seq
        rows.append({
            "bucket": bucket,
            "kv_bucket": kv,
            "start_w": start,
            "rounds": len(ordered),
            "first_switch_rpc": seq,
            "first_switch_t_stop": None if change is None else change.get("t_stop"),
        })
    return rows, first


def served_before_switch(loaded, first):
    numer = denom = 0
    for record in loaded["owned"]:
        denom += 1
        cell = cell_of(record, loaded["buckets"])
        if cell is None or record.get("w") != 8:
            continue
        seq = record.get("rpc_seq")
        switch = first.get(cell)
        if switch is None or (type(seq) is int and type(switch) is int and seq < switch):
            numer += 1
    return numer, denom


def probe_share(owned):
    if not owned:
        return None
    return sum(1 for record in owned if record.get("w_kind") != "ordinary") / len(owned)


def fixed_cells(loaded_rows, scenario):
    pooled = {}
    for loaded in loaded_rows:
        trial = loaded["trial"]
        if trial["scenario"] != scenario or trial["group"] != "fixed":
            continue
        width = int(trial["init_w"])
        for record in loaded["owned"]:
            cell = cell_of(record, loaded["buckets"])
            if cell is not None:
                pooled.setdefault((cell, width), []).append(record)
    cells = []
    keys = sorted({cell for cell, _width in pooled})
    minimum = int(META["min_cell_rounds"])
    for bucket, kv in keys:
        left = pooled.get(((bucket, kv), 4), [])
        right = pooled.get(((bucket, kv), 8), [])
        eligible = len(left) >= minimum and len(right) >= minimum
        rate4, rate8 = rate_of(left), rate_of(right)
        best = None
        if eligible and rate4 is not None and rate8 is not None and rate4 != rate8:
            best = 4 if rate4 > rate8 else 8
        cells.append({
            "bucket": bucket, "kv_bucket": kv, "eligible": eligible,
            "n4": len(left), "n8": len(right), "rate4": rate4, "rate8": rate8, "best": best,
        })
    return cells


def online_cells(loaded, eligible):
    targets = last_targets(loaded["pairs"])
    rows = []
    for cell in eligible:
        key = (cell["bucket"], cell["kv_bucket"])
        chosen = targets.get(key)
        rows.append({
            "trial": loaded["trial"]["trial"],
            "bucket": cell["bucket"],
            "kv_bucket": cell["kv_bucket"],
            "chosen": chosen,
            "best": cell["best"],
            "match": chosen is not None and cell["best"] is not None and chosen == cell["best"],
        })
    return rows


def decide(metrics, scenario):
    rows = [row for row in metrics if row.get("scenario") == scenario]
    groups = {"4": [], "8": [], "online": []}
    blocks = {}
    for row in rows:
        value = primary(row)
        if row["group"] == "online":
            groups["online"].append(value)
            blocks.setdefault(int(row["block"]), {"online": [], "8": []})["online"].append(value)
        else:
            groups[str(int(row["init_w"]))].append(value)
            if int(row["init_w"]) == 8:
                blocks.setdefault(int(row["block"]), {"online": [], "8": []})["8"].append(value)
    mean4, mean8, mean_online = mean(groups["4"]), mean(groups["8"]), mean(groups["online"])
    repeat = max(spread(groups[name]) for name in ("4", "8", "online"))
    bar = max(repeat, float(META["noise"][scenario]))
    gap = (mean4 - mean8) / ((mean4 + mean8) / 2.0)
    gain = mean_online / mean8 - 1.0
    recovery = separable = None
    if gap > 0 and gap > bar:
        verdict = "形成错配"
        block_ok = all(mean(item["online"]) > mean(item["8"]) for item in blocks.values())
        separable = "分得开" if gain > repeat and block_ok else "分不开"
        recovery = (mean_online - mean8) / (mean4 - mean8)
    elif gap < 0 and -gap > bar:
        verdict = "平表本来就对，在线组从 8 换到 4 是误判"
    else:
        verdict = "本场未形成错配"
    return {
        "scenario": scenario,
        "concurrency": 4 if scenario == "A" else 1,
        "primary": "output_tok_s" if scenario == "A" else "decode_tok_s",
        "mean_w4": mean4,
        "mean_w8": mean8,
        "mean_online": mean_online,
        "G": repeat,
        "threshold": float(META["noise"][scenario]),
        "D": gap,
        "g": gain,
        "recovery": recovery,
        "verdict": verdict,
        "separable": separable,
        "best_w": 4 if verdict == "形成错配" else (8 if verdict.startswith("平表") else None),
        "mismatch_w": 8 if verdict == "形成错配" else None,
    }


def headline():
    rows = []
    for trial in META["trials"]:
        path = RAW / trial["trial"] / "metrics.json"
        if not path.is_file():
            continue
        item = json.loads(path.read_text())
        item["scenario"] = trial["scenario"]
        item["block"] = trial["block"]
        item["dataset"] = trial["dataset"]
        item["items"] = trial["items"]
        rows.append(item)
    return rows


def write_results(head, decisions, probe, before):
    path = RUN / "run.md"
    text = path.read_text()
    if "\n## 结果\n" in text:
        text = text.split("\n## 结果\n", 1)[0].rstrip() + "\n"
    lines = ["", "## 结果", "",
             "| 轮次 | 场景 | 组 | 主指标 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 计入轮 |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    by_trial = {row["trial"]: row for row in head}
    for trial in META["trials"]:
        row = by_trial.get(trial["trial"])
        if row is None:
            continue
        value = primary(row)
        rate = row.get("round_rate")
        rate_text = "—" if rate is None else f"{rate:.2f}"
        lines.append(
            f"| {row['trial']} | {row['scenario']} | {row['label']} | {value:.2f} | "
            f"{row['decode_tok_s']:.2f} | {row['output_tok_s']:.2f} | {rate_text} | {row['measured_rounds']} |"
        )
    lines.append("")
    for scenario in ("A", "B"):
        item = decisions[scenario]
        gain = f"{100.0 * item['g']:+.2f}%"
        recovery = "—" if item["recovery"] is None else f"{100.0 * item['recovery']:.1f}%"
        separable = item["separable"] or "—"
        lines.append(
            f"场景 {scenario}：{item['verdict']}。D={100.0 * item['D']:+.2f}%，G={100.0 * item['G']:.2f}%，"
            f"g={gain}，挽回比例 {recovery}，{separable}。"
            f"固定 W=4 {item['mean_w4']:.2f}，固定 W=8 {item['mean_w8']:.2f}，在线 {item['mean_online']:.2f}。"
            f"探测轮占比 {100.0 * probe[scenario]:.2f}%，换宽前按 W=8 服务的正式轮占比 {100.0 * before[scenario]:.2f}%。"
        )
    path.write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n")


def update_index(text):
    readme = RUN.parent / "README.md"
    old = "| `2026-12-09-a` |"
    body = readme.read_text()
    if old not in body:
        return
    line = body.split(old, 1)[1].split("\n", 1)[0]
    if "未跑" not in line and "未完成" not in line:
        return
    replacement = line
    for status in ("未跑", "未完成"):
        replacement = replacement.replace(status, text, 1)
    readme.write_text(body.replace(old + line, old + replacement, 1))


def main():
    errors = []
    head, decisions, cells, online, switches, probes, before = [], {}, {}, {}, {}, {}, {}
    try:
        buckets = kv_buckets()
        head = headline()
        expected = {trial["trial"]: trial for trial in META["trials"]}
        if [row["trial"] for row in head] != [trial["trial"] for trial in META["trials"]]:
            errors.append(f"expected 18 trials, got {[row.get('trial') for row in head]}")
        loaded = []
        for trial in META["trials"]:
            item = load_trial(trial, buckets)
            if item is None:
                errors.append(f"{trial['trial']} is missing a client jsonl or draft slice")
            else:
                loaded.append(item)
        by_trial = {row["trial"]: row for row in head}
        for item in loaded:
            trial = item["trial"]["trial"]
            row = by_trial.get(trial)
            if row is None:
                continue
            row["round_rate"] = rate_of(item["owned"])
            if int(row.get("items", -1)) != int(expected[trial]["items"]):
                errors.append(f"{trial} item count is not {expected[trial]['items']}")
            if row.get("group") == "fixed" and (row.get("w_kind") != ["ordinary"] or row.get("wpair_rows")):
                errors.append(f"{trial} fixed width did not stay ordinary")
            if row.get("group") == "online" and not (
                    row.get("wpair_rows") and any(kind in {"probe_w", "superset"} for kind in row.get("w_kind") or [])):
                errors.append(f"{trial} online width replay is missing")
        if not errors:
            for scenario in ("A", "B"):
                decisions[scenario] = decide(head, scenario)
                scenario_loaded = [item for item in loaded if item["trial"]["scenario"] == scenario]
                numer = denom = probe_n = probe_d = 0
                switches[scenario] = []
                online[scenario] = []
                eligible = [cell for cell in fixed_cells(scenario_loaded, scenario) if cell["eligible"]]
                cells[scenario] = fixed_cells(scenario_loaded, scenario)
                for item in scenario_loaded:
                    if item["trial"]["group"] != "online":
                        continue
                    rows, first = switch_rows(item)
                    got_n, got_d = served_before_switch(item, first)
                    numer += got_n
                    denom += got_d
                    probe_d += len(item["owned"])
                    probe_n += sum(1 for record in item["owned"] if record.get("w_kind") != "ordinary")
                    switches[scenario].append({
                        "trial": item["trial"]["trial"],
                        "cells": rows,
                        "pairs": pair_view(item["pairs"]),
                        "probe_share": probe_share(item["owned"]),
                    })
                    online[scenario].extend(online_cells(item, eligible))
                probes[scenario] = None if probe_d == 0 else probe_n / probe_d
                before[scenario] = None if denom == 0 else numer / denom
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError, TypeError, ValueError, ZeroDivisionError) as exc:
        errors.append(str(exc))
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft or "need_prefit" in draft:
        errors.append("formal log contains a prefit, a refill request, or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    copied = RAW / "sync" / "reused-fit.sha256"
    if copied.is_file() and copied.read_text().split()[0] != FIT_SHA:
        errors.append("reused fit digest differs")
    passed = not errors and len(decisions) == 2
    payload = {
        "decisions": decisions, "cells": cells, "online_cells": online,
        "switches": switches, "probe_share": probes, "served_w8_before_switch": before,
        "passed": passed, "errors": errors,
    }
    RAW.mkdir(exist_ok=True)
    (RAW / "tables.json").write_text(json.dumps(payload, indent=2) + "\n")
    summary = {"run_id": META["run_id"], "passed": passed, "trials": head, "decisions": decisions,
               "probe_share": probes, "served_w8_before_switch": before}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(head)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if passed:
        write_results(head, decisions, probes, before)
        phrases = []
        for scenario in ("A", "B"):
            item = decisions[scenario]
            extra = f"，{item['separable']}" if item["separable"] else ""
            phrases.append(f"场景 {scenario}：{item['verdict']}{extra}")
        update_index("跑完。" + "；".join(phrases))
    else:
        update_index("未完成")
    if not passed:
        raise SystemExit("offline table did not pass: " + "; ".join(errors))


if __name__ == "__main__":
    main()
