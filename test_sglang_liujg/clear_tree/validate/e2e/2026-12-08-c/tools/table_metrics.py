#!/usr/bin/env python3
"""Per-cell decode rates for the from-W=16 rerun. Formal rounds are selected by request id."""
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


PRIOR = RUN.parent / "2026-12-07-b" / "raw"
FIT = RAW / "sync" / "clear_tree_fit.json"
FIT_SHA = "80f84c73cf22dfbfbcdd048545ee75c4d76ca9c32c062f4344cecb412b515243"
MIN_ROUNDS = 100
THIS_FIXED = {(1, 8): "02", (1, 16): "03", (4, 4): "05", (4, 8): "06", (4, 16): "07"}
PRIOR_FIXED = {
    (1, 8): ("03", "09"), (1, 16): ("04", "08"),
    (4, 4): ("13", "21"), (4, 8): ("14", "20"), (4, 16): ("15", "19"),
}
ONLINE = {1: "01", 4: "04"}
BEST = {
    (1, 1, 256): 8, (1, 1, 512): 8, (1, 1, 1024): 8,
    (4, 1, 512): 16, (4, 1, 1024): 16, (4, 2, 256): 16,
    (4, 2, 512): 8, (4, 2, 1024): 4,
}
CANNOT = "无法用同场数据算出"


def load_directory(directory):
    paths = list(directory.glob("client.*.jsonl"))
    if len(paths) != 1 or not (directory / "draft.log").is_file():
        return None
    clients = load_jsonl(paths[0])
    text = (directory / "draft.log").read_text(encoding="utf-8", errors="replace")
    ids = formal_ids(clients)
    owned = []
    for record in load_rounds(text):
        if classify(record, ids) != "formal" or record.get("excluded") or record.get("prefit") is not None:
            continue
        owned.append(record)
    return {"owned": owned, "pairs": load_pairs(text)}


def cell_of(record, buckets):
    batch, max_ell = record.get("b"), record.get("max_ell")
    if type(batch) is not int or type(max_ell) is not int:
        return None
    bucket = batch_bucket(batch)
    if bucket not in (1, 2):
        return None
    kv = width_kv_bucket(max_ell, buckets)
    if type(kv) is not int or kv < 0:
        return None
    return bucket, kv


def group_cells(loaded, buckets):
    grouped = {}
    if loaded is None:
        return grouped
    for record in loaded["owned"]:
        cell = cell_of(record, buckets)
        if cell is not None:
            grouped.setdefault(cell, []).append(record)
    return grouped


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


def last_targets(loaded):
    found = {}
    if loaded is None:
        return found
    for record in loaded["pairs"]:
        if record.get("target") is None:
            continue
        key = (record.get("bucket"), record.get("kv_bucket"))
        found[key] = int(record["target"])
    return found


def fit_buckets():
    digest = hashlib.sha256(FIT.read_bytes()).hexdigest()
    if digest != FIT_SHA:
        raise RuntimeError(f"session fit sha is {digest}")
    header = json.loads(FIT.read_text())["header"]
    return [int(item) for item in header["buckets"]]


def width_row(concurrency, width, buckets):
    trial = THIS_FIXED[(concurrency, width)]
    current = group_cells(load_directory(RAW / trial), buckets)
    priors = [group_cells(load_directory(PRIOR / name), buckets) for name in PRIOR_FIXED[(concurrency, width)]]
    cells = set(current)
    for grouped in priors:
        cells.update(grouped)
    rows = []
    for bucket, kv in sorted(cells):
        fresh = current.get((bucket, kv), [])
        old = [grouped.get((bucket, kv), []) for grouped in priors]
        counts = [len(fresh), len(old[0]), len(old[1])]
        rates = [rate_of(fresh), rate_of(old[0]), rate_of(old[1])]
        merged = rate_of(old[0] + old[1])
        gap = change = None
        if rates[1] and rates[2] and rates[1] > 0 and rates[2] > 0:
            gap = abs(rates[1] / rates[2] - 1.0)
        if rates[0] and merged and rates[0] > 0 and merged > 0:
            change = abs(rates[0] / merged - 1.0)
        short = counts[0] < MIN_ROUNDS or counts[1] < MIN_ROUNDS or counts[2] < MIN_ROUNDS
        if short:
            status = "样本不足"
        elif None in (rates[0], rates[1], rates[2], merged, gap, change):
            status = "无速率"
        elif change < gap:
            status = "通过"
        else:
            status = "不通过"
        rows.append({
            "concurrency": concurrency, "bucket": bucket, "kv_bucket": kv, "width": width,
            "trial": trial, "prior_trials": list(PRIOR_FIXED[(concurrency, width)]),
            "n": counts, "rate": rates[0], "prior_rates": rates[1:], "merged": merged,
            "gap": gap, "change": change, "status": status,
        })
    return rows


def loss_rows(comparisons, buckets):
    by_key = {(row["concurrency"], row["bucket"], row["kv_bucket"], row["width"]): row for row in comparisons}
    found = []
    for concurrency, trial in ONLINE.items():
        targets = last_targets(load_directory(RAW / trial))
        cells = set(targets)
        cells.update((row["bucket"], row["kv_bucket"]) for row in comparisons if row["concurrency"] == concurrency)
        for bucket, kv in sorted(cells):
            chosen = targets.get((bucket, kv))
            best = BEST.get((concurrency, bucket, kv))
            item = {
                "concurrency": concurrency, "bucket": bucket, "kv_bucket": kv,
                "chosen": chosen, "best": best, "loss": None, "source": None, "status": CANNOT,
            }
            if chosen is None:
                item["status"] = "—"
                found.append(item)
                continue
            if best is None:
                found.append(item)
                continue
            needed = {int(chosen), int(best)}
            rows = [by_key.get((concurrency, bucket, kv, width)) for width in needed]
            if any(row is None for row in rows):
                found.append(item)
                continue
            if any(row["status"] not in ("通过", "不通过") for row in rows):
                found.append(item)
                continue
            if all(row["status"] == "通过" for row in rows):
                rates = {row["width"]: row["merged"] for row in rows}
                source = "原场合并"
            else:
                rates = {row["width"]: row["rate"] for row in rows}
                source = "本场"
            if rates[best] is None or rates[best] <= 0 or rates.get(chosen) is None:
                found.append(item)
                continue
            item.update(loss=1.0 - rates[chosen] / rates[best], source=source, status=source)
            found.append(item)
    return found


def headline():
    rows = []
    for row in META["trials"]:
        path = RAW / row["trial"] / "metrics.json"
        item = json.loads(path.read_text())
        item["items"] = row["items"]
        rows.append(item)
    return rows


def write_results(head, losses):
    path = RUN / "run.md"
    text = path.read_text()
    if "\n## 结果\n" in text:
        text = text.split("\n## 结果\n", 1)[0].rstrip() + "\n"
    lines = ["", "## 结果", "",
             "七格都跑完。主指标只作参考，不参与合用判断。损失是 `1 - T_所选 / T_最优`。",
             "",
             "| 轮次 | 并发 | 组 | INIT_W | Decode tok/s | Output tok/s (wall) | 计入轮 |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for row in head:
        lines.append(
            f"| {row['trial']} | {row['concurrency']} | {row['label']} | {row['init_w']} | "
            f"{row['decode_tok_s']:.2f} | {row['output_tok_s']:.2f} | {row['measured_rounds']} |"
        )
    lines.extend(["",
                  "| 并发 | 批档 | KV 档 | 收敛 | 最优 | 来源 | 损失 |",
                  "|---:|---:|---:|---|---|---|---|"])
    for row in losses:
        chosen = "—" if row["chosen"] is None else str(row["chosen"])
        best = "—" if row["best"] is None else str(row["best"])
        if row["loss"] is None:
            loss = row["status"]
        else:
            loss = f"{100.0 * row['loss']:.2f}%"
        lines.append(
            f"| {row['concurrency']} | {row['bucket']} | {row['kv_bucket']} | {chosen} | {best} | "
            f"{row['source'] or row['status']} | {loss} |"
        )
    lines.append("")
    path.write_text(text + "\n".join(lines))


def main():
    errors = []
    try:
        buckets = fit_buckets()
        head = headline()
        if len(head) != 7 or any(int(row.get("items", 0)) != 100 for row in META["trials"]):
            errors.append("expected seven trials of 100 requests")
        comparisons = []
        for concurrency, width in sorted(THIS_FIXED):
            comparisons.extend(width_row(concurrency, width, buckets))
        losses = loss_rows(comparisons, buckets)
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        errors.append(str(exc))
        head, comparisons, losses = [], [], []
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft:
        errors.append("formal log contains a prefit or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    passed = not errors
    payload = {"comparisons": comparisons, "losses": losses, "passed": passed, "errors": errors}
    (RAW / "tables.json").write_text(json.dumps(payload, indent=2) + "\n")
    summary = {"run_id": META["run_id"], "passed": passed, "trials": head, "losses": losses}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(head)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if passed:
        write_results(head, losses)
        readme = RUN.parent / "README.md"
        text = readme.read_text()
        old = "| `2026-12-08-c` |"
        if old in text and "未跑" in text.split(old, 1)[1].split("\n", 1)[0]:
            line = text.split(old, 1)[1].split("\n", 1)[0]
            readme.write_text(text.replace(old + line, old + line.replace("未跑", "通过"), 1))
    if not passed:
        raise SystemExit("offline table did not pass: " + "; ".join(errors))


if __name__ == "__main__":
    main()

