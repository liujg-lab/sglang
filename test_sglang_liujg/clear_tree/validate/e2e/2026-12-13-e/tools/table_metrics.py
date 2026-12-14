#!/usr/bin/env python3
"""Per-block gamma and width-paired-gain comparison. Formal rounds are selected by request id."""
import hashlib
import json
import math
import re
import sys
import types
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
REPO = RUN.parents[4]
PIN_LINE = "[CLEAR] continuation gain ratio pinned at 1.0"
W_PGC_LINE = "[CLEAR] width-wise paired gain calibration (winning K)"
CALIBRATE_LAMBDA = 3.0
TOP1_KEYS = ("top1_ema_p", "top1_ema_samples", "top1_ema_trace")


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


def kv_buckets():
    path = RAW / "00" / "clear_tree_fit.json"
    receipt = (RAW / "00" / "clear_tree_fit.json.sha256").read_text().split()[0]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != receipt:
        raise RuntimeError(f"saved prefit sha is {digest}, receipt says {receipt}")
    header = json.loads(path.read_text())["header"]
    return [int(item) for item in header["buckets"]]


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def finite_gain(value):
    return type(value) in (int, float) and math.isfinite(float(value))


def carries_top1(record):
    return any(key in record for key in TOP1_KEYS)


def carries_wpgc(record):
    return "w_pgc" in record or "w_pgc_committed" in record


def decision_gamma(actual, predicted):
    return min(1.0, (float(actual) + CALIBRATE_LAMBDA) / (float(predicted) + CALIBRATE_LAMBDA))


def _snapshot_ok(value):
    return (
        isinstance(value, list) and len(value) == 3
        and type(value[0]) in (int, float) and math.isfinite(float(value[0]))
        and type(value[1]) in (int, float) and math.isfinite(float(value[1]))
        and type(value[2]) is int and value[2] >= 0
    )


def _observation_ok(row):
    if not isinstance(row, list) or len(row) != 6:
        return False
    rid, depth, winner, bound, delta, ratio = row
    if not isinstance(rid, str) or not rid or type(depth) is not int or type(winner) is not int:
        return False
    if any(type(item) not in (int, float) or not math.isfinite(float(item)) for item in (bound, delta, ratio)):
        return False
    return 0 < float(ratio) <= 1


def samples_advanced(by_width):
    """Each width has its own counter. A later width may still be near zero."""
    if not by_width:
        return False
    advanced = False
    for samples in by_width.values():
        if any(later < earlier for earlier, later in zip(samples, samples[1:])):
            return False
        if len(samples) >= 2 and samples[-1] > samples[0]:
            advanced = True
    return advanced


def seed_only_uncommitted(record):
    """A depth-1 tree is only the seed, so W-PGC has no grown layer to commit."""
    return (
        record.get("tree_depth") == 1
        and record.get("w_pgc_committed") is False
        and "w_pgc" not in record
    )


def committed_wpgc(record, expect_width):
    """Return ((samples, gamma), None) or (None, reason)."""
    if record.get("w_pgc_committed") is not True:
        return None, "not committed"
    body = record.get("w_pgc")
    if not isinstance(body, dict):
        return None, "missing body"
    if body.get("width") != expect_width:
        return None, f"width {body.get('width')} expected {expect_width}"
    before, after = body.get("before"), body.get("after")
    if not _snapshot_ok(before) or not _snapshot_ok(after):
        return None, "snapshot"
    rows = body.get("observations")
    if not isinstance(rows, list) or not rows or any(not _observation_ok(row) for row in rows):
        return None, "observations"
    return (int(after[2]), decision_gamma(after[0], after[1])), None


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


def client_paths(directory):
    return [path for path in directory.glob("client.*.jsonl") if ".rescored." not in path.name]


def round_log(directory):
    sliced = directory / "draft-slice.log"
    if sliced.is_file():
        return sliced
    full = directory / "draft.log"
    return full if full.is_file() else None


def load_trial(trial):
    directory = RAW / trial["trial"]
    paths = client_paths(directory)
    log = round_log(directory)
    full = directory / "draft.log"
    if len(paths) != 1 or log is None or not full.is_file():
        return None
    clients = load_jsonl(paths[0])
    text = log.read_text(encoding="utf-8", errors="replace")
    ids = formal_ids(clients)
    owned = []
    for record in load_rounds(text):
        if classify(record, ids) != "formal" or record.get("excluded") or record.get("prefit") is not None:
            continue
        owned.append(record)
    return {
        "trial": trial,
        "owned": owned,
        "pairs": load_pairs(text),
        "full": full.read_text(encoding="utf-8", errors="replace"),
    }


def mean(values):
    return sum(values) / len(values)


def metric_name(concurrency):
    return "decode_tok_s" if int(concurrency) == 1 else "output_tok_s"


def metric_label(concurrency):
    return "Decode tok/s" if int(concurrency) == 1 else "Output tok/s (wall)"


def headline():
    rows = []
    for trial in META["trials"]:
        path = RAW / trial["trial"] / "metrics.json"
        if not path.is_file():
            continue
        item = json.loads(path.read_text())
        item["block"] = trial["block"]
        item["dataset"] = trial["dataset"]
        item["concurrency"] = trial["concurrency"]
        item["items"] = trial["items"]
        item["group"] = trial["group"]
        item["label"] = trial["label"]
        rows.append(item)
    return rows


def block_reports(head):
    grouped = {}
    for row in head:
        grouped.setdefault(int(row["block"]), []).append(row)
    reports = []
    for number, rows in sorted(grouped.items()):
        concurrency = int(rows[0]["concurrency"])
        name = metric_name(concurrency)
        default = [row[name] for row in rows if row["group"] == "default"]
        wpgc = [row[name] for row in rows if row["group"] == "wpgc"]
        mean_default, mean_wpgc = mean(default), mean(wpgc)
        if mean_wpgc == mean_default:
            sign = 0
        else:
            sign = 1 if mean_wpgc > mean_default else -1
        reports.append({
            "block": number,
            "dataset": rows[0]["dataset"],
            "concurrency": concurrency,
            "metric": name,
            "mean_default": mean_default,
            "mean_wpgc": mean_wpgc,
            "relative": (mean_wpgc - mean_default) / mean_default,
            "sign": sign,
        })
    return reports


def direction_summary(reports):
    pairs = {}
    for report in reports:
        key = (report["dataset"], report["concurrency"])
        pairs.setdefault(key, []).append(report)
    lines = []
    agreed = True
    for key, items in pairs.items():
        dataset, concurrency = key
        signs = [item["sign"] for item in items]
        same = signs[0] != 0 and all(sign == signs[0] for sign in signs)
        if same:
            way = "宽度配对校正 更高" if signs[0] > 0 else "宽度配对校正 更低"
            text = f"{dataset} 并发 {concurrency} 两块同向，{way}"
        elif any(sign == 0 for sign in signs):
            text = f"{dataset} 并发 {concurrency} 有一块均值为零差"
            agreed = False
        else:
            text = f"{dataset} 并发 {concurrency} 两块方向不一致"
            agreed = False
        lines.append(text)
    return lines, agreed


def check_loaded(item):
    trial = item["trial"]
    errors = []
    owned = item["owned"]
    if not owned:
        return [f"{trial['trial']} has no formal rounds"]
    gains = []
    wpgc_by = {}
    windowed = []
    for record in owned:
        seq = record.get("rpc_seq")
        estimator = record.get("policy_estimator")
        if trial["group"] == "wpgc" and estimator in ("w_pgc", "mixed"):
            if record.get("gain_ratio") is not None:
                errors.append(f"{trial['trial']} round {seq} still has a gain_ratio")
            if carries_top1(record):
                errors.append(f"{trial['trial']} round {seq} carries top1 EMA")
            if estimator == "w_pgc":
                if seed_only_uncommitted(record):
                    pass
                else:
                    batch = record.get("b")
                    if type(batch) is not int or batch < 1:
                        errors.append(f"{trial['trial']} round {seq} batch is not a positive integer")
                    else:
                        parsed, reason = committed_wpgc(record, 8 if batch == 1 else 4)
                        if parsed is None:
                            errors.append(f"{trial['trial']} round {seq} w_pgc {reason}")
                        else:
                            wpgc_by.setdefault(8 if batch == 1 else 4, []).append(parsed[0])
            elif carries_wpgc(record):
                errors.append(f"{trial['trial']} round {seq} mixed round carries w_pgc")
        elif trial["group"] == "wpgc":
            if estimator != "none":
                errors.append(f"{trial['trial']} round {seq} policy_estimator {estimator} is outside the W-PGC run")
            if not finite_gain(record.get("gain_ratio")):
                errors.append(f"{trial['trial']} round {seq} has no gain_ratio")
            if carries_top1(record) or carries_wpgc(record):
                errors.append(f"{trial['trial']} round {seq} non-w_pgc round carries learning data")
        else:
            if estimator not in ("gamma", "none"):
                errors.append(f"{trial['trial']} round {seq} policy_estimator {estimator}")
            if carries_top1(record) or carries_wpgc(record):
                errors.append(f"{trial['trial']} round {seq} recorded width paired gain or top1 EMA")
            ratio = record.get("gain_ratio")
            if not finite_gain(ratio):
                errors.append(f"{trial['trial']} round {seq} has no gain_ratio")
                continue
            if estimator == "gamma":
                gains.append(float(ratio))
        if record.get("w_kind") is None:
            continue
        batch = record.get("b")
        expect = 8 if batch == 1 else 4
        if record.get("w_kind") != "ordinary" or record.get("w") != expect:
            errors.append(
                f"{trial['trial']} round {record.get('rpc_seq')} width {record.get('w')} "
                f"w_kind {record.get('w_kind')} b={batch}"
            )
        windowed.append(record)
    if not windowed:
        errors.append(f"{trial['trial']} grew no window")
    if item["pairs"]:
        errors.append(f"{trial['trial']} recorded d_wpair")
    pins = item["full"].count(PIN_LINE)
    pinit = len(re.findall(r"top1 EMA p_init=", item["full"]))
    calibrations = item["full"].count(W_PGC_LINE)
    if pins != 0:
        errors.append(f"{trial['trial']} pin count is {pins}")
    if pinit != 0:
        errors.append(f"{trial['trial']} top1 EMA init count is {pinit}")
    traces = sum(1 for record in load_rounds(item["full"]) if "top1_ema_trace" in record)
    if traces != 0:
        errors.append(f"{trial['trial']} EMA trace count is {traces}")
    if trial["group"] == "wpgc":
        if calibrations != 1:
            errors.append(f"{trial['trial']} width paired gain line count is {calibrations}")
        if not samples_advanced(wpgc_by):
            errors.append(f"{trial['trial']} width paired gain samples did not advance within a width")
    else:
        if calibrations != 0:
            errors.append(f"{trial['trial']} default draft logged width paired gain")
        if not any(ratio < 1.0 for ratio in gains):
            errors.append(f"{trial['trial']} default gain never went below 1")
    modes = {}
    for record in windowed:
        mode = str(record.get("k_mode"))
        modes[mode] = modes.get(mode, 0) + 1
    value = modes.get("value", 0)
    if windowed and value <= len(windowed) - value:
        errors.append(f"{trial['trial']} k_mode is not mostly value: {modes}")
    return errors


def sample_cell(row, end):
    by = row.get("wpgc_n_by_width")
    if isinstance(by, dict) and by:
        parts = []
        for width in sorted(by, key=lambda item: int(item)):
            item = by[width]
            if isinstance(item, dict) and item.get(end) is not None:
                parts.append(f"{width}:{item[end]}")
        if parts:
            return " ".join(parts)
    return "—"


def write_results(head, reports, lines):
    path = RUN / "run.md"
    text = path.read_text()
    if "\n## 结果\n" in text:
        text = text.split("\n## 结果\n", 1)[0].rstrip() + "\n"
    table = [
        "",
        "## 结果",
        "",
        "| 轮次 | 数据集 | 块 | 并发 | 组 | Decode tok/s | Output tok/s (wall) | gain 最小 | γ 首 | γ 末 | 样本首 | 样本末 | 计入轮 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_trial = {row["trial"]: row for row in head}
    for trial in META["trials"]:
        row = by_trial.get(trial["trial"])
        if row is None:
            continue
        gain = "—" if row.get("gain_min") is None else f"{row['gain_min']:.3f}"
        g_first = "—" if row.get("wpgc_gamma_first") is None else f"{row['wpgc_gamma_first']:.3f}"
        g_last = "—" if row.get("wpgc_gamma_last") is None else f"{row['wpgc_gamma_last']:.3f}"
        n_first = sample_cell(row, "first")
        n_last = sample_cell(row, "last")
        table.append(
            f"| {row['trial']} | {row['dataset']} | {row['block']} | {row['concurrency']} | {row['label']} | "
            f"{row['decode_tok_s']:.2f} | {row['output_tok_s']:.2f} | {gain} | "
            f"{g_first} | {g_last} | {n_first} | {n_last} | {row['measured_rounds']} |"
        )
    table.extend(["", "| 块 | 数据集 | 并发 | 指标 | 两次 A 均值 | 两次 B 均值 | B 相对 A |",
                  "|---:|---|---:|---|---:|---:|---:|"])
    for report in reports:
        table.append(
            f"| {report['block']} | {report['dataset']} | {report['concurrency']} | "
            f"{metric_label(report['concurrency'])} | {report['mean_default']:.2f} | "
            f"{report['mean_wpgc']:.2f} | {100.0 * report['relative']:+.2f}% |"
        )
    table.extend(["", "同一数据集、同一并发的两个块："])
    table.extend(f"- {line}。" for line in lines)
    path.write_text(text.rstrip() + "\n" + "\n".join(table) + "\n")


def update_index(text):
    readme = RUN.parent / "README.md"
    old = "| `2026-12-13-e` |"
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
    head, reports, lines = [], [], []
    try:
        kv_buckets()
        head = headline()
        if [row["trial"] for row in head] != [trial["trial"] for trial in META["trials"]]:
            errors.append(f"expected {len(META['trials'])} trials, got {[row.get('trial') for row in head]}")
        for trial in META["trials"]:
            item = load_trial(trial)
            if item is None:
                errors.append(f"{trial['trial']} is missing a client jsonl or draft log")
                continue
            errors.extend(check_loaded(item))
        if not errors and len(head) == len(META["trials"]):
            reports = block_reports(head)
            lines, _agreed = direction_summary(reports)
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError, TypeError, ValueError, ZeroDivisionError) as exc:
        errors.append(str(exc))
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft or "need_prefit" in draft:
        errors.append("formal log contains a prefit, a refill request, or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    passed = not errors and len(reports) == 4
    payload = {"blocks": reports, "directions": lines, "passed": passed, "errors": errors}
    RAW.mkdir(exist_ok=True)
    (RAW / "tables.json").write_text(json.dumps(payload, indent=2) + "\n")
    summary = {"run_id": META["run_id"], "passed": passed, "trials": head, "blocks": reports, "directions": lines}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(head)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if passed:
        write_results(head, reports, lines)
        update_index("跑完。" + "；".join(lines))
    else:
        update_index("未完成")
    if not passed:
        raise SystemExit("offline table did not pass: " + "; ".join(errors))


if __name__ == "__main__":
    main()
