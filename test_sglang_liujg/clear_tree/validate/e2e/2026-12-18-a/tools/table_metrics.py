#!/usr/bin/env python3
"""Per-block gamma and width-child-scored paired gain comparison. Formal rounds are selected by request id."""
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
W_CPG_LINE = "[CLEAR] width-wise child-scored paired gain (winning K)"
W_PGC_LINE = "[CLEAR] width-wise paired gain calibration (winning K)"
TRACE_ROUNDS = 200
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


def carries_wcpg(record):
    return "w_cpg" in record or "w_cpg_committed" in record


def _gamma_ok(value):
    return type(value) in (int, float) and math.isfinite(float(value)) and 0 < float(value) <= 1


def _same_gamma(left, right):
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)


def _snapshot_ok(value):
    """[gamma, A, U, n]. Gamma is the solved value, not (A+3)/(U+3)."""
    return (
        isinstance(value, list) and len(value) == 4
        and _gamma_ok(value[0])
        and type(value[1]) in (int, float) and math.isfinite(float(value[1]))
        and type(value[2]) in (int, float) and math.isfinite(float(value[2]))
        and type(value[3]) is int and value[3] >= 0
    )


def _observation_ok(row, decision):
    if not isinstance(row, list) or len(row) != 8:
        return False
    rid, depth, winner, bound, predicted, delta, ratio, n_pairs = row
    if not isinstance(rid, str) or not rid or type(depth) is not int or depth < 2:
        return False
    if type(winner) is not int or winner < 1 or type(n_pairs) is not int or n_pairs < 0:
        return False
    if any(type(item) not in (int, float) or not math.isfinite(float(item))
           for item in (bound, predicted, delta, ratio)):
        return False
    return _gamma_ok(ratio) and _same_gamma(ratio, decision)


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
    """A depth-1 tree is only the seed, so W-CPG has no grown layer to commit."""
    return (
        record.get("tree_depth") == 1
        and record.get("w_cpg_committed") is False
        and "w_cpg" not in record
        and not carries_wpgc(record)
    )


def opening_widths(records):
    """First committed snapshot of each width in the trial slice, warmup included."""
    seen = {}
    for record in records:
        if record.get("w_cpg_committed") is not True:
            continue
        body = record.get("w_cpg")
        if not isinstance(body, dict):
            continue
        width = body.get("width")
        if width not in seen:
            seen[width] = body.get("before")
    return seen


def fresh_width(before):
    return (
        _same_gamma(before[0], 1.0)
        and float(before[1]) == 0.0
        and float(before[2]) == 0.0
        and int(before[3]) == 0
    )


def _pair_ok(item):
    return (
        isinstance(item, list) and len(item) == 2
        and all(type(value) in (int, float) and math.isfinite(float(value)) for value in item)
    )


def pairs_aligned(body, observations):
    """Each observation has one [[a, b], ...] row whose length is its pair count."""
    pairs = body.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != len(observations):
        return False
    for pair_rows, obs in zip(pairs, observations):
        count = obs[-1]
        if type(count) is not int or not isinstance(pair_rows, list) or len(pair_rows) != count:
            return False
        if any(not _pair_ok(item) for item in pair_rows):
            return False
    return True


def committed_indexes(records):
    """0-based index of each committed round in log order. Uncommitted rounds are absent."""
    found = {}
    seen = 0
    for record in records:
        if record.get("w_cpg_committed") is not True or not isinstance(record.get("w_cpg"), dict):
            continue
        found[id(record)] = seen
        seen += 1
    return found, seen


def trace_cutoff(records):
    """First 200 committed rounds carry pairs; every later committed round does not."""
    indexes, seen = committed_indexes(records)
    errors = []
    if seen <= TRACE_ROUNDS:
        errors.append(f"committed rounds {seen} did not exceed {TRACE_ROUNDS}")
    traced = plain = 0
    for record in records:
        if record.get("w_cpg_committed") is True and not isinstance(record.get("w_cpg"), dict):
            errors.append(f"round {record.get('rpc_seq')} committed without a w_cpg body")
            continue
        index = indexes.get(id(record))
        if index is None:
            continue
        body = record["w_cpg"]
        rows = body.get("observations")
        if index < TRACE_ROUNDS:
            if not isinstance(rows, list) or not pairs_aligned(body, rows):
                errors.append(f"round {record.get('rpc_seq')} missing aligned trace pairs")
            else:
                traced += 1
        elif "pairs" in body:
            errors.append(f"round {record.get('rpc_seq')} trace pairs present after cutoff")
        else:
            plain += 1
    if traced != TRACE_ROUNDS:
        errors.append(f"traced commits {traced} != {TRACE_ROUNDS}")
    return traced, plain, errors


def committed_wcpg(record, expect_width, expect_pairs):
    """Return ((samples, gamma, failed, before), None) or (None, reason)."""
    if record.get("w_cpg_committed") is not True:
        return None, "not committed"
    if carries_wpgc(record):
        return None, "carries w_pgc"
    body = record.get("w_cpg")
    if not isinstance(body, dict):
        return None, "missing body"
    if body.get("width") != expect_width:
        return None, f"width {body.get('width')} expected {expect_width}"
    before, after = body.get("before"), body.get("after")
    if not _snapshot_ok(before) or not _snapshot_ok(after):
        return None, "snapshot"
    failed = body.get("solve_failed", False)
    if failed is not False and failed is not True:
        return None, "solve_failed"
    if failed and not _same_gamma(after[0], before[0]):
        return None, "solve_failed changed gamma"
    rows = body.get("observations")
    if not isinstance(rows, list) or not rows or any(not _observation_ok(row, before[0]) for row in rows):
        return None, "observations"
    if expect_pairs:
        if not pairs_aligned(body, rows):
            return None, "trace pairs"
    elif "pairs" in body:
        return None, "trace pairs present"
    if int(after[3]) != int(before[3]) + len(rows):
        return None, "sample count"
    return (int(after[3]), float(after[0]), bool(failed), before), None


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
    records = load_rounds(text)
    ids = formal_ids(clients)
    owned = []
    for record in records:
        if classify(record, ids) != "formal" or record.get("excluded") or record.get("prefit") is not None:
            continue
        owned.append(record)
    return {
        "trial": trial,
        "owned": owned,
        "slice_rounds": records,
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
        wcpg = [row[name] for row in rows if row["group"] == "wcpg"]
        mean_default, mean_wcpg = mean(default), mean(wcpg)
        if mean_wcpg == mean_default:
            sign = 0
        else:
            sign = 1 if mean_wcpg > mean_default else -1
        reports.append({
            "block": number,
            "dataset": rows[0]["dataset"],
            "concurrency": concurrency,
            "metric": name,
            "mean_default": mean_default,
            "mean_wcpg": mean_wcpg,
            "relative": (mean_wcpg - mean_default) / mean_default,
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
            way = "后继分数配对 更高" if signs[0] > 0 else "后继分数配对 更低"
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
    wcpg_by = {}
    windowed = []
    indexes, _seen = committed_indexes(item.get("slice_rounds") or [])
    for record in owned:
        seq = record.get("rpc_seq")
        estimator = record.get("policy_estimator")
        if trial["group"] == "wcpg" and estimator in ("w_cpg", "mixed"):
            if record.get("gain_ratio") is not None:
                errors.append(f"{trial['trial']} round {seq} still has a gain_ratio")
            if carries_top1(record) or carries_wpgc(record):
                errors.append(f"{trial['trial']} round {seq} carries top1 EMA or w_pgc")
            if estimator == "w_cpg":
                if seed_only_uncommitted(record):
                    pass
                else:
                    batch = record.get("b")
                    if type(batch) is not int or batch < 1:
                        errors.append(f"{trial['trial']} round {seq} batch is not a positive integer")
                    else:
                        width = 8 if batch == 1 else 4
                        expect_pairs = indexes.get(id(record), TRACE_ROUNDS) < TRACE_ROUNDS
                        parsed, reason = committed_wcpg(record, width, expect_pairs)
                        if parsed is None:
                            errors.append(f"{trial['trial']} round {seq} w_cpg {reason}")
                        else:
                            samples, _gamma, _failed, _before = parsed
                            wcpg_by.setdefault(width, []).append(samples)
            elif carries_wcpg(record):
                errors.append(f"{trial['trial']} round {seq} mixed round carries w_cpg")
        elif trial["group"] == "wcpg":
            if estimator != "none":
                errors.append(f"{trial['trial']} round {seq} policy_estimator {estimator} is outside the W-CPG run")
            if not finite_gain(record.get("gain_ratio")):
                errors.append(f"{trial['trial']} round {seq} has no gain_ratio")
            if carries_top1(record) or carries_wpgc(record) or carries_wcpg(record):
                errors.append(f"{trial['trial']} round {seq} non-w_cpg round carries learning data")
        else:
            if estimator not in ("gamma", "none"):
                errors.append(f"{trial['trial']} round {seq} policy_estimator {estimator}")
            if carries_top1(record) or carries_wpgc(record) or carries_wcpg(record):
                errors.append(f"{trial['trial']} round {seq} recorded paired gain or top1 EMA")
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
    calibrations = item["full"].count(W_CPG_LINE)
    paired = item["full"].count(W_PGC_LINE)
    if pins != 0:
        errors.append(f"{trial['trial']} pin count is {pins}")
    if pinit != 0:
        errors.append(f"{trial['trial']} top1 EMA init count is {pinit}")
    if paired != 0:
        errors.append(f"{trial['trial']} width paired gain line count is {paired}")
    traces = sum(1 for record in load_rounds(item["full"]) if "top1_ema_trace" in record)
    if traces != 0:
        errors.append(f"{trial['trial']} EMA trace count is {traces}")
    if trial["group"] == "wcpg":
        if calibrations != 1:
            errors.append(f"{trial['trial']} width child-scored paired gain line count is {calibrations}")
        opened = opening_widths(item.get("slice_rounds") or [])
        if not opened:
            errors.append(f"{trial['trial']} has no committed width")
        for width, before in opened.items():
            if not fresh_width(before):
                errors.append(f"{trial['trial']} width {width} did not start at gamma 1")
        if not samples_advanced(wcpg_by):
            errors.append(f"{trial['trial']} width child-scored paired gain samples did not advance within a width")
        _traced, _plain, trace_errs = trace_cutoff(item.get("slice_rounds") or [])
        errors.extend(f"{trial['trial']} {err}" for err in trace_errs)
    else:
        if calibrations != 0:
            errors.append(f"{trial['trial']} default draft logged width child-scored paired gain")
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
    by = row.get("wcpg_n_by_width")
    if isinstance(by, dict) and by:
        parts = []
        for width in sorted(by, key=lambda item: int(item)):
            item = by[width]
            if isinstance(item, dict) and item.get(end) is not None:
                parts.append(f"{width}:{item[end]}")
        if parts:
            return " ".join(parts)
    return "—"


def write_results(head):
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
        g_first = "—" if row.get("wcpg_gamma_first") is None else f"{row['wcpg_gamma_first']:.3f}"
        g_last = "—" if row.get("wcpg_gamma_last") is None else f"{row['wcpg_gamma_last']:.3f}"
        n_first = sample_cell(row, "first")
        n_last = sample_cell(row, "last")
        table.append(
            f"| {row['trial']} | {row['dataset']} | {row['block']} | {row['concurrency']} | {row['label']} | "
            f"{row['decode_tok_s']:.2f} | {row['output_tok_s']:.2f} | {gain} | "
            f"{g_first} | {g_last} | {n_first} | {n_last} | {row['measured_rounds']} |"
        )
    traced = sum(int(row.get("wcpg_traced_commits") or 0) for row in head)
    plain = sum(int(row.get("wcpg_plain_commits") or 0) for row in head)
    failed = sum(int(row.get("wcpg_solve_failed") or 0) for row in head)
    table.extend([
        "",
        f"带 pairs 的已提交轮：{traced}",
        f"其后无 pairs 的已提交轮：{plain}",
        "",
        f"solve_failed 次数：{failed}",
    ])
    path.write_text(text.rstrip() + "\n" + "\n".join(table) + "\n")


def update_index(text):
    readme = RUN.parent / "README.md"
    old = "| `2026-12-14-e` |"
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


def _legacy_main():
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
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError, TypeError, ValueError, ZeroDivisionError) as exc:
        errors.append(str(exc))
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft or "need_prefit" in draft:
        errors.append("formal log contains a prefit, a refill request, or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    passed = not errors and len(head) == len(META["trials"])
    payload = {"blocks": reports, "directions": lines, "passed": passed, "errors": errors}
    RAW.mkdir(exist_ok=True)
    (RAW / "tables.json").write_text(json.dumps(payload, indent=2) + "\n")
    summary = {"run_id": META["run_id"], "passed": passed, "trials": head, "blocks": reports, "directions": lines}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(head)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if passed:
        write_results(head)
        update_index("跑完。并发 1 一格，前 200 个已提交轮带 pairs")
    else:
        update_index("未完成")
    if not passed:
        raise SystemExit("offline table did not pass: " + "; ".join(errors))


AR = {1: 30.827, 4: 110.381}
ANCHORS = (
    (1, 0, "O", "17-a 的 O（2 次）", 60.18),
    (1, 20, "O", "17-a 的 O（4 次）", 46.64),
    (1, 0, "M", "14-f 主表完整 ClearTree，不经过代理（表 1）", 61.37),
    (4, 0, "O", "17-a 的 O（2 次）", 163.98),
    (4, 20, "O", "17-a 的 O（4 次）", 131.86),
    (4, 0, "M", "14-f 主表完整 ClearTree，不经过代理（表 2）", 166.34),
)


def _load_cell(trial):
    number = trial["trial"]
    rerun = RAW / f"{number}r"
    if (rerun / "metrics.json").is_file() and not (rerun / "void.json").is_file():
        item = json.loads((rerun / "metrics.json").read_text())
        item["source"] = f"{number}r"
        return item
    if (rerun / "void.json").is_file():
        return None
    original = RAW / number
    if (original / "metrics.json").is_file() and not (original / "void.json").is_file():
        item = json.loads((original / "metrics.json").read_text())
        item["source"] = number
        return item
    return None


def _median(values):
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _mean(values):
    return None if not values else sum(values) / len(values)


def _gap(values):
    center = _mean(values)
    if center in (None, 0) or len(values) < 2:
        return None
    return (max(values) - min(values)) / center


def _half(rows, direction, name):
    part = [row for row in rows if row.get("direction") == direction]
    online = [row[name] for row in part if row.get("config") == "O" and _finite(row.get(name))]
    full = [row[name] for row in part if row.get("config") == "M" and _finite(row.get(name))]
    base = _mean(online)
    other = _mean(full)
    if base in (None, 0) or other is None:
        return None
    return other / base - 1


def _finite(value):
    return type(value) in (int, float) and math.isfinite(float(value))


def _pooled(rows, key):
    values = []
    for row in rows:
        for item in row.get(key) or []:
            if _finite(item):
                values.append(float(item))
    return _median(values)


def _width_text(counts, total):
    if not total:
        return ""
    parts = []
    for width, count in sorted(counts.items(), key=lambda item: int(item[0])):
        parts.append(f"{width}（{count / total:.0%}）")
    return "、".join(parts)


def _compare(rows, name):
    online = [row[name] for row in rows if row.get("config") == "O" and _finite(row.get(name))]
    full = [row[name] for row in rows if row.get("config") == "M" and _finite(row.get(name))]
    complete = len(online) == 4 and len(full) == 4
    base, other = _mean(online), _mean(full)
    diff = None if base in (None, 0) or other is None else other / base - 1
    gap = None
    if complete:
        gaps = [item for item in (_gap(online), _gap(full)) if item is not None]
        gap = max(gaps) if gaps else None
    up, down = _half(rows, "升", name), _half(rows, "降", name)
    same = up is not None and down is not None and ((up > 0 and down > 0) or (up < 0 and down < 0))
    if not complete or diff is None or gap is None:
        verdict = "不判"
    elif abs(diff) > gap and same:
        verdict = "分得开"
    else:
        verdict = "分不开"
    return {
        "n_o": len(online),
        "n_m": len(full),
        "complete": complete,
        "t_o": base,
        "t_m": other,
        "d": diff,
        "g": gap,
        "ascending": up,
        "descending": down,
        "verdict": verdict,
    }


def _publish_cell(trial, item):
    if item is None:
        return {
            "trial": trial["trial"],
            "config": trial["config"],
            "concurrency": trial["concurrency"],
            "delta_ms": trial["delta_ms"],
            "direction": trial["direction"],
            "present": False,
        }
    formal = item.get("formal_n") or 0
    probe = (item.get("probe_n") or 0) + (item.get("superset_n") or 0)
    return {
        "trial": item.get("source") or trial["trial"],
        "planned": trial["trial"],
        "config": trial["config"],
        "concurrency": int(trial["concurrency"]),
        "delta_ms": int(trial["delta_ms"]),
        "direction": trial["direction"],
        "present": True,
        "tier": item.get("tier"),
        "verdict": item.get("verdict"),
        "decode_tok_s": item.get("decode_tok_s"),
        "output_tok_s": item.get("output_tok_s"),
        "round_tok_s": item.get("round_tok_s"),
        "accepted_mean": item.get("accepted_mean"),
        "depth_mean": item.get("depth_mean"),
        "k_mean": item.get("k_mean"),
        "cap_ratio": item.get("cap_ratio"),
        "layer_ms": item.get("layer_ms"),
        "hold_median": item.get("hold_median"),
        "q_median": item.get("q_median"),
        "width_text": _width_text(item.get("width_counts") or {}, item.get("width_n") or 0),
        "last_width": item.get("last_width"),
        "switch_count": item.get("switch_count"),
        "probe_share": None if not formal else probe / formal,
        "floor_ready_ratio": item.get("floor_ready_ratio"),
        "measured_rounds": item.get("measured_rounds"),
        "primary": item.get(metric_name(trial["concurrency"])),
        "autoregressive": None if not _finite(item.get(metric_name(trial["concurrency"])))
        else item[metric_name(trial["concurrency"])] / AR[int(trial["concurrency"])],
    }


def _wcpg_rows(source):
    path = RAW / source / "check_wcpg_widths.json"
    if not path.is_file():
        return []
    report = json.loads(path.read_text())
    rows = []
    for width, stats in sorted((report.get("by_width") or {}).items(), key=lambda item: int(item[0])):
        skips = stats.get("skips") or {}
        for kind, counts in sorted((stats.get("by_kind") or {}).items()):
            rows.append({
                "trial": source,
                "kind": kind,
                "width": int(width),
                "rounds": int(counts.get("eligible") or 0) + int(counts.get("skipped") or 0),
                "eligible": counts.get("eligible"),
                "committed": counts.get("committed"),
                "skips": skips,
            })
    return rows


def main():
    RAW.mkdir(exist_ok=True)
    loaded = []
    cells = []
    errors = []
    for trial in META["trials"]:
        item = _load_cell(trial)
        published = _publish_cell(trial, item)
        cells.append(published)
        if item is None:
            errors.append(f"{trial['trial']} missing")
            continue
        item["config"] = trial["config"]
        item["concurrency"] = int(trial["concurrency"])
        item["delta_ms"] = int(trial["delta_ms"])
        item["direction"] = trial["direction"]
        item["planned"] = trial["trial"]
        loaded.append(item)
        if item.get("tier") == "C":
            errors.append(f"{item.get('source')} {item.get('verdict')}")
    groups = {}
    for item in loaded:
        groups.setdefault((item["concurrency"], item["delta_ms"]), []).append(item)
    comparisons = []
    for concurrency, delta in ((1, 0), (1, 20), (4, 0), (4, 20)):
        rows = groups.get((concurrency, delta), [])
        primary = _compare(rows, metric_name(concurrency))
        rounds = _compare(rows, "round_tok_s")
        comparisons.append({
            "concurrency": concurrency,
            "delta_ms": delta,
            "primary": primary,
            "round": {key: rounds[key] for key in ("d", "verdict", "t_o", "t_m")},
        })
    by_delta = {(item["concurrency"], item["delta_ms"]): item for item in comparisons}
    cross = []
    for concurrency in (1, 4):
        low = by_delta[(concurrency, 0)]["primary"]["d"]
        high = by_delta[(concurrency, 20)]["primary"]["d"]
        cross.append({
            "concurrency": concurrency,
            "d20_minus_d0": None if low is None or high is None else high - low,
        })
    effects = []
    for concurrency in (1, 4):
        for config in ("O", "M"):
            base_rows = [row for row in groups.get((concurrency, 0), []) if row["config"] == config]
            fast_rows = [row for row in groups.get((concurrency, 20), []) if row["config"] == config]
            q0, q20 = _pooled(base_rows, "q_ms_values"), _pooled(fast_rows, "q_ms_values")
            h0, h20 = _pooled(base_rows, "hold_ms_values"), _pooled(fast_rows, "hold_ms_values")
            q_diff = None if q0 is None or q20 is None else q20 - q0
            h_diff = None if h0 is None or h20 is None else h20 - h0
            complete = len(base_rows) == 4 and len(fast_rows) == 4
            counted = (
                complete and q_diff is not None and h_diff is not None
                and 18 <= q_diff <= 23 and abs(h_diff) <= 2
            )
            effects.append({
                "concurrency": concurrency,
                "config": config,
                "n0": len(base_rows),
                "n20": len(fast_rows),
                "q0": q0,
                "q20": q20,
                "q_diff": q_diff,
                "h0": h0,
                "h20": h20,
                "h_diff": h_diff,
                "counted": counted,
            })
    widths = []
    switch_rows = []
    wcpg_rows = []
    for concurrency, delta in ((1, 0), (1, 20), (4, 0), (4, 20)):
        chosen = [row for row in groups.get((concurrency, delta), []) if row["config"] == "M"]
        counts = {}
        width_sum = width_n = probe_n = superset_n = formal_n = switch_count = 0
        lasts = []
        for row in chosen:
            for width, count in (row.get("width_counts") or {}).items():
                counts[str(width)] = counts.get(str(width), 0) + int(count)
            width_sum += int(row.get("width_sum") or 0)
            width_n += int(row.get("width_n") or 0)
            probe_n += int(row.get("probe_n") or 0)
            superset_n += int(row.get("superset_n") or 0)
            formal_n += int(row.get("formal_n") or 0)
            switch_count += int(row.get("switch_count") or 0)
            lasts.append({"trial": row.get("source"), "last_width": row.get("last_width")})
            for event in row.get("service_switches") or []:
                switch_rows.append({
                    "trial": row.get("source"),
                    "rpc_seq": event.get("rpc_seq"),
                    "old": event.get("old"),
                    "new": event.get("new"),
                    "gamma": event.get("gamma"),
                    "samples": event.get("samples"),
                })
            wcpg_rows.extend(_wcpg_rows(row.get("source") or ""))
        widths.append({
            "concurrency": concurrency,
            "delta_ms": delta,
            "n": len(chosen),
            "counts": {
                width: (counts.get(width, 0) / width_n if width_n else None)
                for width in ("2", "4", "8", "16", "32", "64")
            },
            "mean_width": None if not width_n else width_sum / width_n,
            "probe_share": None if not formal_n else probe_n / formal_n,
            "superset_share": None if not formal_n else superset_n / formal_n,
            "switch_count": switch_count,
            "last_widths": lasts,
        })
    anchors = []
    for concurrency, delta, config, label, reference in ANCHORS:
        rows = [
            row for row in groups.get((concurrency, delta), [])
            if row["config"] == config and _finite(row.get(metric_name(concurrency)))
        ]
        observed = _mean([row[metric_name(concurrency)] for row in rows])
        relative = None if observed is None else observed / reference - 1
        anchors.append({
            "concurrency": concurrency,
            "delta_ms": delta,
            "config": config,
            "reference_label": label,
            "reference": reference,
            "observed": observed,
            "n": len(rows),
            "relative": relative,
            "within_2pct": None if relative is None else abs(relative) <= 0.02,
        })
    passed = not errors and len(loaded) == len(META["trials"])
    summary = {
        "run_id": META["run_id"],
        "passed": passed,
        "cells": cells,
        "comparisons": comparisons,
        "d20_minus_d0": cross,
        "effects": effects,
        "widths": widths,
        "switches": switch_rows,
        "wcpg": wcpg_rows,
        "anchors": anchors,
    }
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(loaded)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": passed, "errors": errors, "comparisons": comparisons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
