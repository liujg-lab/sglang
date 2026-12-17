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


def old_official_map():
    """04-b official cell ids. The gNN suffix on a draft log is not a trial id."""
    datasets = ("gsm8k", "alpaca", "mtbench", "humaneval")
    images = ("rsteller", "watercaption")
    number = 1
    found = {}
    for model in ("vl", "qwen3", "qwen25"):
        official = datasets + (images if model == "vl" else ())
        for conc in (1, 4):
            number += 4
            for dataset in official:
                found[(model, dataset, conc)] = f"{number:02d}"
                number += 1
    return found


def legacy_smart_rounds():
    """Recompute 2026-12-04-b formal-round means, paired by request id."""
    old = RUN.parent / "2026-12-04-b" / "raw"
    mapping = {"vl": "vl", "q3": "qwen3", "q25": "qwen25"}
    cells = {}
    owner = {}
    for (model, dataset, conc), trial in old_official_map().items():
        directory = old / trial
        paths = [path for path in directory.glob("client.*.jsonl") if ".rescored." not in path.name]
        if len(paths) != 1:
            continue
        ids = formal_ids(load_jsonl(paths[0]))
        key = (model, dataset, conc)
        cells[key] = {"accepted": [], "depth": [], "k": [], "price_ms": [], "rounds": 0}
        for rid in ids:
            owner[rid] = key
    marker = ROUNDS
    if old.is_dir():
        for log in sorted(old.glob("draft-*/stdout.log")):
            with log.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if marker not in line:
                        continue
                    try:
                        record = json.loads(line.split(marker, 1)[1])
                    except json.JSONDecodeError:
                        continue
                    if record.get("excluded") or record.get("prefit"):
                        continue
                    rids = record.get("rids")
                    if not isinstance(rids, list) or not rids:
                        continue
                    keys = {owner.get(rid) for rid in rids}
                    if len(keys) != 1 or None in keys:
                        continue
                    bucket = cells[keys.pop()]
                    bucket["rounds"] += 1
                    if type(record.get("accepted")) in (int, float):
                        bucket["accepted"].append(float(record["accepted"]))
                    if type(record.get("k")) in (int, float):
                        bucket["k"].append(float(record["k"]))
                    if type(record.get("price_ms")) in (int, float):
                        bucket["price_ms"].append(float(record["price_ms"]))
                    body = record.get("e_rid")
                    if isinstance(body, dict):
                        for item in body.values():
                            if isinstance(item, dict) and type(item.get("depth")) is int:
                                bucket["depth"].append(item["depth"])

    def avg(values):
        return None if not values else sum(values) / len(values)

    result = {}
    for spec_segment, model in mapping.items():
        for (found_model, dataset, conc), bucket in cells.items():
            if found_model != model:
                continue
            result[(spec_segment, dataset, conc)] = {
                "accepted": avg(bucket["accepted"]),
                "depth": avg(bucket["depth"]),
                "k": avg(bucket["k"]),
                "price_ms": avg(bucket["price_ms"]),
                "rounds": bucket["rounds"],
            }
    return result


def main():
    from report_tables import publish
    publish()


if __name__ == "__main__":
    main()
