"""Per-cell ClearTree checks for the 2026-12-14-f matrix.

B-tier faults raise CellFault. C-tier faults stay in the returned verdict
so the cell's client numbers are kept.
"""
import ast
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

from table_metrics import (
    W_CPG_LINE,
    W_PGC_LINE,
    classify,
    formal_ids,
    load_pairs,
    load_rounds,
)

TOOLS = Path(__file__).resolve().parent
WIDTHS = (2, 4, 8, 16, 32, 64)
EXPECTED_NTPB = "[65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]"
WIDTH_TEXT = "clear_tree_widths=[2, 4, 8, 16, 32, 64]"
KS_TEXT = "clear_tree_ks=[2, 4, 8, 16, 32, 64]"
ONLINE = {"online", "group", "main"}
ELIGIBLE = {
    "eligible", "prefit", "reply_failed", "fallback", "reply_not_all_new",
    "no_tree", "seed_only", "non_value", "locked", "probe", "tau",
}
BONUS_KEYS = (
    "opt_bonus_forwards", "opt_bonus_requests", "opt_bonus_graph", "opt_bonus_eager",
)
U_BINS = (
    ("lt_0.1", lambda u: u < 0.1),
    ("0.1_0.2", lambda u: 0.1 <= u < 0.2),
    ("0.2_0.4", lambda u: 0.2 <= u < 0.4),
    ("0.4_0.6", lambda u: 0.4 <= u < 0.6),
    ("0.6_0.8", lambda u: 0.6 <= u < 0.8),
    ("ge_0.8", lambda u: u >= 0.8),
)


class CellFault(RuntimeError):
    def __init__(self, tier, message):
        super().__init__(message)
        self.tier = tier


def switch_line(group, rho=1.0):
    frozen = "False" if group in ("prefit", "main") else "True"
    if group == "fixed":
        stop, select, depth = "joint", "whole_batch", "5"
    elif group == "group":
        stop, select, depth = "joint", "select", "online"
    elif group == "smart":
        stop, select, depth = "smart", "per_tree", "online"
    else:
        stop, select, depth = "joint", "whole_batch", "online"
    shown = float(rho)
    return (
        "[CLEAR] ablation switches "
        f"frozen={frozen} init=flat stop={stop} group={select} "
        f"rho={shown} depth={depth}"
    )


def flat_width(batch):
    return 8 if int(batch) == 1 else 4


def _num(value):
    return type(value) in (int, float) and math.isfinite(float(value))


def _mean(values):
    return None if not values else float(sum(values) / len(values))


def _median(values):
    return None if not values else float(statistics.median(values))


def _pct(values, p):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


def parse_counters(line):
    marker = "counters="
    start = line.find(marker)
    if start < 0 or line[start + len(marker):start + len(marker) + 1] != "{":
        return None
    depth = 0
    begin = start + len(marker)
    for index in range(begin, len(line)):
        char = line[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(line[begin:index + 1])
    return None


def bonus_forwards(text):
    total = 0
    seen = False
    for line in text.splitlines():
        if "[SR " not in line or " round]" not in line:
            continue
        rank = re.search(r"tp_rank=(\d+)", line)
        if rank is None or rank.group(1) != "0":
            continue
        counters = parse_counters(line)
        if not isinstance(counters, dict):
            continue
        seen = True
        total += int(counters.get("opt_bonus_forwards", 0))
    return total, seen


def _blank():
    return {"n": 0, "bias": 0.0, "abs": 0.0, "pred": 0.0, "actual": 0.0}


def _add(bucket, pred, actual):
    bucket["n"] += 1
    bucket["bias"] += pred - actual
    bucket["abs"] += abs(pred - actual)
    bucket["pred"] += pred
    bucket["actual"] += actual


def _depth_bin(depth):
    if depth == 2:
        return "2"
    if depth == 3:
        return "3"
    if depth == 4:
        return "4"
    if depth == 5:
        return "5"
    if depth == 6:
        return "6"
    if depth >= 7:
        return "ge7"
    return None


def _u_bin(value):
    for name, test in U_BINS:
        if test(value):
            return name
    return None


def run_width_check(draft_log, client_jsonl, dest):
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(TOOLS / "check_wcpg_widths.py"),
         "--draft-log", str(draft_log), "--client", str(client_jsonl)],
        check=False, text=True, capture_output=True,
    )
    text = result.stdout or result.stderr
    dest.write_text(text)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return {"passed": False, "errors": [f"check_wcpg_widths.py did not print JSON: {exc}"]}


def _group_order(record):
    body = record.get("w_cpg")
    if not isinstance(body, dict):
        return None
    rows = body.get("observations")
    rids = record.get("rids") or []
    if not isinstance(rows, list):
        return "observations missing"
    pos = {rid: index for index, rid in enumerate(rids)}
    keys = []
    by_rid = {}
    for row in rows:
        if not isinstance(row, list) or len(row) < 2:
            return "observation row is short"
        rid, depth = row[0], row[1]
        if type(depth) is not int:
            return "observation depth is not an int"
        keys.append((depth, pos.get(str(rid), len(rids) + 1)))
        by_rid.setdefault(str(rid), []).append(depth)
    if keys != sorted(keys):
        return "observations are not ordered by depth then request position"
    for rid, depths in by_rid.items():
        expect = list(range(2, 2 + len(depths)))
        if depths != expect:
            return f"request {rid} layer depths {depths}"
    return None


def _series(records, name, pred=None):
    found = []
    for record in records:
        if pred is not None and not pred(record):
            continue
        value = record.get(name)
        if _num(value):
            found.append(float(value))
    return found


def _policy(records):
    names = ("policy_plan_ms", "policy_grow_ms", "policy_final_k_ms", "policy_recv_ms")
    out = {}
    for name in names:
        values = _series(records, name)
        out[name] = {
            "mean": _mean(values), "p50": _pct(values, 0.50), "p90": _pct(values, 0.90),
            "n": len(values),
        }
    plan = out["policy_plan_ms"]["mean"] or 0.0
    grow = out["policy_grow_ms"]["mean"] or 0.0
    final = out["policy_final_k_ms"]["mean"] or 0.0
    out["decision_mean"] = plan + grow + final
    price = _mean(_series(records, "price_ms"))
    out["price_ms_mean"] = price
    out["share"] = None if not price else out["decision_mean"] / price
    return out


def _theta(records, rho, concurrency):
    grouped = {}
    for record in records:
        theta, tokens, ms, batch = (
            record.get("theta"), record.get("price_tokens"), record.get("price_ms"), record.get("b"),
        )
        if not (_num(theta) and theta > 0 and _num(tokens) and _num(ms) and ms > 0):
            continue
        if type(batch) is not int or batch < 1:
            continue
        key = "all" if int(concurrency) == 1 else str(batch)
        grouped.setdefault(key, []).append((float(theta), float(tokens), float(ms)))
    ratios = {}
    scale = float(rho)
    for key, group in grouped.items():
        rate = sum(item[1] for item in group) / sum(item[2] for item in group)
        if rate <= 0:
            continue
        samples = sorted((item[0] / scale) / rate for item in group)
        ratios[key] = samples[len(samples) // 2]
    return ratios


def _gamma_ends(records):
    first, last = {}, {}
    for record in records:
        body = record.get("w_cpg")
        if record.get("w_cpg_committed") is not True or not isinstance(body, dict):
            continue
        width = body.get("width")
        before, after = body.get("before"), body.get("after")
        if type(width) is not int or not isinstance(before, list) or not isinstance(after, list):
            continue
        if len(before) < 4 or len(after) < 4:
            continue
        if width not in first:
            first[width] = before
        last[width] = after
    def pack(table, index):
        return " ".join(f"{width}:{table[width][index]}" for width in sorted(table))
    return {
        "gamma_first": pack(first, 0) if first else None,
        "gamma_last": pack(last, 0) if last else None,
        "samples_first": pack(first, 3) if first else None,
        "samples_last": pack(last, 3) if last else None,
    }


def _switches(records):
    served = {}
    events = []
    learned = {}
    for record in records:
        kind, width, batch = record.get("w_kind"), record.get("w"), record.get("b")
        if type(width) is not int or type(batch) is not int:
            continue
        body = record.get("w_cpg") if record.get("w_cpg_committed") is True else None
        if isinstance(body, dict) and body.get("width") == width:
            learned.setdefault(width, kind)
        if kind != "ordinary":
            continue
        bucket = 1 if batch == 1 else 2 if batch <= 4 else 5
        previous = served.get(bucket)
        if previous is not None and previous != width:
            before = body.get("before") if isinstance(body, dict) else None
            gamma = before[0] if isinstance(before, list) and before else None
            samples = before[3] if isinstance(before, list) and len(before) >= 4 else None
            events.append({
                "rpc_seq": record.get("rpc_seq"),
                "batch_bucket": bucket,
                "old": previous,
                "new": width,
                "gamma": gamma,
                "samples": samples,
                "sample_source": learned.get(width),
            })
        served[bucket] = width
    return events


def _shares(records):
    if not records:
        return {}, 0.0, 0.0
    widths = {}
    probe = superset = 0
    for record in records:
        kind = record.get("w_kind")
        if kind == "probe_w":
            probe += 1
        elif kind == "superset":
            superset += 1
        if kind == "ordinary" and type(record.get("w")) is int:
            widths[record["w"]] = widths.get(record["w"], 0) + 1
    total = len(records)
    return (
        {str(width): count / total for width, count in sorted(widths.items())},
        probe / total,
        superset / total,
    )


def _figures(records):
    def values(name, scale=1.0):
        return [float(record[name]) * scale for record in records if _num(record.get(name))]
    depths = []
    for record in records:
        rows = record.get("e_rid")
        if isinstance(rows, dict):
            for item in rows.values():
                if isinstance(item, dict) and type(item.get("depth")) is int:
                    depths.append(item["depth"])
    layer = values("layer_wall_ms")
    return {
        "layer_ms": _median(layer),
        "per_layer_ms": None if not layer or not depths else _mean(layer) / _mean(depths),
        "mean_layers": _mean(depths),
        "post_ms": _median(values("post_ms")),
        "t_k_ms": _median(values("t_k_us", 0.001)),
        "hold_ms": _median(values("hold_ms")),
        "q_ms": _median(values("q_ms")),
    }


def _quotes(records):
    """Medians for figure 5. verify_quotes stores J(K), not a split of T-hat."""
    ks = (2, 4, 8, 16, 32)
    masses = {k: [] for k in ks}
    stops = {k: [] for k in ks}
    used = 0
    for record in records:
        quotes = record.get("verify_quotes")
        if not isinstance(quotes, dict) or any(str(k) not in quotes for k in ks):
            continue
        rows = record.get("e_rid")
        if not isinstance(rows, dict):
            continue
        complete = True
        round_mass = {k: [] for k in ks}
        for item in rows.values():
            if not isinstance(item, dict) or not _num(item.get("c")):
                complete = False
                break
            mass = item.get("mass_k")
            if not isinstance(mass, dict) or any(str(k) not in mass or not _num(mass[str(k)]) for k in ks):
                complete = False
                break
            for k in ks:
                round_mass[k].append(float(item["c"]) * float(mass[str(k)]))
        if not complete:
            continue
        used += 1
        for k in ks:
            if round_mass[k]:
                masses[k].append(sum(round_mass[k]) / len(round_mass[k]))
            stops[k].append(float(quotes[str(k)]))
    return {
        "rounds": used,
        "share": None if not records else used / len(records),
        "cm": {str(k): _median(masses[k]) for k in ks},
        "j_stop": {str(k): _median(stops[k]) for k in ks},
    }


def check_cell(text, clients, row, draft_log, client_jsonl, report_path):
    if "wrote fit file" in text or "prefit started" in text or "need_prefit" in text:
        raise RuntimeError("fit file was written or a refill was requested during the trial")
    if "spec_shape_mismatch" in text:
        raise CellFault("B", "spec_shape_mismatch")
    reasons = []
    ids = formal_ids(clients)
    if len(ids) != len(clients):
        raise CellFault("B", "formal response ids are missing or duplicated")
    classes = {"formal": [], "mixed": [], "unmatched": []}
    ordered = []
    for record in load_rounds(text):
        ordered.append(record)
        kind = classify(record, ids)
        classes[kind].append(record)
        exclude = record.get("exclude_reason") or []
        if kind != "unmatched" and isinstance(exclude, list) and "target_fallback" in exclude:
            raise CellFault("B", f"target fallback in round {record.get('rpc_seq')}")
    owned = [
        record for record in classes["formal"]
        if not record.get("excluded") and record.get("prefit") is None
    ]
    if not owned:
        raise CellFault("B", "no formal d_round after dropping warmup and excluded rounds")
    group = row["group"]
    forwards, saw_window = bonus_forwards(text)
    if group != "smart" and (not saw_window or forwards <= 0):
        raise CellFault("B", "Draft rank 0 opt_bonus_forwards total is 0")
    if text.count(W_PGC_LINE) or "top1 EMA p_init=" in text:
        raise CellFault("B", "W-PGC or top1 EMA ready line")
    calibrations = text.count(W_CPG_LINE)
    if group in ONLINE:
        if calibrations != 1:
            raise CellFault("B", f"W-CPG ready line count is {calibrations}")
    elif calibrations:
        raise CellFault("B", "fixed draft logged a W-CPG ready line")
    windowed = []
    quiet = 0
    for record in owned:
        if record.get("w_kind") is None:
            quiet += 1
            continue
        if record.get("w") is None or record.get("b") is None:
            raise CellFault("B", f"round {record.get('rpc_seq')} has a partial width record")
        windowed.append(record)
    if not windowed:
        raise CellFault("B", "no formal rounds grew a window")
    if group == "fixed":
        lock = int(row["lock_k"])
        short_caps = 0
        for record in windowed:
            if record.get("k_mode") != "locked" or record.get("k") != lock:
                reasons.append(f"round {record.get('rpc_seq')} k_mode/k")
            if record.get("w_kind") != "ordinary" or record.get("w") != flat_width(record["b"]):
                reasons.append(f"round {record.get('rpc_seq')} width")
            if any(key in record for key in ("w_cpg", "w_cpg_committed", "w_cpg_eligibility")):
                reasons.append(f"round {record.get('rpc_seq')} carries W-CPG")
            rows = record.get("e_rid") if isinstance(record.get("e_rid"), dict) else {}
            for item in rows.values():
                if not isinstance(item, dict):
                    continue
                cap, depth = item.get("depth_cap"), item.get("depth")
                if type(cap) is int and type(depth) is int:
                    if cap >= 5 and depth != 5:
                        reasons.append(f"round {record.get('rpc_seq')} depth {depth}")
                    elif cap < 5:
                        short_caps += 1
        if load_pairs(text):
            reasons.append("frozen cell recorded d_wpair")
    elif group == "smart":
        short_caps = 0
        budget = int(row["budget"])
        for record in owned:
            if record.get("smart_wait") or record.get("k_mode") != "smart":
                reasons.append(
                    f"round {record.get('rpc_seq')} k_mode={record.get('k_mode')} "
                    f"smart_wait={record.get('smart_wait')}"
                )
            batch = record.get("b")
            batch = int(batch) if type(batch) is int and batch > 0 else 1
            cap = max(budget // batch, 1)
            if any(key in record for key in ("w_cpg", "w_cpg_committed", "w_cpg_eligibility")):
                reasons.append(f"round {record.get('rpc_seq')} carries W-CPG")
            body = record.get("e_rid") if isinstance(record.get("e_rid"), dict) else {}
            for item in body.values():
                if not isinstance(item, dict):
                    continue
                kept = (item.get("smart") or {}).get("kept") if isinstance(item.get("smart"), dict) else None
                if type(kept) is int and kept > cap:
                    reasons.append(f"round {record.get('rpc_seq')} kept {kept} over {cap}")
        for record in windowed:
            if record.get("w_kind") != "ordinary" or record.get("w") != flat_width(record["b"]):
                reasons.append(f"round {record.get('rpc_seq')} width {record.get('w')}")
        if load_pairs(text):
            reasons.append("frozen cell recorded d_wpair")
    else:
        short_caps = 0
        report = run_width_check(draft_log, client_jsonl, report_path)
        if report.get("passed") is not True:
            reasons.append("check_wcpg_widths: " + "; ".join(report.get("errors") or ["failed"]))
        eligible = report.get("eligible_widths") or []
        allowed = set(WIDTHS)
        if group == "main":
            if any(width not in allowed for width in eligible):
                reasons.append(f"eligible_widths {eligible}")
        elif int(row["concurrency"]) == 1:
            if eligible != [8]:
                reasons.append(f"eligible_widths {eligible}")
        elif 4 not in eligible or any(width not in (4, 8) for width in eligible):
            reasons.append(f"eligible_widths {eligible}")
        for record in owned:
            estimator = record.get("policy_estimator")
            if estimator in ("w_cpg", "mixed") and record.get("gain_ratio") is not None:
                reasons.append(f"round {record.get('rpc_seq')} gain_ratio")
            body = record.get("w_cpg")
            if isinstance(body, dict) and "pairs" in body:
                reasons.append(f"round {record.get('rpc_seq')} carries pairs")
        if group != "main":
            for record in windowed:
                if record.get("w_kind") != "ordinary" or record.get("w") != flat_width(record["b"]):
                    reasons.append(f"round {record.get('rpc_seq')} width {record.get('w')}")
            if load_pairs(text):
                reasons.append("frozen cell recorded d_wpair")
        else:
            for record in load_pairs(text):
                if isinstance(record, dict) and "w_cpg" in record:
                    reasons.append("d_wpair carries w_cpg")
        if group == "group":
            for record in windowed:
                if record.get("w_cpg_committed") is not True:
                    continue
                problem = _group_order(record)
                if problem:
                    reasons.append(f"round {record.get('rpc_seq')} {problem}")
                    break
        if group == "online":
            joint = _joint_stop(owned)
            report_path.with_name("joint.json").write_text(
                json.dumps(joint, indent=2, sort_keys=True) + "\n")
            if joint["mismatch"]:
                raise CellFault(
                    "B",
                    f"whole-batch depths differ in {joint['mismatch']} rounds",
                )
    priced = [
        record for record in owned
        if _num(record.get("price_tokens")) and _num(record.get("price_ms")) and record["price_ms"] > 0
    ]
    price_tokens = sum(record["price_tokens"] for record in priced)
    price_ms = sum(record["price_ms"] for record in priced)
    accepted = [record["accepted"] for record in owned if _num(record.get("accepted"))]
    depths = []
    uncovered = mass_rows = 0
    for record in owned:
        rows = record.get("e_rid")
        if not isinstance(rows, dict):
            continue
        for item in rows.values():
            if not isinstance(item, dict):
                continue
            if type(item.get("depth")) is int:
                depths.append(item["depth"])
            mass = item.get("mass_d")
            if isinstance(mass, list) and mass:
                mass_rows += 1
                if mass[-1] == 0:
                    uncovered += 1
    holds = _series(owned, "hold_ms")
    policy_rows = owned if int(row["concurrency"]) == 1 else [r for r in owned if type(r.get("b")) is int and r["b"] >= 2]
    ratios = _theta(owned, row.get("rho", 1.0), row["concurrency"])
    ends = _gamma_ends(ordered)
    width_share, probe_share, superset_share = _shares(windowed)
    tier = "C" if reasons else "pass"
    verdict = "通过" if tier == "pass" else "C：" + "; ".join(reasons[:8])
    return {
        "verdict": verdict,
        "tier": tier,
        "reasons": reasons,
        "measured_rounds": len(owned),
        "windowed_rounds": len(windowed),
        "quiet_rounds": quiet,
        "mixed_rounds": len(classes["mixed"]),
        "round_tok_s": None if not priced else price_tokens / (price_ms / 1000.0),
        "accepted_mean": _mean(accepted),
        "depth_mean": _mean(depths),
        "k_mean": _mean(_series(owned, "k")),
        "uncovered_ratio": None if not mass_rows else uncovered / mass_rows,
        "layer_ms": _mean(_series(owned, "layer_wall_ms")),
        "hold_median": _median(holds),
        "q_median": _median(_series(owned, "q_ms")),
        "hold_coverage": None if not owned else len(holds) / len(owned),
        "policy": _policy(policy_rows),
        "cap_ratio": _cap_ratio(owned),
        "theta": ratios,
        "solve_failed": sum(
            1 for record in ordered
            if isinstance(record.get("w_cpg"), dict) and record["w_cpg"].get("solve_failed") is True
        ),
        "short_caps": short_caps,
        "bonus_forwards": forwards,
        "price_ms_mean": _mean(_series(owned, "price_ms")),
        "joint": joint if group == "online" else None,
        "mechanism": _mechanism(owned),
        "width_share": width_share,
        "probe_share": probe_share,
        "superset_share": superset_share,
        "switches": _switches(windowed) if group == "main" else [],
        "figures": _figures(windowed),
        "quotes": _quotes(windowed) if row["trial"] == "41" else None,
        "calib": _calib(ordered, row) if group in ("online", "group") else None,
        **ends,
    }


def _joint_stop(records):
    """Whole-batch stop: unfinished full-cap requests in one value round share a depth."""
    tau = probe = other = mismatch = checked = short = 0
    for record in records:
        mode = record.get("k_mode")
        batch = record.get("b")
        if mode == "tau":
            tau += 1
            continue
        if mode == "probe":
            probe += 1
            continue
        if mode != "value" or type(batch) is not int or batch < 2:
            if mode != "value":
                other += 1
            continue
        body = record.get("e_rid") if isinstance(record.get("e_rid"), dict) else {}
        depths = []
        for item in body.values():
            if not isinstance(item, dict):
                continue
            cap, depth = item.get("depth_cap"), item.get("depth")
            if type(cap) is not int or type(depth) is not int:
                continue
            if cap < 9:
                short += 1
                continue
            if depth == cap:
                continue
            depths.append(depth)
        if len(set(depths)) > 1:
            mismatch += 1
        else:
            checked += 1
    return {
        "tau_rounds": tau,
        "probe_rounds": probe,
        "other_rounds": other,
        "checked_rounds": checked,
        "mismatch_rounds": mismatch,
        "short_cap_requests": short,
        "mismatch": mismatch,
    }


def _mechanism(records):
    """Request-round accept and depth-cap counts. Short caps stay out of the fixed share."""
    equal = greater = capped = counted = short = depth_rows = 0
    for record in records:
        body = record.get("e_rid")
        if not isinstance(body, dict):
            continue
        for item in body.values():
            if not isinstance(item, dict):
                continue
            cap, depth, accepted = item.get("depth_cap"), item.get("depth"), item.get("accepted")
            short_row = type(cap) is int and cap < 5
            if short_row:
                short += 1
            if type(accepted) is int and not short_row:
                counted += 1
                if accepted == 5:
                    equal += 1
                if accepted > 5:
                    greater += 1
            if type(depth) is int and type(cap) is int:
                depth_rows += 1
                if depth == cap:
                    capped += 1
    return {
        "accept_eq_5": equal,
        "accept_gt_5": greater,
        "counted": counted,
        "short_caps": short,
        "depth_capped": capped,
        "depth_rows": depth_rows,
    }


def _cap_ratio(records):
    rows = hits = 0
    for record in records:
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
                    hits += 1
    return None if not rows else hits / rows


def _calib(records, row):
    accept = _blank()
    delta = _blank()
    by_depth = {name: _blank() for name in ("2", "3", "4", "5", "6", "ge7")}
    by_u = {name: _blank() for name, _test in U_BINS}
    hold = _blank()
    tk = _blank()
    k_round = None
    for record in records:
        if record.get("prefit") or record.get("excluded"):
            continue
        k_round = record.get("k")
        rows = record.get("e_rid")
        if isinstance(rows, dict) and type(k_round) is int:
            for item in rows.values():
                if not isinstance(item, dict) or not _num(item.get("c")) or not _num(item.get("accepted")):
                    continue
                mass = item.get("mass_k")
                if isinstance(mass, dict) and _num(mass.get(str(k_round))):
                    _add(accept, float(item["c"]) * float(mass[str(k_round)]), float(item["accepted"]))
        body = record.get("w_cpg")
        if isinstance(body, dict):
            for obs in body.get("observations") or []:
                if not isinstance(obs, list) or len(obs) < 6:
                    continue
                depth, bound, pred, actual = obs[1], obs[3], obs[4], obs[5]
                if not (_num(pred) and _num(actual)):
                    continue
                _add(delta, float(pred), float(actual))
                slot = _depth_bin(depth) if type(depth) is int else None
                if slot:
                    _add(by_depth[slot], float(pred), float(actual))
                if _num(bound):
                    uname = _u_bin(float(bound))
                    if uname:
                        _add(by_u[uname], float(pred), float(actual))
        if _num(record.get("h_pred_ms")) and _num(record.get("hold_ms")):
            _add(hold, float(record["h_pred_ms"]), float(record["hold_ms"]))
        if _num(record.get("verify_pred_ms")) and _num(record.get("t_k_us")):
            _add(tk, float(record["verify_pred_ms"]), float(record["t_k_us"]) / 1000.0)
    return {
        "config": row["group"], "concurrency": int(row["concurrency"]),
        "accept": accept, "delta": delta, "depth": by_depth, "u": by_u,
        "hold": hold, "tk": tk,
    }
