#!/usr/bin/env python3
"""Offline checks for the table 13 delay cells."""
import hashlib
import json
import statistics
from pathlib import Path

from table_metrics import owned_rounds, summarize

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
README = RUN.parent / "README.md"
META = json.loads((RUN / "meta.json").read_text())
FIT_SHA = "48aec15af7968f7b1c8c28c0ae49d0c40d4f13170b75fe8b1d160c6778db90f5"
SOURCE_FIT = RUN.parent / "2026-12-05-b" / "raw" / "vl" / "clear_tree_fit.json"
AR = META["autoregressive"]


def num(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value * 100:.3f}%"


def _median(values):
    return None if not values else statistics.median(values)


def baseline(concurrency):
    if int(concurrency) == 1:
        return AR["concurrency_1_decode_tok_s"]
    return AR["concurrency_4_output_tok_s"]


def pooled_bands(rows):
    groups = {}
    for spec in META["trials"]:
        key = (int(spec["concurrency"]), spec["rule"], int(spec["delta_ms"]))
        groups.setdefault(key, {"hold": [], "q": [], "cap_hits": 0, "cap_rows": 0, "floor": 0, "rounds": 0})
    by_trial = {item["trial"]: item for item in rows}
    for spec in META["trials"]:
        item = by_trial.get(spec["trial"])
        if item is None or item.get("status") != "measured":
            continue
        key = (int(spec["concurrency"]), spec["rule"], int(spec["delta_ms"]))
        bucket = groups[key]
        for record in owned_rounds(spec):
            bucket["rounds"] += 1
            if record.get("draft_floor") is True:
                bucket["floor"] += 1
            hold, queued = record.get("hold_ms"), record.get("q_ms")
            if isinstance(hold, (int, float)) and not isinstance(hold, bool):
                bucket["hold"].append(float(hold))
            if isinstance(queued, (int, float)) and not isinstance(queued, bool):
                bucket["q"].append(float(queued))
            by_rid = record.get("e_rid")
            if not isinstance(by_rid, dict):
                continue
            for entry in by_rid.values():
                if not isinstance(entry, dict):
                    continue
                depth, cap = entry.get("depth"), entry.get("depth_cap")
                if type(depth) is int and type(cap) is int:
                    bucket["cap_rows"] += 1
                    if depth == cap:
                        bucket["cap_hits"] += 1
    bands = []
    for (concurrency, rule, delta), bucket in sorted(groups.items()):
        zero = groups.get((concurrency, rule, 0), {"hold": [], "q": []})
        q_med = _median(bucket["q"])
        h_med = _median(bucket["hold"])
        q0 = _median(zero["q"])
        h0 = _median(zero["hold"])
        q_shift = None if q_med is None or q0 is None else q_med - q0
        h_shift = None if h_med is None or h0 is None else h_med - h0
        included = True
        if delta != 0:
            included = (
                q_shift is not None and h_shift is not None
                and (delta - 2) <= q_shift <= (delta + 3)
                and abs(h_shift) <= 2
            )
        bands.append({
            "concurrency": concurrency,
            "rule": rule,
            "delta_ms": delta,
            "rounds": bucket["rounds"],
            "q_ms_median": q_med,
            "hold_ms_median": h_med,
            "q_shift_ms": q_shift,
            "hold_shift_ms": h_shift,
            "included": included,
            "draft_floor_ratio": None if not bucket["rounds"] else bucket["floor"] / bucket["rounds"],
            "depth_cap_hits": bucket["cap_hits"],
            "depth_cap_rows": bucket["cap_rows"],
            "depth_cap_ratio": None if not bucket["cap_rows"] else bucket["cap_hits"] / bucket["cap_rows"],
        })
    return bands


def main():
    rows = summarize()
    for item in rows:
        if item.get("status") == "measured" and item.get("primary_tok_s") is not None:
            item["speedup"] = item["primary_tok_s"] / baseline(item["concurrency"])
    bands = pooled_bands(rows)
    (RAW / "table13.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    (RAW / "bands.json").write_text(json.dumps(bands, indent=2, sort_keys=True) + "\n")
    errors = []
    fit = RAW / "sync" / "reused-fit.sha256"
    if not fit.is_file() or not fit.read_text().startswith(FIT_SHA):
        errors.append("reused fit digest missing")
    local = RAW / "sync" / "reused-fit" / "clear_tree_fit.json"
    if not local.is_file() or hashlib.sha256(local.read_bytes()).hexdigest() != FIT_SHA:
        errors.append("local reused fit bytes differ")
    if not SOURCE_FIT.is_file() or hashlib.sha256(SOURCE_FIT.read_bytes()).hexdigest() != FIT_SHA:
        errors.append("source VL fit changed")
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft or "wrote fit file" in target:
        errors.append("ablation log contains a prefit or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    expected = {item["trial"]: item for item in META["trials"]}
    if [item.get("trial") for item in rows] != [item["trial"] for item in META["trials"]]:
        errors.append("trial inventory differs from meta.json")
    for item in rows:
        trial = item.get("trial")
        if item.get("status") != "measured":
            errors.append(f"{trial} not measured")
            continue
        if item["requests"] != 100 or item["formal_ids"] != 100:
            errors.append(f"{trial} is not 100 formal requests")
        if item["measured_rounds"] <= 0:
            errors.append(f"{trial} has no formal rounds")
        if item["target_fallback_rounds"]:
            errors.append(f"{trial} target fallback")
        if item["primary_tok_s"] is None or item["round_tok_s"] is None:
            errors.append(f"{trial} missing a table column")
        if item.get("w_kind") != ["ordinary"]:
            errors.append(f"{trial} w_kind is not ordinary")
        if item.get("mean_depth") is None or item.get("mean_k") is None:
            errors.append(f"{trial} missing depth or K")
        if item.get("hold_ms_median") is None or item.get("q_ms_median") is None:
            errors.append(f"{trial} missing H or Q median")
        spec = expected.get(trial, {})
        if spec.get("rule") == "fixed":
            if item.get("k_mode") != {"locked": item["measured_rounds"]}:
                errors.append(f"{trial} fixed rounds are not all locked")
            if item.get("mean_depth") != 5 or item.get("mean_k") != spec.get("lock_k"):
                errors.append(f"{trial} fixed depth or K moved")
    cap_notes = [
        band for band in bands
        if band["rule"] == "whole" and band["delta_ms"] == 20
        and band["depth_cap_ratio"] is not None and band["depth_cap_ratio"] > 0.10
    ]
    excluded = [band for band in bands if not band["included"]]
    passed = not errors
    summary = {
        "run_id": META["run_id"],
        "passed": passed,
        "autoregressive": AR,
        "depth12_not_run": True,
        "depth_cap_over_10": cap_notes,
        "excluded_bands": excluded,
        "bands": bands,
        "trials": rows,
    }
    checks = {
        "run_id": RUN.name,
        "passed": passed,
        "errors": errors,
        "trials": len(rows),
        "excluded_bands": [
            {"concurrency": band["concurrency"], "rule": band["rule"], "delta_ms": band["delta_ms"]}
            for band in excluded
        ],
        "depth_cap_over_10": [
            {"concurrency": band["concurrency"], "ratio": band["depth_cap_ratio"]}
            for band in cap_notes
        ],
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    write_results(summary)
    if README.is_file():
        text = README.read_text()
        old = "| `2026-12-06-b` |"
        if old in text and "未跑" in text.split(old, 1)[1].split("\n", 1)[0]:
            line = text.split(old, 1)[1].split("\n", 1)[0]
            replacement = line.replace("未跑", "通过" if passed else "未完成")
            README.write_text(text.replace(old + line, old + replacement, 1))
    if not passed:
        raise SystemExit("offline review did not pass")


def write_results(summary):
    path = RUN / "run.md"
    text = path.read_text()
    if "\n## 结果\n" in text:
        text = text.split("\n## 结果\n", 1)[0].rstrip() + "\n"
    status = "通过" if summary["passed"] else "未完成"
    lines = [
        "",
        "## 结果",
        "",
        f"**{status}。** 六十四格都按事先表跑完时，这里改成通过。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`。",
        "加速比分母是 `2026-12-03-b` 的 RSTeller：并发 1 为 30.827 Decode tok/s，并发 4 为 110.381 Output tok/s (wall)。",
        "H、Q 是正式轮的中位数。计入按同一并发、同一配置的四次正式轮合并后，与 δ=0 比较。",
        "",
        "| 轮次 | 并发 | δ | 配置 | 主指标 | 相对自回归 | 解码轮速率 | 平均树深 | 平均 K | 触顶占比 | Q 中位数 | H 中位数 | 未就绪占比 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary["trials"]:
        if item.get("status") != "measured":
            lines.append(f"| {item.get('trial')} |  |  |  | 未测得 |  |  |  |  |  |  |  |  |")
            continue
        lines.append(
            f"| {item['trial']} | {item['concurrency']} | {item.get('delta_ms')} | {item['label']} | "
            f"{num(item['primary_tok_s'], 2)} | {num(item.get('speedup'), 2)} | {num(item['round_tok_s'], 2)} | "
            f"{num(item['mean_depth'], 2)} | {num(item['mean_k'], 2)} | {percent(item.get('depth_cap_ratio'))} | "
            f"{num(item.get('q_ms_median'), 2)} | {num(item.get('hold_ms_median'), 2)} | "
            f"{percent(item.get('draft_floor_ratio'))} |"
        )
    lines.extend([
        "",
        "合并档。不计入的档仍保留上面的原始格子。",
        "",
        "| 并发 | δ | 配置 | Q 中位数 | 相对 δ=0 | H 中位数 | 相对 δ=0 | 触顶占比 | 计入 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    labels = {"fixed": "固定", "whole": "整批同进同停"}
    for band in summary["bands"]:
        lines.append(
            f"| {band['concurrency']} | {band['delta_ms']} | {labels.get(band['rule'], band['rule'])} | "
            f"{num(band['q_ms_median'], 2)} | {num(band['q_shift_ms'], 2)} | "
            f"{num(band['hold_ms_median'], 2)} | {num(band['hold_shift_ms'], 2)} | "
            f"{percent(band['depth_cap_ratio'])} | {'计入' if band['included'] else '不计入'} |"
        )
    if summary["depth_cap_over_10"]:
        lines.append("")
        lines.append("在线 δ=20 的请求轮触顶超过 10%。深度 12 装不上这份拟合，本场没有改深度，也没有重拟合。")
        for band in summary["depth_cap_over_10"]:
            lines.append(f"- 并发 {band['concurrency']}：触顶 {percent(band['depth_cap_ratio'])}。")
    path.write_text(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
