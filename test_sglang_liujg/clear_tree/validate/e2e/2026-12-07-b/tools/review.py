#!/usr/bin/env python3
"""Offline checks for the width ablation. Invoke with python3 -B."""
import json
from pathlib import Path

from table_metrics import summarize, table7, table8, _buckets

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
README = RUN.parent / "README.md"
META = json.loads((RUN / "meta.json").read_text())


def num(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value * 100:.3f}%"


def main():
    rows = summarize()
    buckets = _buckets()
    replay = table7(buckets)
    converge = table8(buckets)
    (RAW / "tables.json").write_text(json.dumps(
        {"trials": rows, "table7": replay, "table8": converge}, indent=2, sort_keys=True) + "\n")
    errors = []
    fit = RAW / "00" / "clear_tree_fit.json.sha256"
    if not fit.is_file():
        errors.append("prefit digest missing")
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft or "wrote fit file" in target:
        errors.append("formal log contains a prefit or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    if len(rows) != 22:
        errors.append(f"expected 22 trials, got {len(rows)}")
    for item in rows:
        if item.get("status") != "measured":
            errors.append(f"{item.get('trial')} not measured")
            continue
        if item["requests"] != 100 or item["formal_ids"] != 100:
            errors.append(f"{item['trial']} is not 100 formal requests")
        if item["measured_rounds"] <= 0 or item["target_fallback_rounds"]:
            errors.append(f"{item['trial']} has no formal rounds or has target fallback")
        if not item.get("value_majority"):
            errors.append(f"{item['trial']} k_mode is not mostly value")
        if item["group"] == "fixed":
            if item.get("w_kind") != ["ordinary"] or item.get("wpair_rows"):
                errors.append(f"{item['trial']} fixed width did not stay ordinary")
        elif item.get("wpair_rules") != ["simple"] or not item.get("wpair_rows"):
            errors.append(f"{item['trial']} online pairing is missing or not simple")
        elif not ({"probe_w", "superset"} & set(item.get("w_kind") or [])):
            errors.append(f"{item['trial']} online run has no probe_w or superset")
    passed = not errors
    summary = {"run_id": META["run_id"], "passed": passed, "trials": rows, "table7": replay, "table8": converge}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(rows),
              "table7_rows": len(replay), "table8_rows": len(converge)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    write_results(summary)
    if README.is_file():
        text = README.read_text()
        old = "| `2026-12-07-b` |"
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
        f"**{status}。** 预拟合一次，正式 22 格都是 100 条。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`。",
        "主指标：并发 1 是 Decode tok/s，并发 4 是 Output tok/s (wall)。解码轮速率的分子是 `price_tokens`，含额外 token。",
        "表 7 的固定组按 `width_kv_bucket(max_ell)` 分档。取自较宽一侧的 `r_dn` 已换成 `1/(1+r_dn)-1`。样本或计入轮不够的格子不列。",
        "",
        "| 轮次 | 并发 | 组 | 主指标 | 解码轮速率 | 接受量 | k_mode | w_kind | d_wpair | 触顶 |",
        "|---|---:|---|---:|---:|---:|---|---|---:|---|",
    ]
    for item in summary["trials"]:
        if item.get("status") != "measured":
            lines.append(f"| {item.get('trial')} | | | | | | | | | 未测 |")
            continue
        lines.append(
            f"| {item['trial']} | {item['concurrency']} | {item['label']} | {num(item['primary_tok_s'], 2)} | "
            f"{num(item['round_tok_s'], 2)} | {num(item['accepted_per_round'], 2)} | {json.dumps(item['k_mode'], ensure_ascii=False)} | "
            f"{','.join(item['w_kind'])} | {item['wpair_rows']} | {percent(item['depth_cap_ratio'])} |"
        )
    lines.extend(["", "表 7", ""])
    lines.append("| 并发 | 批档 | KV 档 | 宽度对 | 来源 | 配对样本 | 回放相对变化 | 实跑相对变化 | 方向 |")
    lines.append("|---:|---:|---:|---|---|---:|---:|---:|---|")
    for item in summary["table7"]:
        lines.append(
            f"| {item['concurrency']} | {item['bucket']} | {item['kv_bucket']} | {item['pair']} | {item['source']} | "
            f"{item['pair_samples']} | {num(item['replay_relative'], 4)} | {num(item['actual_relative'], 4)} | {item['direction']} |"
        )
    lines.extend(["", "表 8", ""])
    lines.append("| 并发 | 批档 | KV 档 | W=2 | W=4 | W=8 | W=16 | 最优 | 从 2 | 从 16 | 从 2 的损失 | 从 16 的损失 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in summary["table8"]:
        rates = item["rates"]
        lines.append(
            f"| {item['concurrency']} | {item['bucket']} | {item['kv_bucket']} | "
            + " | ".join(num(rates.get(width), 2) for width in (2, 4, 8, 16))
            + f" | {item['best_w']} | {item['from_2']} | {item['from_16']} | {num(item['loss_from_2'], 2)} | {num(item['loss_from_16'], 2)} |"
        )
    path.write_text(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
