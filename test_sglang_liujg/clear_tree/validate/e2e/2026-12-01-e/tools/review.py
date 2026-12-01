#!/usr/bin/env python3
"""Offline checks for the online ablation. Invoke with python3 -B."""
import json
from pathlib import Path

from table_metrics import summarize

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
README = RUN.parents[1] / "README.md"
META = json.loads((RUN / "meta.json").read_text())


def num(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value * 100:.3f}%"


def main():
    rows = summarize()
    (RAW / "table4.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    errors = []
    fit = RAW / "00" / "clear_tree_fit.json.sha256"
    if not fit.is_file():
        errors.append("prefit digest missing")
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft or "wrote fit file" in target:
        errors.append("ablation log contains a prefit or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    for item in rows:
        if item.get("status") != "measured":
            errors.append(f"{item.get('trial')} not measured")
            continue
        if item["requests"] != 100 or item["formal_ids"] != 100:
            errors.append(f"{item['trial']} is not 100 formal requests")
        if item["measured_rounds"] <= 0:
            errors.append(f"{item['trial']} has no formal rounds")
        if item["target_fallback_rounds"]:
            errors.append(f"{item['trial']} target fallback")
        if item["primary_tok_s"] is None or item["round_tok_s"] is None or item["accepted_per_round"] is None:
            errors.append(f"{item['trial']} missing a table column")
    passed = not errors
    summary = {"run_id": META["run_id"], "passed": passed, "trials": rows}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(rows)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    write_results(summary)
    if README.is_file():
        text = README.read_text()
        old = "| `2026-12-01-e` |"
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
        f"**{status}。** 五格都是正式 100 条各一次。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`；混有预热请求的轮整轮不计。",
        "接受量是 `d_round.accepted` 的轮均值，不含额外 token，也不算下一包里已经离开的请求。解码轮速率的分子是 `price_tokens`，含额外 token。",
        "",
        "| 轮次 | 并发 | 配置 | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K | 末层未入窗占比 | 建树（ms/轮） | H（ms/轮） | Q（ms/轮） |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary["trials"]:
        if item.get("status") != "measured":
            lines.append(f"| {item.get('trial')} |  |  | 未测得 |  |  |  |  |  |  |  |  |")
            continue
        lines.append(
            f"| {item['trial']} | {item['concurrency']} | {item['label']} | {num(item['primary_tok_s'], 2)} | "
            f"{num(item['round_tok_s'], 2)} | {num(item['accepted_per_round'], 2)} | {num(item['mean_depth'], 2)} | "
            f"{num(item['mean_k'], 2)} | {percent(item['uncovered_ratio'])} | {num(item['layer_ms'], 2)} | "
            f"{num(item['hold_ms'], 2)} | {num(item['q_ms'], 2)} |"
        )
    lines.append("")
    for item in summary["trials"]:
        if item.get("status") != "measured":
            continue
        lines.append(
            f"- {item['trial']}：测得轮 {item['measured_rounds']}，混轮丢弃 {item['mixed_rounds']}，"
            f"`k_mode` {json.dumps(item['k_mode'], sort_keys=True)}，"
            f"末层样本 {item['mass_rows']}，`mass_d` 缺失 {item['mass_missing']}。"
        )
    path.write_text(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
