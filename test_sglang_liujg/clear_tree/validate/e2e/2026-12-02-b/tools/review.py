#!/usr/bin/env python3
"""Offline checks for the price-scale ablation. Invoke with python3 -B."""
import json
from pathlib import Path

from table_metrics import summarize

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
    (RAW / "table5.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    errors = []
    fit = RAW / "sync" / "reused-fit.sha256"
    if not fit.is_file() or not fit.read_text().startswith(
            "bd0c972fda2fea14b5a400e02b536bfa7d3b48fe07ecdf34e1078d5be5c81a55"):
        errors.append("reused fit digest missing")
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
        if item.get("w_kind") != ["ordinary"]:
            errors.append(f"{item['trial']} w_kind is not ordinary")
        if not item.get("theta_ok"):
            errors.append(f"{item['trial']} theta/rho ratio outside 0.5-2")
    passed = not errors
    summary = {"run_id": META["run_id"], "passed": passed, "trials": rows}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(rows)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    write_results(summary)
    if README.is_file():
        text = README.read_text()
        old = "| `2026-12-02-b` |"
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
        f"**{status}。** 五格都是正式 100 条各一次，复用同一份拟合，没有重新预拟合。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`；混有预热请求的轮整轮不计。",
        "接受量是 `d_round.accepted` 的轮均值，不含额外 token。解码轮速率的分子是 `price_tokens`，含额外 token。",
        "`theta/ρ` 比是计入轮里 `d_round.theta/ρ` 的中位数，除以同组 `price_tokens/price_ms`。并发 4 按批大小分开。",
        "",
        "| 轮次 | 并发 | ρ | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary["trials"]:
        if item.get("status") != "measured":
            lines.append(f"| {item.get('trial')} |  |  | 未测得 |  |  |  |  |")
            continue
        lines.append(
            f"| {item['trial']} | {item['concurrency']} | {item['rho']} | {num(item['primary_tok_s'], 2)} | "
            f"{num(item['round_tok_s'], 2)} | {num(item['accepted_per_round'], 2)} | {num(item['mean_depth'], 2)} | "
            f"{num(item['mean_k'], 2)} |"
        )
    lines.append("")
    for item in summary["trials"]:
        if item.get("status") != "measured":
            continue
        ratios = {key: round(value, 3) for key, value in sorted(item.get("theta_ratios", {}).items())}
        lines.append(
            f"- {item['trial']}：测得轮 {item['measured_rounds']}，混轮丢弃 {item['mixed_rounds']}，"
            f"`k_mode` {json.dumps(item['k_mode'], sort_keys=True)}，"
            f"`w_kind` {item.get('w_kind')}，"
            f"触顶 {item.get('depth_cap_hits')}/{item.get('depth_cap_rows')}（{percent(item.get('depth_cap_ratio'))}），"
            f"`theta/ρ` 比 {json.dumps(ratios, sort_keys=True)}。"
        )
    measured = [item for item in summary["trials"] if item.get("status") == "measured" and item["concurrency"] == 4]
    by_rho = {}
    for item in measured:
        by_rho.setdefault(str(item["rho"]), []).append(num(item["primary_tok_s"], 2))
    if by_rho:
        lines.append("")
        lines.append(
            "- 并发 4 主指标：ρ=1 为 "
            + "、".join(by_rho.get("1", []))
            + "；ρ=1.5 为 "
            + "、".join(by_rho.get("1.5", []))
            + "。"
        )
    path.write_text(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
