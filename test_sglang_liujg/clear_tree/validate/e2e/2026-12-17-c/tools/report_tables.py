#!/usr/bin/env python3
"""Fill this run's result tables from per-cell metrics.json files."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())
ORDER = (0.5, 0.75, 1.0, 1.5, 2.0)
LEGACY = {0.5: "−3.2%", 0.75: "−1.4%", 1.0: "—", 1.5: "−0.1%", 2.0: "−5.7%"}
ANCHOR = 166.43


def _load(trial):
    path = RAW / str(trial) / "metrics.json"
    void = RAW / str(trial) / "void.json"
    if path.is_file():
        row = json.loads(path.read_text())
        row["trial"] = str(trial)
        return row
    if void.is_file():
        row = json.loads(void.read_text())
        row["trial"] = str(trial)
        return row
    return None


def _num(value, digits):
    if not isinstance(value, (int, float)):
        return ""
    return f"{value:.{digits}f}"


def _pct(value):
    if not isinstance(value, (int, float)):
        return ""
    return f"{value * 100:.1f}%"


def _theta(value):
    if not isinstance(value, dict) or not value:
        return ""
    parts = []
    for key in sorted(value, key=lambda item: (len(str(item)), str(item))):
        number = value[key]
        if isinstance(number, (int, float)):
            parts.append(f"{key}:{number:.3f}")
    return " ".join(parts)


def _usable(row):
    if not row:
        return False
    verdict = str(row.get("verdict", ""))
    return row.get("output_tok_s") is not None and not verdict.startswith("作废")


def _chosen(spec):
    rerun = _load(f"{spec['trial']}r")
    original = _load(spec["trial"])
    if _usable(rerun):
        return rerun, f"{spec['trial']}r"
    return original, spec["trial"]


def _cell_line(spec, row):
    rho = spec["rho"]
    if row is None:
        return f"| {spec['trial']} | {rho:g} |  |  |  |  |  |  |  |  |  |  |  | 未跑 |"
    return (
        f"| {row.get('trial', spec['trial'])} | {float(row.get('rho', rho)):g} | "
        f"{_num(row.get('output_tok_s'), 2)} | {_num(row.get('decode_tok_s'), 2)} | "
        f"{_num(row.get('round_tok_s'), 2)} | {_num(row.get('price_ms_mean'), 2)} | "
        f"{_num(row.get('accepted_mean'), 2)} | {_num(row.get('depth_mean'), 2)} | "
        f"{_num(row.get('k_mean'), 2)} | {_pct(row.get('cap_ratio'))} | {_theta(row.get('theta'))} | "
        f"{row.get('measured_rounds') if row.get('measured_rounds') is not None else ''} | "
        f"{row.get('output_tokens') if row.get('output_tokens') is not None else ''} | "
        f"{row.get('verdict', '')} |"
    )


def _mean(rows, key):
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    if len(values) != len(rows) or not values:
        return None
    return sum(values) / len(values)


def publish():
    specs = list(META["trials"])
    by_rho = {rho: [] for rho in ORDER}
    lines = [
        "### 逐格结果",
        "",
        "验收列填「通过」；B 档填「作废：原因」，C 档填「C：失败项」，未跑的格填「未跑」。补跑格在本表末尾追加一行，轮次写 `NNr`。",
        "",
        "| 轮次 | $\\rho$ | Output tok/s (wall) | Decode tok/s | 解码轮速率 | 整轮耗时（ms） | 接受量 | 平均树深 | 平均 K | 触顶占比 | θ 比值（b:值） | 计入轮 | 输出 token | 验收 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    extras = []
    for spec in specs:
        row = _load(spec["trial"])
        lines.append(_cell_line(spec, row))
        rerun = _load(f"{spec['trial']}r")
        if rerun is not None:
            extras.append(_cell_line({**spec, "trial": f"{spec['trial']}r"}, rerun))
        chosen, _used = _chosen(spec)
        if _usable(chosen):
            by_rho[float(spec["rho"])].append(chosen)
    lines.extend(extras)
    gaps = []
    for rho, rows in by_rho.items():
        if len(rows) == 2:
            left, right = rows[0]["output_tok_s"], rows[1]["output_tok_s"]
            gaps.append(abs(left - right) / ((left + right) / 2.0))
    gate = max(gaps) if gaps else None
    threshold = None if gate is None else max(gate, 0.01)
    base_rows = by_rho[1.0]
    base = _mean(base_rows, "output_tok_s")
    summary_lines = [
        "",
        "### 汇总：并发 4 的价格缩放（两次均值）",
        "",
        "最后一列是 `2026-12-14-f` 批内选组的相对差，只供对照。",
        "",
        "| $\\rho$ | Output tok/s (wall) | 第 1 次 | 第 2 次 | 组内相对差 | $\\Delta_\\rho$ | 分得开 | 接受量 | 平均树深 | 平均 K | 触顶占比 | 批内选组的 $\\Delta_\\rho$ |",
        "|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    summary = []
    separable_higher = []
    tied = []
    for rho in ORDER:
        rows = by_rho[rho]
        wall = _mean(rows, "output_tok_s")
        first = rows[0]["output_tok_s"] if rows else None
        second = rows[1]["output_tok_s"] if len(rows) > 1 else None
        if isinstance(first, (int, float)) and isinstance(second, (int, float)) and wall:
            within = abs(first - second) / wall
        else:
            within = None
        delta = None if rho == 1.0 or wall is None or not base else wall / base - 1.0
        if rho == 1.0:
            apart = "—"
        elif delta is None or threshold is None:
            apart = ""
        else:
            apart = "是" if abs(delta) > threshold else "否"
            if apart == "否":
                tied.append(f"{rho:g}")
            elif delta > 0:
                separable_higher.append((rho, delta))
        summary_lines.append(
            f"| {rho:g} | {_num(wall, 2)} | {_num(first, 2)} | {_num(second, 2)} | {_pct(within)} | "
            f"{'—' if rho == 1.0 else _pct(delta)} | {apart} | {_num(_mean(rows, 'accepted_mean'), 2)} | "
            f"{_num(_mean(rows, 'depth_mean'), 2)} | {_num(_mean(rows, 'k_mean'), 2)} | "
            f"{_pct(_mean(rows, 'cap_ratio'))} | {LEGACY[rho]} |"
        )
        summary.append({
            "rho": rho,
            "output_tok_s": wall,
            "first": first,
            "second": second,
            "within": within,
            "delta": delta,
            "apart": apart,
            "accepted_mean": _mean(rows, "accepted_mean"),
            "depth_mean": _mean(rows, "depth_mean"),
            "k_mean": _mean(rows, "k_mean"),
            "cap_ratio": _mean(rows, "cap_ratio"),
            "trials": [row.get("trial") for row in rows],
        })
    summary_lines.append("")
    summary_lines.append(f"$G$：{_pct(gate)}")
    anchor_wall = base
    anchor_depth = _mean(base_rows, "depth_mean")
    anchor_k = _mean(base_rows, "k_mean")
    drift = None if anchor_wall is None else anchor_wall / ANCHOR - 1.0
    anchor_lines = [
        "",
        "### 锚点：$\\rho=1$ 与表 4 在线组",
        "",
        "| 来源 | Output tok/s (wall) | 平均树深 | 平均 K |",
        "|---|---:|---:|---:|",
        f"| 本场 $\\rho=1$（2 次） | {_num(anchor_wall, 2)} | {_num(anchor_depth, 2)} | {_num(anchor_k, 2)} |",
        "| `2026-12-14-f` 的 10、13、16、19（4 次） | 166.43 | 4.49 | 13.24 |",
        "",
    ]
    errors = ["", "### 出错与补跑记录", "",
              "档位填 A、B 或 C。处理填停场、作废并继续、保留并标注，以及是否重启了 Target。", "",
              "| 轮次 | 档位 | 现象 | 日志位置 | 处理 | 补跑格 | 补跑结果 |",
              "|---|---|---|---|---|---|---|"]
    saw_error = False
    c_notes = []
    for spec in specs:
        for trial in (spec["trial"], f"{spec['trial']}r"):
            row = _load(trial)
            if row is None:
                continue
            verdict = str(row.get("verdict", ""))
            if verdict.startswith("作废"):
                saw_error = True
                rerun = f"{spec['trial']}r"
                rerun_row = _load(rerun) if trial == spec["trial"] else None
                errors.append(
                    f"| {trial} | B | {verdict} | `raw/{trial}/` | 作废并继续 | "
                    f"{rerun if trial == spec['trial'] else '—'} | "
                    f"{'' if rerun_row is None else rerun_row.get('verdict', '')} |"
                )
            elif verdict.startswith("C："):
                saw_error = True
                c_notes.append(f"{trial} {verdict}")
                errors.append(
                    f"| {trial} | C | {verdict} | `raw/{trial}/` | 保留并标注 | — | — |"
                )
    stop = RAW / "segment-stop.txt"
    if stop.is_file():
        saw_error = True
        errors.append(
            f"| — | A | {stop.read_text().strip()} | `raw/segment-stop.txt` | 停场 | — | — |"
        )
    if not saw_error:
        errors.append("|  |  |  |  |  |  |  |")
    errors.extend(["", "汇总表用到的 C 档格及失败项：" + ("；".join(c_notes) if c_notes else "无"), ""])
    if separable_higher:
        rule = "有某个 ρ 比 ρ=1 高且分得开：" + "；".join(
            f"ρ={rho:g} 高 {_pct(delta)}" for rho, delta in separable_higher
        )
    elif base is None or gate is None:
        rule = "次数不足，不按「已接近最优」写结论"
    else:
        rule = "没有任何 ρ 比 ρ=1 高且分得开：直接以实测速率为价格已接近最优，在默认规则下成立"
    missing = [spec["trial"] for spec in specs if not _usable(_chosen(spec)[0])]
    conclusions = [
        "### 结论",
        "",
        f"- 按「怎样写结论」落在哪一条：{rule}",
        f"- 与 $\\rho=1$ 分不开的缩放系数：{'、'.join(tied) if tied else '无'}",
        "- 与批内选组的形状是否一致：见汇总表最后一列，只对照不合并",
        f"- 跨场漂移：本场 ρ=1 相对表 4 的 166.43 为 {_pct(drift)}",
        f"- 未跑或停下的格及原因：{'、'.join(missing) if missing else '无'}",
        "",
    ]
    body = "\n".join(lines + summary_lines + anchor_lines + errors + conclusions)
    text = (RUN / "run.md").read_text()
    start = text.index("### 逐格结果")
    (RUN / "run.md").write_text(text[:start] + body)
    payload = {
        "run_id": META["run_id"],
        "gate_g": gate,
        "threshold": threshold,
        "anchor_output_tok_s": anchor_wall,
        "anchor_drift": drift,
        "summary": summary,
        "c_tier": c_notes,
        "stopped": stop.read_text().strip() if stop.is_file() else None,
    }
    (RUN / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(body)


if __name__ == "__main__":
    publish()
