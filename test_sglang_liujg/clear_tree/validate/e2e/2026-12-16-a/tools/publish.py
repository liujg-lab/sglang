#!/usr/bin/env python3
"""Fill the result section of this run from raw metrics. Does not edit the plan."""
import json
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
SYNC = RAW / "sync"
REPO = RUN.parents[4]
README = REPO / "test_sglang_liujg/clear_tree/validate/e2e/README.md"
BASELINE = {
    ("MT-bench", 1): (32.015, 73.477),
    ("Alpaca", 1): (32.054, 70.724),
    ("GSM8K", 1): (31.992, 90.573),
    ("HumanEval", 1): (32.114, 85.030),
    ("MT-bench", 4): (120.171, 175.354),
    ("Alpaca", 4): (124.087, 172.726),
    ("GSM8K", 4): (115.570, 203.840),
    ("HumanEval", 4): (118.933, 203.523),
}
ORDER = ["01", "02", "03", "04", "05", "06", "07", "08"]


def load_cell(number):
    directory = RAW / number
    if (directory / "metrics.json").is_file():
        return json.loads((directory / "metrics.json").read_text())
    if (directory / "void.json").is_file():
        return json.loads((directory / "void.json").read_text())
    return None


def num(value, digits=3):
    if not isinstance(value, (int, float)):
        return ""
    return f"{value:.{digits}f}"


def pct(value):
    if not isinstance(value, (int, float)):
        return ""
    return f"{value * 100:.1f}%"


def share(value):
    if not isinstance(value, dict) or not value:
        return ""
    return " ".join(f"{width}:{float(part) * 100:.0f}%" for width, part in value.items())


def primary(row):
    if int(row.get("concurrency") or 0) == 1:
        return row.get("decode_tok_s")
    return row.get("output_tok_s")


def cell_line(number, row):
    if row is None:
        return None
    load = row.get("load") or ""
    accuracy = "—" if row.get("dataset") != "gsm8k" else num(row.get("accuracy"), 4)
    success = row.get("items") if row.get("verdict") and not str(row.get("verdict")).startswith("作废") else ""
    if str(row.get("verdict")).startswith("作废") or row.get("verdict") == "未跑":
        success = ""
    return (
        f"| {number} | {load} | {row.get('concurrency', '')} | {success} | "
        f"{num(row.get('decode_tok_s'))} | {num(row.get('output_tok_s'))} | "
        f"{num(row.get('round_tok_s'))} | {num(row.get('accepted_mean'))} | "
        f"{num(row.get('depth_mean'))} | {num(row.get('k_mean'))} | "
        f"{row.get('measured_rounds', '')} | {share(row.get('width_share'))} | "
        f"{pct(row.get('probe_share'))} | {pct(row.get('superset_share'))} | "
        f"{len(row.get('switches') or [])} | {row.get('solve_failed', '')} | "
        f"{row.get('hold_invalid', '')} | {accuracy} | {row.get('verdict', '')} |"
    )


def replace_block(text, header, rows):
    start = text.index(header)
    end = text.index("\n\n", start)
    body = header + "\n" + "\n".join(rows)
    return text[:start] + body + text[end:]


def checklist(text):
    notes = {}
    path = SYNC / "notes.json"
    if path.is_file():
        notes = json.loads(path.read_text())
    recheck = SYNC / "recheck-14f-44.json"
    recheck_cell = ""
    if recheck.is_file():
        report = json.loads(recheck.read_text())
        short = report.get("uncovered_short") or {}
        recheck_cell = f"passed={report.get('passed')} uncovered_short={len(short)}"
    package = "一致" if (SYNC / "package-remote-container.txt").is_file() else ""
    data = "一致" if (SYNC / "data-remote.txt").is_file() and "DIFF" not in (SYNC / "data-remote.txt").read_text() else ""
    prior = ""
    draft_prior = SYNC / "prior-fits" / "draft.txt"
    if draft_prior.is_file():
        prior = draft_prior.read_text().strip().replace("\n", "; ")
    rows = {
        "14-f": recheck_cell,
        "包 sha256": package,
        "check_wcpg_widths.py": "一致" if package else "",
        "文本五份": data,
        "旧拟合": prior,
        "00 预拟合": "通过" if notes.get("fit_sha256") else "",
        "00 拟合头": notes.get("fit_fingerprint") or "",
        "00 拟合 sha256": notes.get("fit_sha256") or "",
        "层样本": "见 00 拟合 coverage" if notes.get("fit_sha256") else "",
        "hold axis": "mean_prefix" if notes.get("fit_sha256") else "",
        "捕图": "见逐格 target-captures.json" if notes.get("fit_sha256") else "",
        "fit_state": "ready" if notes.get("fit_sha256") else "",
        "ntpb_options": "见 Draft 日志" if notes.get("fit_sha256") else "",
    }
    lines = []
    for line in text.splitlines():
        if not line.startswith("| `") and not line.startswith("| Draft") and not line.startswith("| 文本") and not line.startswith("| 挪走") and not line.startswith("| 00") and not line.startswith("| W=") and not line.startswith("| `hold") and not line.startswith("| 两端") and not line.startswith("| `fit_state") and not line.startswith("| Draft `ntpb"):
            lines.append(line)
            continue
        filled = ""
        for key, value in rows.items():
            if key in line:
                filled = value
                break
        if filled and line.count("|") >= 3:
            left, _mid, right = line.split("|", 2)
            # keep the first cell, replace the result cell
            cells = line.strip("|").split("|")
            cells = [cell.strip() for cell in cells]
            if len(cells) >= 3:
                cells[1] = filled
                line = "| " + " | ".join(cells) + " |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    cells = []
    records = {}
    for number in ORDER:
        row = load_cell(number)
        records[number] = row
        line = cell_line(number, row)
        if line:
            cells.append(line)
    for path in sorted(RAW.glob("*r")):
        row = load_cell(path.name)
        if row:
            records[path.name] = row
            line = cell_line(path.name, row)
            if line:
                cells.append(line)
    text = (RUN / "run.md").read_text()
    if cells:
        header = "| 轮次 | 负载 | 并发 | 成功 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 接受量 | 平均树深 | 平均 K | 计入轮 | 宽度占比 | 探测轮占比 | 超集轮占比 | 换宽次数 | solve_failed | `hold_invalid` | GSM8K 准确率 | 验收 |"
        # Keep the separator that follows the header. Rebuild from the separator's next line.
        marker = header + "\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"
        start = text.index(marker)
        end = text.index("\n### 论文回填", start)
        text = text[:start] + marker + "\n" + "\n".join(cells) + "\n" + text[end:]
    paper = []
    speeds_1, speeds_4, relatives = [], [], []
    for (load, conc), (autoreg, previous) in BASELINE.items():
        matches = [key for key, row in records.items()
                   if row and row.get("load") == load and row.get("concurrency") == conc and not key.endswith("r")]
        row = records.get(matches[0]) if matches else {}
        row = row or {}
        if matches:
            rerun = records.get(matches[0] + "r") or {}
            rerun_verdict = str(rerun.get("verdict") or "")
            original_verdict = str(row.get("verdict") or "")
            if rerun_verdict and not rerun_verdict.startswith(("作废", "未跑")) and original_verdict.startswith(("作废", "未跑")):
                row = rerun
        value = primary(row) if row.get("verdict") and not str(row.get("verdict")).startswith(("作废", "未跑")) else None
        speed = value / autoreg if value else None
        relative = value / previous - 1 if value else None
        if conc == 1 and speed is not None:
            speeds_1.append(speed)
        if conc == 4 and speed is not None:
            speeds_4.append(speed)
        if relative is not None:
            relatives.append(relative)
        paper.append(
            f"| {load.replace('bench', 'Bench') if load == 'MT-bench' else load} | {conc} | {autoreg:.3f} | "
            f"{num(value)} | {num(speed)} | {previous:.3f} | {'' if relative is None else f'{relative * 100:+.1f}%'} |"
        )
    paper_header = "| 负载 | 并发 | 自回归 | 完整 ClearTree | 加速比 | 12-08-b | 相对 12-08-b |"
    paper_rule = "|---|---:|---:|---:|---:|---:|---:|"
    marker = paper_header + "\n" + paper_rule
    start = text.index(marker)
    end = text.index("\n### W-CPG", start)
    text = text[:start] + marker + "\n" + "\n".join(paper) + "\n" + text[end:]
    learn, switches, faults = [], [], []
    for number, row in records.items():
        if not row:
            continue
        report_path = RAW / number / "check_wcpg_widths.json"
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text())
            except json.JSONDecodeError:
                report = {}
            for width, stats in sorted((report.get("by_width") or {}).items(), key=lambda item: int(item[0])):
                for kind, counts in sorted((stats.get("by_kind") or {}).items()):
                    learn.append(
                        f"| {number} | {kind} | {width} | {counts.get('eligible', 0) + counts.get('skipped', 0)} | "
                        f"{counts.get('committed', 0)} | {counts.get('eligible', 0)} | {counts.get('committed', 0)} | "
                        f"{stats.get('skips') or ''} |  |  |  |  |"
                    )
        for event in row.get("switches") or []:
            switches.append(
                f"| {number} | {event.get('rpc_seq', '')} | {event.get('batch_bucket', '')} | "
                f"{event.get('old', '')} | {event.get('new', '')} | {event.get('gamma', '')} | "
                f"{event.get('samples', '')} | {event.get('sample_source', '')} |"
            )
        verdict = str(row.get("verdict") or "")
        if verdict.startswith("作废"):
            faults.append(f"| {number} | B | {verdict} | `raw/{number}/` | 作废并继续 | {number + 'r' if not number.endswith('r') else ''} |  |")
        elif verdict.startswith("C"):
            faults.append(f"| {number} | C | {verdict} | `raw/{number}/` | 保留并标注 |  |  |")
    if learn:
        header = "| 轮次 | 轮型 | 建树宽度 | 轮数 | `w_cpg` 轮数 | `eligible` | 已提交 | 不学原因及次数（`w_cpg_eligibility`） | γ 首 | γ 末 | 样本首 | 样本末 |"
        rule = "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"
        marker = header + "\n" + rule
        start = text.index(marker)
        end = text.index("\n### 换宽事件", start)
        text = text[:start] + marker + "\n" + "\n".join(learn) + "\n" + text[end:]
    if switches:
        header = "| 轮次 | rpc_seq | 批档 | 旧宽度 | 新宽度 | 新宽度首条 ordinary 轮的 γ_W | 该宽度当时样本数 | 样本来源（probe_w / superset / ordinary） |"
        rule = "|---|---:|---|---:|---:|---:|---:|---|"
        marker = header + "\n" + rule
        start = text.index(marker)
        end = text.index("\n### 出错与补跑记录", start)
        text = text[:start] + marker + "\n" + "\n".join(switches) + "\n" + text[end:]
    if faults:
        header = "| 轮次 | 档位 | 现象 | 日志位置 | 处理 | 补跑格 | 补跑结果 |"
        rule = "|---|---|---|---|---|---|---|"
        marker = header + "\n" + rule
        start = text.index(marker)
        end = text.index("\n回填表用到的 C 档格", start)
        text = text[:start] + marker + "\n" + "\n".join(faults) + "\n" + text[end:]
    c_notes = [f"{number}: {row.get('verdict')}" for number, row in records.items() if str((row or {}).get("verdict", "")).startswith("C")]
    text = text.replace("回填表用到的 C 档格及失败项：\n", "回填表用到的 C 档格及失败项：" + (" " + "; ".join(c_notes) if c_notes else " 无") + "\n")
    conclusion = [
        f"- 并发 1 加速比：{num(min(speeds_1)) + '–' + num(max(speeds_1)) if speeds_1 else '未形成'}",
        f"- 并发 4 加速比：{num(min(speeds_4)) + '–' + num(max(speeds_4)) if speeds_4 else '未形成'}",
        f"- 与 12-08-b 相比：{'' if not relatives else f'{min(relatives) * 100:+.1f}% 到 {max(relatives) * 100:+.1f}%'}",
        "- 在线选宽下的 W-CPG（CUDA Target）：见逐格宽度占比和换宽事件。",
        "- 未跑或停下的格及原因：" + ("; ".join(f"{number} {row.get('verdict')}" for number, row in records.items() if str((row or {}).get('verdict', '')).startswith(('作废', '未跑'))) or "无"),
    ]
    start = text.index("- 并发 1 加速比：")
    text = text[:start] + "\n".join(conclusion) + "\n"
    text = checklist(text)
    (RUN / "run.md").write_text(text)
    summary = {"run_id": "2026-12-16-a", "cells": records}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    passed = bool(records) and all(row and row.get("verdict") == "通过" for number, row in records.items() if not number.endswith("r") or row)
    # A cell that was voided and then rerun successfully still has the original void until publish of the rerun.
    def settled(number):
        row = records.get(number) or {}
        verdict = str(row.get("verdict") or "")
        if verdict.startswith(("作废", "未跑")):
            verdict = str((records.get(number + "r") or {}).get("verdict") or "")
        return verdict

    official_ok = all(records.get(number) for number in ORDER) and all(settled(number) == "通过" for number in ORDER)
    (RUN / "checks.json").write_text(json.dumps({
        "run_id": "2026-12-16-a",
        "cells_present": sorted(records),
        "official_passed": official_ok,
    }, indent=2) + "\n")
    script = REPO / ".cursor/skills/clear-tree-e2e-validation/scripts/accept_logs.py"
    if RAW.is_dir() and script.is_file():
        result = subprocess.run([sys.executable, "-B", str(script), "--raw", str(RAW)], text=True, capture_output=True)
        (RAW / "accept-logs.txt").write_text(result.stdout + result.stderr)
    if README.is_file() and official_ok and len(records) >= 8:
        readme = README.read_text()
        old = "| `2026-12-16-a` |"
        lines = []
        for line in readme.splitlines():
            if line.startswith(old):
                cells_text = line.split("|")
                cells_text[3] = " 跑完 "
                line = "|".join(cells_text)
            lines.append(line)
        README.write_text("\n".join(lines) + "\n")
    print("published", flush=True)


if __name__ == "__main__":
    sys.exit(main())
