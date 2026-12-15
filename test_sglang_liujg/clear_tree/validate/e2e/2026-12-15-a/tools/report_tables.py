#!/usr/bin/env python3
"""Fill this run's result tables from per-cell metrics. Does not edit 事先."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
SYNC = RAW / "sync"
META = json.loads((RUN / "meta.json").read_text())
RUN_MD = RUN / "run.md"
INDEX = RUN.parent / "README.md"

LABEL = {
    "gsm8k": "GSM8K",
    "alpaca": "Alpaca",
    "mtbench": "MT-bench",
    "humaneval": "HumanEval",
}
PAPER = {
    ("Qwen3-0.6B/32B", "MT-Bench"): (68.90, 186.11),
    ("Qwen3-0.6B/32B", "Alpaca"): (66.36, 179.60),
    ("Qwen3-0.6B/32B", "GSM8K"): (95.47, 237.39),
    ("Qwen3-0.6B/32B", "HumanEval"): (78.88, 202.10),
    ("Qwen2.5-0.5B/14B", "MT-Bench"): (94.52, 242.65),
    ("Qwen2.5-0.5B/14B", "Alpaca"): (88.04, 225.28),
    ("Qwen2.5-0.5B/14B", "GSM8K"): (124.11, 280.43),
    ("Qwen2.5-0.5B/14B", "HumanEval"): (130.54, 334.71),
}
PAPER_NAME = {"mtbench": "MT-Bench", "alpaca": "Alpaca", "gsm8k": "GSM8K", "humaneval": "HumanEval"}


def _load(segment, trial):
    root = RAW / segment / trial
    metrics = root / "metrics.json"
    void = root / "void.json"
    if metrics.is_file():
        return json.loads(metrics.read_text())
    if void.is_file():
        return json.loads(void.read_text())
    return None


def chosen(segment, trial):
    rerun = _load(segment, f"{trial}r")
    original = _load(segment, trial)
    if rerun and rerun.get("decode_tok_s") is not None:
        return rerun, f"{trial}r"
    if original and original.get("decode_tok_s") is not None:
        return original, trial
    if rerun:
        return rerun, f"{trial}r"
    return original, trial


def num(value, digits=2):
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def pct(value):
    if value is None:
        return ""
    return f"{100 * float(value):.1f}%"


def width_text(share):
    if not isinstance(share, dict) or not share:
        return ""
    parts = []
    for key in sorted(share, key=lambda item: int(item)):
        parts.append(f"{key}:{100 * float(share[key]):.1f}%")
    return " ".join(parts)


def cell_row(segment, spec, row):
    dataset = spec["dataset"]
    conc = int(spec["concurrency"])
    accuracy = "—"
    if dataset == "gsm8k":
        accuracy = ""
        if isinstance(row, dict) and isinstance(row.get("accuracy"), dict):
            accuracy = num(row["accuracy"].get("accuracy"), 4)
    if not isinstance(row, dict):
        verdict = "未跑"
        values = [""] * 12
    elif row.get("decode_tok_s") is None:
        verdict = row.get("verdict") or "未跑"
        values = [""] * 12
    else:
        verdict = row.get("verdict") or ""
        switches = row.get("switches") or []
        values = [
            num(row.get("decode_tok_s")),
            num(row.get("output_tok_s")),
            num(row.get("round_tok_s")),
            num(row.get("accepted_mean")),
            num(row.get("depth_mean")),
            num(row.get("k_mean")),
            "" if row.get("measured_rounds") is None else str(row["measured_rounds"]),
            width_text(row.get("width_share")),
            pct(row.get("probe_share")),
            pct(row.get("superset_share")),
            str(len(switches)),
            "" if row.get("solve_failed") is None else str(row["solve_failed"]),
        ]
    body = " | ".join(values)
    return (
        f"| {segment} | {spec['trial']} | {LABEL[dataset]} | {conc} | {body} | {accuracy} | {verdict} |"
    )


def learning_rows():
    lines = []
    for spec in META["trials"]:
        segment, trial = spec["segment"], spec["trial"]
        _row, used = chosen(segment, trial)
        path = RAW / segment / used / "check_wcpg_widths.json"
        if not path.is_file():
            continue
        try:
            report = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for width, stats in sorted((report.get("by_width") or {}).items(), key=lambda item: int(item[0])):
            before = stats.get("before") or [None, None, None, None]
            after = stats.get("after") or [None, None, None, None]
            skips = stats.get("skips") or {}
            skip_text = ", ".join(f"{key}:{count}" for key, count in sorted(skips.items())) or "—"
            kinds = stats.get("by_kind") or {}
            if not kinds:
                kinds = {"—": {"eligible": stats.get("eligible", 0), "committed": stats.get("committed", 0), "skipped": 0}}
            for kind, counts in sorted(kinds.items()):
                rounds = int(counts.get("eligible") or 0) + int(counts.get("skipped") or 0)
                lines.append(
                    f"| {segment} | {used} | {kind} | {width} | {rounds} | {rounds} | "
                    f"{counts.get('eligible', 0)} | {counts.get('committed', 0)} | {skip_text} | "
                    f"{num(before[0], 4)} | {num(after[0], 4)} | {before[3] if len(before) > 3 else ''} | "
                    f"{after[3] if len(after) > 3 else ''} |"
                )
    if not lines:
        lines.append("|  |  |  |  |  |  |  |  |  |  |  |  |")
    return lines


def switch_rows():
    lines = []
    for spec in META["trials"]:
        row, used = chosen(spec["segment"], spec["trial"])
        if not isinstance(row, dict):
            continue
        for event in row.get("switches") or []:
            lines.append(
                f"| {spec['segment']} | {used} | {event.get('rpc_seq', '')} | {event.get('batch_bucket', '')} | "
                f"{event.get('old', '')} | {event.get('new', '')} | {num(event.get('gamma'), 4)} | "
                f"{event.get('samples', '')} | {event.get('sample_source') or ''} |"
            )
    if not lines:
        lines.append("|  |  |  |  |  |  |  |  |  |")
    return lines


def fault_rows():
    lines = []
    notes = []
    for spec in META["trials"]:
        segment, trial = spec["segment"], spec["trial"]
        original = _load(segment, trial)
        rerun = _load(segment, f"{trial}r")
        if isinstance(original, dict) and str(original.get("verdict", "")).startswith("作废"):
            outcome = "未跑"
            if isinstance(rerun, dict) and rerun.get("decode_tok_s") is not None:
                outcome = rerun.get("verdict") or "有结果"
            elif isinstance(rerun, dict):
                outcome = rerun.get("verdict") or "作废"
            lines.append(
                f"| {segment} | {trial} | B | {original.get('verdict', '')} | "
                f"`raw/{segment}/{trial}/` | 作废并继续 | {trial}r | {outcome} |"
            )
        used, name = chosen(segment, trial)
        if isinstance(used, dict) and str(used.get("verdict", "")).startswith("C："):
            lines.append(
                f"| {segment} | {name} | C | {used['verdict']} | `raw/{segment}/{name}/` | 保留并标注 | — | — |"
            )
            notes.append(f"{segment} {name}：{used['verdict']}")
        if isinstance(used, dict) and used.get("target_start"):
            lines.append(
                f"| {segment} | {name} | B | Target 第 {used['target_start']} 次启动 | "
                f"`raw/{segment}/{name}/` | 重启 Target 后继续 | — | — |"
            )
    for segment in ("q3", "q25"):
        note = RAW / segment / "segment-stop.txt"
        if note.is_file():
            lines.append(
                f"| {segment} | — | A | {note.read_text().strip()} | `raw/{segment}/segment-stop.txt` | 停段 | — | — |"
            )
    if not lines:
        lines.append("|  |  |  |  |  |  |  |  |")
    return lines, notes


def primary(row, concurrency):
    if not isinstance(row, dict):
        return None
    key = "decode_tok_s" if int(concurrency) == 1 else "output_tok_s"
    value = row.get(key)
    return None if value is None else float(value)


def paper_line(model, dataset, left, right):
    base_left, base_right = PAPER[(model, dataset)]

    def rel(value, base):
        if value is None:
            return ""
        return f"{100 * (value / base - 1):+.1f}%"

    return (
        f"| {model} | {dataset} | {num(left)} | {base_left:.2f} | {rel(left, base_left)} | "
        f"{num(right)} | {base_right:.2f} | {rel(right, base_right)} |"
    )


def replace_prefixed(text, prefix, replacement):
    lines = []
    for line in text.splitlines():
        if line.startswith(prefix):
            lines.append(replacement)
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def replace_block(text, heading, following, rows):
    start = text.index(heading)
    end = text.index(following, start)
    section = text[start:end]
    header_end = section.index("\n", section.index("|---"))
    rebuilt = section[: header_end + 1] + "\n" + "\n".join(rows) + "\n\n"
    return text[:start] + rebuilt + text[end:]


def receipt_cell(segment):
    parts = []
    for role in ("draft", "target"):
        path = SYNC / f"prior-fits-{segment}-{role}.txt"
        if not path.is_file():
            return ""
        body = " ".join(line.strip() for line in path.read_text().splitlines())
        parts.append(f"{role}: {body}")
    return "; ".join(parts)


def header_cell(segment):
    path = RAW / segment / "00" / "fit-header.json"
    if not path.is_file():
        return ""
    header = json.loads(path.read_text())
    return (
        f"widths={header.get('widths')} ks={header.get('ks')} "
        f"max_depth={header.get('max_depth')} fingerprint={header.get('fingerprint')}"
    )


def sha_cell(segment):
    path = RAW / segment / "clear_tree_fit.json.sha256"
    if path.is_file():
        return path.read_text().split()[0]
    alt = RAW / segment / "00" / "clear_tree_fit.json.sha256"
    if alt.is_file():
        return alt.read_text().split()[0]
    return ""


def publish():
    measured = []
    errors = []
    text = RUN_MD.read_text()
    by_key = {}
    for spec in META["trials"]:
        row, used = chosen(spec["segment"], spec["trial"])
        by_key[(spec["segment"], spec["dataset"], int(spec["concurrency"]))] = row
        prefix = f"| {spec['segment']} | {spec['trial']} | {LABEL[spec['dataset']]} | {spec['concurrency']} |"
        text = replace_prefixed(text, prefix, cell_row(spec["segment"], spec, row))
        if not isinstance(row, dict) or row.get("decode_tok_s") is None:
            errors.append(f"{spec['segment']} {spec['trial']} has no measured client result")
        elif str(row.get("verdict", "")).startswith("C："):
            errors.append(f"{spec['segment']} {used} {row['verdict']}")
        else:
            measured.append(row)
        rerun = _load(spec["segment"], f"{spec['trial']}r")
        if isinstance(rerun, dict) and rerun.get("decode_tok_s") is not None:
            extra = cell_row(spec["segment"], {**spec, "trial": f"{spec['trial']}r"}, rerun)
            if extra not in text:
                text = text.replace(cell_row(spec["segment"], spec, row) + "\n",
                                    cell_row(spec["segment"], spec, row) + "\n" + extra + "\n", 1)
    manifests = [SYNC / "draft.manifest", SYNC / "npu.manifest"]
    if all(path.is_file() for path in manifests) and manifests[0].read_text() == manifests[1].read_text():
        text = replace_prefixed(
            text,
            "| 工作区与 NPU 容器 ClearTree 包 sha256 一致",
            "| 工作区与 NPU 容器 ClearTree 包 sha256 一致（`d244682770`） | 通过 | `raw/sync/draft.manifest` 与 `npu.manifest` 相同 |",
        )
    prefit_lines = {
        "| 挪走的旧拟合": f"| 挪走的旧拟合（sha256 或 `ABSENT`） | {receipt_cell('q3')} | {receipt_cell('q25')} |",
        "| `prefit driver finished": (
            "| `prefit driver finished state=ready`、Draft 只写一次拟合 | "
            f"{'见 `raw/q3/00/`' if (RAW / 'q3' / '00' / 'fit-header.json').is_file() else ''} | "
            f"{'见 `raw/q25/00/`' if (RAW / 'q25' / '00' / 'fit-header.json').is_file() else ''} |"
        ),
        "| 拟合头": f"| 拟合头：`widths`、`ks`、`max_depth`、指纹 | {header_cell('q3')} | {header_cell('q25')} |",
        "| 拟合 sha256": f"| 拟合 sha256（段内每格前后不变） | {sha_cell('q3')} | {sha_cell('q25')} |",
    }
    for prefix, line in prefit_lines.items():
        text = replace_prefixed(text, prefix, line)
    text = replace_block(text, "### W-CPG 学习", "### 换宽事件", learning_rows())
    text = replace_block(text, "### 换宽事件", "### 出错与补跑记录", switch_rows())
    faults, notes = fault_rows()
    text = replace_block(text, "### 出错与补跑记录", "回填表用到的 C 档格", faults)
    note_line = "回填表用到的 C 档格及失败项：" + (" " + "；".join(notes) if notes else "")
    text = replace_prefixed(text, "回填表用到的 C 档格及失败项：", note_line)
    for model in META["models"]:
        for dataset in ("mtbench", "alpaca", "gsm8k", "humaneval"):
            left = primary(by_key.get((model["id"], dataset, 1)), 1)
            right = primary(by_key.get((model["id"], dataset, 4)), 4)
            paper_dataset = PAPER_NAME[dataset]
            prefix = f"| {model['label']} | {paper_dataset} |"
            text = replace_prefixed(text, prefix, paper_line(model["label"], paper_dataset, left, right))
    conclusions = []
    for model in META["models"]:
        bits = []
        for dataset in ("mtbench", "alpaca", "gsm8k", "humaneval"):
            left = primary(by_key.get((model["id"], dataset, 1)), 1)
            right = primary(by_key.get((model["id"], dataset, 4)), 4)
            bits.append(f"{PAPER_NAME[dataset]} 并发 1 {num(left) or '未跑'}，并发 4 {num(right) or '未跑'}")
        conclusions.append(f"- {model['label']}：" + "；".join(bits))
    conclusions.append("- 在线选宽下的 W-CPG（两段）：逐格 γ 与换宽见上面两张表。")
    stopped = []
    for segment in ("q3", "q25"):
        note = RAW / segment / "segment-stop.txt"
        if note.is_file():
            stopped.append(f"{segment}：{note.read_text().strip()}")
    missing = [f"{spec['segment']} {spec['trial']}" for spec in META["trials"]
               if not isinstance(by_key.get((spec["segment"], spec["dataset"], spec["concurrency"])), dict)
               or by_key[(spec["segment"], spec["dataset"], spec["concurrency"])].get("decode_tok_s") is None]
    conclusions.append("- 未跑或停下的格及原因：" + ("；".join(stopped + missing) if stopped or missing else "无"))
    marker = "### 结论\n"
    text = text[: text.index(marker)] + marker + "\n" + "\n".join(conclusions) + "\n"
    RUN_MD.write_text(text)
    passed = not errors and len(measured) == len(META["trials"])
    summary = {"run_id": META["run_id"], "passed": passed, "trials": measured, "errors": errors}
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(measured)}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
    if INDEX.is_file():
        body = INDEX.read_text()
        old = "| `2026-12-15-a` |"
        if old in body:
            line = body.split(old, 1)[1].split("\n", 1)[0]
            status = "跑完" if passed else ("停在 " + "、".join(stopped or missing or ["未完成"]))
            replaced = line
            for token in ("未跑", "未完成"):
                if token in replaced:
                    replaced = replaced.replace(token, status, 1)
                    break
            else:
                # Already has a later status; leave the result cell to the first publish only when it still says 未跑.
                replaced = line
            INDEX.write_text(body.replace(old + line, old + replaced, 1))
    if not passed:
        raise SystemExit("result tables recorded; acceptance still open: " + "; ".join(errors[:8]))


if __name__ == "__main__":
    publish()
