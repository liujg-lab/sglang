#!/usr/bin/env python3
"""Fill this run's result tables. Does not edit 事先."""
import json
from pathlib import Path

from table_metrics import legacy_smart_rounds

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
SYNC = RAW / "sync"
META = json.loads((RUN / "meta.json").read_text())
RUN_MD = RUN / "run.md"
INDEX = RUN.parent / "README.md"
TEMPLATE_CHECK = RUN.parents[1] / "_template" / "tools" / "check_wcpg_widths.py"

LABEL = {
    "gsm8k": "GSM8K",
    "alpaca": "Alpaca",
    "mtbench": "MT-Bench",
    "humaneval": "HumanEval",
    "rsteller": "RSTeller",
    "watercaption": "WaterCaption",
}
# Published baselines other than SMART. ClearTree and the old SMART column stay in run.md.
BASELINE = {
    ("Qwen3-VL-2B/32B", "MT-Bench", 1): (("序列投机", 32.64), ("EAGLE-2", 49.47), ("OPT-Tree", 70.28)),
    ("Qwen3-VL-2B/32B", "Alpaca", 1): (("序列投机", 31.26), ("EAGLE-2", 48.64), ("OPT-Tree", 67.40)),
    ("Qwen3-VL-2B/32B", "GSM8K", 1): (("序列投机", 49.56), ("EAGLE-2", 61.11), ("OPT-Tree", 87.14)),
    ("Qwen3-VL-2B/32B", "HumanEval", 1): (("序列投机", 47.78), ("EAGLE-2", 61.77), ("OPT-Tree", 91.29)),
    ("Qwen3-VL-2B/32B", "RSTeller", 1): (("序列投机", 25.85), ("EAGLE-2", 43.22), ("OPT-Tree", 59.58)),
    ("Qwen3-VL-2B/32B", "WaterCaption", 1): (("序列投机", 26.73), ("EAGLE-2", 42.94), ("OPT-Tree", 55.95)),
    ("Qwen3-0.6B/32B", "MT-Bench", 1): (("序列投机", 32.59), ("EAGLE-2", 50.54), ("OPT-Tree", 69.02)),
    ("Qwen3-0.6B/32B", "Alpaca", 1): (("序列投机", 31.23), ("EAGLE-2", 48.72), ("OPT-Tree", 66.39)),
    ("Qwen3-0.6B/32B", "GSM8K", 1): (("序列投机", 46.47), ("EAGLE-2", 64.36), ("OPT-Tree", 90.56)),
    ("Qwen3-0.6B/32B", "HumanEval", 1): (("序列投机", 36.58), ("EAGLE-2", 56.75), ("OPT-Tree", 76.82)),
    ("Qwen2.5-0.5B/14B", "MT-Bench", 1): (("序列投机", 48.86), ("EAGLE-2", 70.38), ("OPT-Tree", 90.56)),
    ("Qwen2.5-0.5B/14B", "Alpaca", 1): (("序列投机", 44.12), ("EAGLE-2", 64.13), ("OPT-Tree", 82.43)),
    ("Qwen2.5-0.5B/14B", "GSM8K", 1): (("序列投机", 67.22), ("EAGLE-2", 90.12), ("OPT-Tree", 118.03)),
    ("Qwen2.5-0.5B/14B", "HumanEval", 1): (("序列投机", 69.58), ("EAGLE-2", 92.62), ("OPT-Tree", 124.36)),
    ("Qwen3-VL-2B/32B", "MT-Bench", 4): (("序列投机", 89.00), ("EAGLE-2", 153.58), ("OPT-Tree", 147.41)),
    ("Qwen3-VL-2B/32B", "Alpaca", 4): (("序列投机", 85.47), ("EAGLE-2", 149.06), ("OPT-Tree", 143.35)),
    ("Qwen3-VL-2B/32B", "GSM8K", 4): (("序列投机", 135.23), ("EAGLE-2", 178.18), ("OPT-Tree", 163.99)),
    ("Qwen3-VL-2B/32B", "HumanEval", 4): (("序列投机", 131.31), ("EAGLE-2", 196.67), ("OPT-Tree", 182.90)),
    ("Qwen3-VL-2B/32B", "RSTeller", 4): (("序列投机", 68.45), ("EAGLE-2", 127.03), ("OPT-Tree", 133.93)),
    ("Qwen3-VL-2B/32B", "WaterCaption", 4): (("序列投机", 64.68), ("EAGLE-2", 100.15), ("OPT-Tree", 88.39)),
    ("Qwen3-0.6B/32B", "MT-Bench", 4): (("序列投机", 88.63), ("EAGLE-2", 153.49), ("OPT-Tree", 148.17)),
    ("Qwen3-0.6B/32B", "Alpaca", 4): (("序列投机", 87.46), ("EAGLE-2", 154.28), ("OPT-Tree", 147.23)),
    ("Qwen3-0.6B/32B", "GSM8K", 4): (("序列投机", 128.16), ("EAGLE-2", 190.79), ("OPT-Tree", 162.93)),
    ("Qwen3-0.6B/32B", "HumanEval", 4): (("序列投机", 98.14), ("EAGLE-2", 171.05), ("OPT-Tree", 153.57)),
    ("Qwen2.5-0.5B/14B", "MT-Bench", 4): (("序列投机", 139.27), ("EAGLE-2", 212.00), ("OPT-Tree", 197.92)),
    ("Qwen2.5-0.5B/14B", "Alpaca", 4): (("序列投机", 130.70), ("EAGLE-2", 194.83), ("OPT-Tree", 188.41)),
    ("Qwen2.5-0.5B/14B", "GSM8K", 4): (("序列投机", 178.40), ("EAGLE-2", 252.73), ("OPT-Tree", 204.51)),
    ("Qwen2.5-0.5B/14B", "HumanEval", 4): (("序列投机", 196.13), ("EAGLE-2", 284.79), ("OPT-Tree", 233.64)),
}
CLEAR = {
    ("Qwen3-VL-2B/32B", "MT-Bench", 4): 192.82,
    ("Qwen3-VL-2B/32B", "Alpaca", 4): 187.73,
    ("Qwen3-VL-2B/32B", "GSM8K", 4): 224.37,
    ("Qwen3-VL-2B/32B", "HumanEval", 4): 262.00,
    ("Qwen3-VL-2B/32B", "RSTeller", 4): 166.34,
    ("Qwen3-VL-2B/32B", "WaterCaption", 4): 117.40,
    ("Qwen3-0.6B/32B", "MT-Bench", 4): 191.65,
    ("Qwen3-0.6B/32B", "Alpaca", 4): 186.24,
    ("Qwen3-0.6B/32B", "GSM8K", 4): 244.61,
    ("Qwen3-0.6B/32B", "HumanEval", 4): 210.87,
    ("Qwen2.5-0.5B/14B", "MT-Bench", 4): 253.64,
    ("Qwen2.5-0.5B/14B", "Alpaca", 4): 236.29,
    ("Qwen2.5-0.5B/14B", "GSM8K", 4): 291.12,
    ("Qwen2.5-0.5B/14B", "HumanEval", 4): 351.44,
    ("Qwen3-VL-2B/32B", "MT-Bench", 1): 73.34,
    ("Qwen3-VL-2B/32B", "Alpaca", 1): 69.81,
    ("Qwen3-VL-2B/32B", "GSM8K", 1): 96.33,
    ("Qwen3-VL-2B/32B", "HumanEval", 1): 98.15,
    ("Qwen3-VL-2B/32B", "RSTeller", 1): 61.37,
    ("Qwen3-VL-2B/32B", "WaterCaption", 1): 57.13,
    ("Qwen3-0.6B/32B", "MT-Bench", 1): 70.73,
    ("Qwen3-0.6B/32B", "Alpaca", 1): 68.86,
    ("Qwen3-0.6B/32B", "GSM8K", 1): 97.59,
    ("Qwen3-0.6B/32B", "HumanEval", 1): 80.58,
    ("Qwen2.5-0.5B/14B", "MT-Bench", 1): 97.56,
    ("Qwen2.5-0.5B/14B", "Alpaca", 1): 88.65,
    ("Qwen2.5-0.5B/14B", "GSM8K", 1): 127.72,
    ("Qwen2.5-0.5B/14B", "HumanEval", 1): 133.05,
}
OLD_SMART = {
    ("Qwen3-VL-2B/32B", "MT-Bench", 4): 171.76,
    ("Qwen3-VL-2B/32B", "Alpaca", 4): 164.21,
    ("Qwen3-VL-2B/32B", "GSM8K", 4): 196.28,
    ("Qwen3-VL-2B/32B", "HumanEval", 4): 218.80,
    ("Qwen3-VL-2B/32B", "RSTeller", 4): 147.52,
    ("Qwen3-VL-2B/32B", "WaterCaption", 4): 106.99,
    ("Qwen3-0.6B/32B", "MT-Bench", 4): 170.01,
    ("Qwen3-0.6B/32B", "Alpaca", 4): 168.97,
    ("Qwen3-0.6B/32B", "GSM8K", 4): 205.67,
    ("Qwen3-0.6B/32B", "HumanEval", 4): 184.01,
    ("Qwen2.5-0.5B/14B", "MT-Bench", 4): 214.59,
    ("Qwen2.5-0.5B/14B", "Alpaca", 4): 196.96,
    ("Qwen2.5-0.5B/14B", "GSM8K", 4): 261.92,
    ("Qwen2.5-0.5B/14B", "HumanEval", 4): 303.71,
    ("Qwen3-VL-2B/32B", "MT-Bench", 1): 62.95,
    ("Qwen3-VL-2B/32B", "Alpaca", 1): 60.09,
    ("Qwen3-VL-2B/32B", "GSM8K", 1): 82.85,
    ("Qwen3-VL-2B/32B", "HumanEval", 1): 84.91,
    ("Qwen3-VL-2B/32B", "RSTeller", 1): 52.26,
    ("Qwen3-VL-2B/32B", "WaterCaption", 1): 49.42,
    ("Qwen3-0.6B/32B", "MT-Bench", 1): 60.87,
    ("Qwen3-0.6B/32B", "Alpaca", 1): 59.08,
    ("Qwen3-0.6B/32B", "GSM8K", 1): 78.16,
    ("Qwen3-0.6B/32B", "HumanEval", 1): 65.69,
    ("Qwen2.5-0.5B/14B", "MT-Bench", 1): 80.06,
    ("Qwen2.5-0.5B/14B", "Alpaca", 1): 72.28,
    ("Qwen2.5-0.5B/14B", "GSM8K", 1): 106.82,
    ("Qwen2.5-0.5B/14B", "HumanEval", 1): 112.62,
}
ANCHOR = {
    "vl": ("07", 262.00),
    "q3": ("34", 210.87),
    "q25": ("43", 351.44),
}
MISMATCH = (
    (1, "humaneval", "HumanEval", ("08", "11"), ("09", "10")),
    (1, "gsm8k", "GSM8K", ("12", "15"), ("13", "14")),
    (4, "humaneval", "HumanEval", ("16", "19"), ("17", "18")),
    (4, "gsm8k", "GSM8K", ("20", "23"), ("21", "22")),
)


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
    if rerun and rerun.get("decode_tok_s") is not None and not str(rerun.get("verdict", "")).startswith("作废"):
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


def rel(value, base):
    if value is None or not base:
        return ""
    return f"{100 * (float(value) / float(base) - 1):+.1f}%"


def primary(row, concurrency):
    if not isinstance(row, dict):
        return None
    key = "decode_tok_s" if int(concurrency) == 1 else "output_tok_s"
    value = row.get(key)
    return None if value is None else float(value)


def mean(values):
    kept = [value for value in values if value is not None]
    if len(kept) != len(values) or not kept:
        return None
    return sum(kept) / len(kept)


def replace_prefixed(text, prefix, replacement):
    lines = []
    found = False
    for line in text.splitlines():
        if not found and line.startswith(prefix):
            lines.append(replacement)
            found = True
        else:
            lines.append(line)
    if not found:
        raise RuntimeError(f"missing result row {prefix!r}")
    return "\n".join(lines) + "\n"


def replace_block(text, heading, following, rows):
    start = text.index(heading)
    end = text.index(following, start)
    section = text[start:end]
    header_end = section.index("\n", section.index("|---"))
    rebuilt = section[: header_end + 1] + "\n" + "\n".join(rows) + "\n\n"
    return text[:start] + rebuilt + text[end:]


def cell_line(spec, row):
    dataset = LABEL[spec["dataset"]]
    accuracy = ""
    if spec["dataset"] == "gsm8k" and isinstance(row, dict) and isinstance(row.get("accuracy"), dict):
        accuracy = num(row["accuracy"].get("accuracy"), 4)
    if not isinstance(row, dict):
        verdict, values = "未跑", [""] * 9
    elif row.get("decode_tok_s") is None:
        verdict, values = row.get("verdict") or "未跑", [""] * 9
    else:
        verdict = row.get("verdict") or ""
        values = [
            num(row.get("decode_tok_s")),
            num(row.get("output_tok_s")),
            num(row.get("round_tok_s")),
            num(row.get("accepted_mean")),
            num(row.get("depth_mean")),
            num(row.get("k_mean")),
            num(row.get("price_ms_mean")),
            "" if row.get("measured_rounds") is None else str(row["measured_rounds"]),
            "" if row.get("output_tokens") is None else str(row["output_tokens"]),
        ]
    body = " | ".join(values)
    return (
        f"| {spec['trial']} | {spec['segment']} | {spec['config']} | {dataset} | "
        f"{spec['concurrency']} | {body} | {accuracy} | {verdict} |"
    )


def fastest(model, dataset, conc, smart):
    options = list(BASELINE[(model, dataset, conc)])
    if smart is not None:
        options.append(("SMART 本场", smart))
    name, value = max(options, key=lambda item: item[1])
    clear = CLEAR[(model, dataset, conc)]
    change = clear / value - 1
    shown = "分不开" if abs(change) <= 0.02 else f"{100 * change:+.1f}%"
    return f"{name} {value:.2f}", shown


def group_gap(values):
    center = mean(values)
    if center in (None, 0):
        return None
    return abs(values[0] - values[1]) / center


def loss(fixed, online):
    if fixed is None or online in (None, 0):
        return None
    return 1 - fixed / online


def separable(fixed, online, within, threshold):
    if None in (fixed, online) or within is None:
        return None
    mid = (fixed + online) / 2
    if mid == 0:
        return None
    spread = abs(online - fixed) / mid
    return spread > max(within, threshold)


def receipt_cell(segment):
    parts = []
    for role in ("draft", "target"):
        path = SYNC / f"prior-fits-{segment}-{role}.txt"
        if not path.is_file():
            return ""
        body = " ".join(line.strip() for line in path.read_text().splitlines() if line.strip())
        parts.append(f"{role}: {body}")
    return "; ".join(parts)


def header_cell(segment):
    path = RAW / segment / "00" / "fit-header.json"
    if not path.is_file():
        return ""
    header = json.loads(path.read_text())
    return (
        f"{header.get('sha256', '')[:12]} widths={header.get('widths')} "
        f"ks={header.get('ks')} max_depth={header.get('max_depth')} "
        f"fingerprint={header.get('fingerprint')}"
    )


def capture_cell(segment):
    path = RAW / segment / "target-captures.json"
    ready = RAW / segment / "reuse-ready.json"
    if not path.is_file():
        return ""
    batches = sorted({int(item[0]) for item in json.loads(path.read_text())})
    state = ""
    if ready.is_file():
        payload = json.loads(ready.read_text())
        states = payload.get("states") or {}
        state = " ".join(
            f"TP{rank}:{item.get('state')}/{item.get('reason')}"
            for rank, item in sorted(states.items())
        )
        if payload.get("prefit_started") or payload.get("wrote_fit_file") or payload.get("need_prefit"):
            state += " prefit-seen"
    return f"bs={batches} {state}".strip()


def publish():
    text = RUN_MD.read_text()
    by_trial = {}
    errors = []
    measured = []
    used_name = {}
    for spec in META["trials"]:
        row, used = chosen(spec["segment"], spec["trial"])
        by_trial[spec["trial"]] = row
        used_name[spec["trial"]] = used
        prefix = f"| {spec['trial']} | {spec['segment']} | {spec['config']} | {LABEL[spec['dataset']]} | {spec['concurrency']} |"
        filled = cell_line(spec, row)
        text = replace_prefixed(text, prefix, filled)
        rerun = _load(spec["segment"], f"{spec['trial']}r")
        if isinstance(rerun, dict):
            extra = cell_line({**spec, "trial": f"{spec['trial']}r"}, rerun)
            text = text.replace(filled + "\n", filled + "\n" + extra + "\n", 1)
        if not isinstance(row, dict) or row.get("decode_tok_s") is None:
            errors.append(f"{spec['segment']} {spec['trial']} has no measured client result")
        elif str(row.get("verdict", "")).startswith("C："):
            errors.append(f"{spec['segment']} {used} {row['verdict']}")
            measured.append(row)
        elif str(row.get("verdict", "")).startswith("作废"):
            errors.append(f"{spec['segment']} {used} {row['verdict']}")
        else:
            measured.append(row)

    manifests = [SYNC / "draft.manifest", SYNC / "npu.manifest"]
    if all(path.is_file() for path in manifests) and manifests[0].read_text() == manifests[1].read_text():
        text = replace_prefixed(
            text,
            "| 工作区与 NPU 容器 ClearTree 包 sha256 一致",
            "| 工作区与 NPU 容器 ClearTree 包 sha256 一致（包字节同 `7de98c5c5e`，门禁认 HEAD `2193163a0`） | 通过 | `raw/sync/draft.manifest` 与 `npu.manifest` 相同 |",
        )
    local_check = RUN / "tools" / "check_wcpg_widths.py"
    if local_check.is_file() and TEMPLATE_CHECK.is_file():
        import hashlib
        same = hashlib.sha256(local_check.read_bytes()).hexdigest() == hashlib.sha256(TEMPLATE_CHECK.read_bytes()).hexdigest()
        text = replace_prefixed(
            text,
            "| `tools/check_wcpg_widths.py`",
            "| `tools/check_wcpg_widths.py` 与 `_template/tools/` 的 sha256 一致 | "
            + ("通过" if same else "不一致") + " | 本场 tools 与模板 |",
        )
    segments = [model["id"] for model in META["models"]]
    text = replace_prefixed(
        text,
        "| 挪走的旧拟合",
        "| 挪走的旧拟合（sha256 或 `ABSENT`） | " + " | ".join(receipt_cell(segment) for segment in segments) + " |",
    )
    text = replace_prefixed(
        text,
        "| 装入拟合的来源路径和 sha256",
        "| 装入拟合的来源路径和 sha256 | " + " | ".join(
            f"`{model['fit_sha256'][:12]}`" for model in META["models"]
        ) + " |",
    )
    text = replace_prefixed(
        text,
        "| 拟合头",
        "| 拟合头：`widths`、`ks`、`max_depth`、指纹 | " + " | ".join(header_cell(segment) for segment in segments) + " |",
    )
    text = replace_prefixed(
        text,
        "| Target 捕图",
        "| Target 捕图 batch 1/2/4 与图预热 | " + " | ".join(capture_cell(segment) for segment in segments) + " |",
    )
    text = replace_prefixed(
        text,
        "| `fit_state` ready",
        "| `fit_state` ready，无 prefit / wrote fit file / need_prefit | " + " | ".join(capture_cell(segment) for segment in segments) + " |",
    )

    for segment, (trial, old) in ANCHOR.items():
        row = by_trial.get(trial)
        value = primary(row, 4)
        change = None if value is None else value / old - 1
        inside = "" if change is None else ("是" if abs(change) <= 0.02 else "否")
        text = replace_prefixed(
            text,
            f"| {segment} | {trial} |",
            f"| {segment} | {trial} | `2026-12-14-f` 的 46 | {old:.2f} | {num(value)} | {rel(value, old)} | {inside} |"
            if segment == "vl" else
            f"| {segment} | {trial} | `2026-12-15-a` {segment} 的 08 | {old:.2f} | {num(value)} | {rel(value, old)} | {inside} |",
        )

    smart_rows = [spec for spec in META["trials"] if spec["config"] == "S"]
    for spec in smart_rows:
        model = next(item["label"] for item in META["models"] if item["id"] == spec["segment"])
        dataset = LABEL[spec["dataset"]]
        conc = int(spec["concurrency"])
        value = primary(by_trial.get(spec["trial"]), conc)
        old = OLD_SMART[(model, dataset, conc)]
        name, shown = fastest(model, dataset, conc, value)
        prefix = f"| {model} | {dataset} | {spec['trial']} |"
        text = replace_prefixed(
            text,
            prefix,
            f"| {model} | {dataset} | {spec['trial']} | {old:.2f} | {num(value)} | {rel(value, old)} | "
            f"{CLEAR[(model, dataset, conc)]:.2f} | {name} | {shown} |",
        )

    legacy = legacy_smart_rounds()
    compare = []
    for spec in smart_rows:
        row = by_trial.get(spec["trial"]) or {}
        old = legacy.get((spec["segment"], spec["dataset"], int(spec["concurrency"])), {})
        compare.append(
            f"| {spec['trial']} | {spec['segment']} | {LABEL[spec['dataset']]} | {spec['concurrency']} | "
            f"{num(old.get('accepted'))} / {num(row.get('accepted_mean'))} | "
            f"{num(old.get('depth'))} / {num(row.get('depth_mean'))} | "
            f"{num(old.get('k'))} / {num(row.get('k_mean'))} | "
            f"{num(old.get('price_ms'))} / {num(row.get('price_ms_mean'))} |"
        )
    text = replace_block(text, "### SMART 新旧两场的轮级对照", "### 固定 (D, K) 用错负载的对照", compare)

    mismatch_notes = []
    for conc, dataset, label, fixed_ids, online_ids in MISMATCH:
        fixed_rows = [by_trial.get(trial) for trial in fixed_ids]
        online_rows = [by_trial.get(trial) for trial in online_ids]
        fixed_primary = [primary(row, conc) for row in fixed_rows]
        online_primary = [primary(row, conc) for row in online_rows]
        fixed_round = [None if not isinstance(row, dict) else row.get("round_tok_s") for row in fixed_rows]
        online_round = [None if not isinstance(row, dict) else row.get("round_tok_s") for row in online_rows]
        tf, to = mean(fixed_primary), mean(online_primary)
        rf, ro = mean(fixed_round), mean(online_round)
        within = None
        if None not in fixed_primary and None not in online_primary:
            within = max(group_gap(fixed_primary), group_gap(online_primary))
        threshold = 0.01 if conc == 1 else 0.02
        primary_loss = loss(tf, to)
        round_loss = loss(rf, ro)
        primary_sep = separable(tf, to, within, threshold)
        round_sep = separable(rf, ro, within, threshold)
        if primary_sep is None or round_sep is None or primary_loss is None or round_loss is None:
            verdict = "未齐"
        elif not primary_sep or not round_sep or (primary_loss > 0) != (round_loss > 0):
            verdict = "分不开"
        else:
            verdict = "分得开"
        mismatch_notes.append(f"{label} 并发 {conc}：{verdict}，主指标损失 {num(primary_loss, 4)}")
        text = replace_prefixed(
            text,
            f"| {conc} | {label} | {'、'.join(fixed_ids)} | {'、'.join(online_ids)} |",
            f"| {conc} | {label} | {'、'.join(fixed_ids)} | {'、'.join(online_ids)} | "
            f"{num(tf)} | {num(to)} | {num(primary_loss, 4)} | {num(within, 4)} | {verdict} | "
            f"{num(rf)} | {num(ro)} | {num(round_loss, 4)} |",
        )
        for config, rows in (("固定", fixed_rows), ("在线", online_rows)):
            mechanism = [row.get("mechanism") or {} for row in rows if isinstance(row, dict)]
            text = replace_prefixed(
                text,
                f"| {conc} | {label} | {config} |",
                f"| {conc} | {label} | {config} | "
                f"{num(mean([row.get('depth_mean') if isinstance(row, dict) else None for row in rows]))} | "
                f"{num(mean([row.get('k_mean') if isinstance(row, dict) else None for row in rows]))} | "
                f"{num(mean([row.get('accepted_mean') if isinstance(row, dict) else None for row in rows]))} | "
                f"{num(mean([row.get('price_ms_mean') if isinstance(row, dict) else None for row in rows]))} | "
                f"{_share(mechanism, 'accept_eq_5' if config == '固定' else 'accept_gt_5')} | "
                f"{'' if config == '固定' else _share(mechanism, 'depth_capped', 'depth_rows')} | "
                f"{_sum(rows, 'output_tokens')} |",
            )

    faults = []
    notes = []
    for spec in META["trials"]:
        for trial in (spec["trial"], f"{spec['trial']}r"):
            row = _load(spec["segment"], trial)
            if not isinstance(row, dict):
                continue
            verdict = str(row.get("verdict") or "")
            if verdict.startswith("作废"):
                faults.append(
                    f"| {spec['segment']} | {trial} | B | {verdict} | `raw/{spec['segment']}/{trial}/` | 作废并继续 | "
                    f"{'' if trial.endswith('r') else trial + 'r'} | |"
                )
            elif verdict.startswith("C："):
                faults.append(
                    f"| {spec['segment']} | {trial} | C | {verdict} | `raw/{spec['segment']}/{trial}/` | 保留并标注 | — | — |"
                )
                notes.append(f"{spec['segment']} {trial} {verdict}")
    for segment in segments:
        note = RAW / segment / "segment-stop.txt"
        if note.is_file():
            faults.append(
                f"| {segment} | — | A | {note.read_text().strip()} | `raw/{segment}/segment-stop.txt` | 停段 | — | — |"
            )
    if not faults:
        faults.append("|  |  |  |  |  |  |  |  |")
    text = replace_block(text, "### 出错与补跑记录", "汇总表用到的 C 档格", faults)
    note_line = "汇总表用到的 C 档格及失败项：" + (" " + "；".join(notes) if notes else "")
    text = replace_prefixed(text, "汇总表用到的 C 档格及失败项：", note_line)

    anchor_bits = []
    for segment, (trial, old) in ANCHOR.items():
        value = primary(by_trial.get(trial), 4)
        anchor_bits.append(f"{segment} {num(value) or '未跑'}（原 {old:.2f}，{rel(value, old) or '—'}）")
    smart_changes = []
    for spec in smart_rows:
        model = next(item["label"] for item in META["models"] if item["id"] == spec["segment"])
        value = primary(by_trial.get(spec["trial"]), spec["concurrency"])
        old = OLD_SMART[(model, LABEL[spec["dataset"]], int(spec["concurrency"]))]
        if value is not None:
            smart_changes.append(value / old - 1)
    lead = []
    for conc, title in ((4, "表 2"), (1, "表 1")):
        shown = []
        for spec in smart_rows:
            if int(spec["concurrency"]) != conc:
                continue
            model = next(item["label"] for item in META["models"] if item["id"] == spec["segment"])
            value = primary(by_trial.get(spec["trial"]), conc)
            _name, text_rel = fastest(model, LABEL[spec["dataset"]], conc, value)
            shown.append(text_rel)
        lead.append(f"{title}：" + ("、".join(shown) if shown else "未跑"))
    stopped = []
    for segment in segments:
        note = RAW / segment / "segment-stop.txt"
        if note.is_file():
            stopped.append(f"{segment}：{note.read_text().strip()}")
    missing = [f"{spec['segment']} {spec['trial']}" for spec in META["trials"]
               if not isinstance(by_trial.get(spec["trial"]), dict) or by_trial[spec["trial"]].get("decode_tok_s") is None]
    conclusions = [
        "- 锚点有没有漂移：" + "；".join(anchor_bits),
        "- SMART 相对 12-04-b 的变化，以及来自哪里："
        + (f"主指标相对变化 {num(min(smart_changes), 4)} 到 {num(max(smart_changes), 4)}。轮级接受量、树深和整轮耗时见上表。"
           if smart_changes else "未跑"),
        "- 表 2：ClearTree 相对最快对照的范围：" + lead[0].split("：", 1)[1],
        "- 表 1：ClearTree 相对最快对照的范围：" + lead[1].split("：", 1)[1],
        "- 固定 $(D_0,K_0)$ 用到 GSM8K：" + "；".join(note for note in mismatch_notes if note.startswith("GSM8K")),
        "- 固定 $(D_0,K_0)$ 用到 HumanEval：" + "；".join(note for note in mismatch_notes if note.startswith("HumanEval")),
        "- 未跑或停下的格及原因：" + ("；".join(stopped + missing) if stopped or missing else "无"),
    ]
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
        old = "| `2026-12-16-c` |"
        if old in body:
            line = body.split(old, 1)[1].split("\n", 1)[0]
            status = "跑完" if passed else ("停在 " + "、".join(stopped or missing or ["未完成"]))
            replaced = line.replace("未跑", status, 1) if "未跑" in line else line
            INDEX.write_text(body.replace(old + line, old + replaced, 1))
    if not passed:
        raise SystemExit("result tables recorded; acceptance still open: " + "; ".join(errors[:8]))


def _share(rows, key, denom="counted"):
    part = sum(int(row.get(key) or 0) for row in rows)
    whole = sum(int(row.get(denom) or 0) for row in rows)
    if not whole:
        return ""
    return f"{100 * part / whole:.1f}%"


def _sum(rows, key):
    values = []
    for row in rows:
        if isinstance(row, dict) and type(row.get(key)) is int:
            values.append(row[key])
    if len(values) != 2:
        return ""
    return str(sum(values))


if __name__ == "__main__":
    publish()
