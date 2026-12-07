#!/usr/bin/env python3
"""Rescore Table 12 JSONL on this host and write the session summary."""
import csv
import json
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
TOOLS = RUN / "tools"
META = json.loads((RUN / "meta.json").read_text())
ROUNDS = "[CLEAR ledger d_round] "
SCRIPTS = {
    "gsm8k": TOOLS / "eval_spectre_gsm8k_serving.py",
    "math500": TOOLS / "eval_spectre_math500_serving.py",
}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


PRIOR = RUN.parent / "2026-12-06-e"
PRIOR_CELLS = [
    {"trial": "01", "disk": "01", "root": PRIOR, "mode": "ar", "dataset": "gsm8k", "concurrency": 1},
    {"trial": "02", "disk": "02", "root": PRIOR, "mode": "ar", "dataset": "math500", "concurrency": 1},
    {"trial": "03", "disk": "03", "root": PRIOR, "mode": "greedy", "dataset": "gsm8k", "concurrency": 1},
    {"trial": "04", "disk": "04", "root": PRIOR, "mode": "greedy", "dataset": "math500", "concurrency": 1},
]
DISPLAY = {"01": "05", "02": "06", "03": "07", "04": "08"}


def client_jsonl(root, trial):
    found = sorted(path for path in (root / "raw" / trial).glob("client.*.jsonl")
                   if not path.name.endswith(".rescored.jsonl") and ".rescored." not in path.name)
    if len(found) != 1:
        raise SystemExit(f"{root.name}/{trial} has {len(found)} client jsonl files")
    return found[0]


def rescore(row):
    source = client_jsonl(row["root"], row["disk"])
    dest = source.with_name(f"{source.stem}.rescored{source.suffix}")
    if not dest.is_file():
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPTS[row["dataset"]]), "--rescore-jsonl", str(source)],
            check=False, text=True, capture_output=True,
        )
        (row["root"] / "raw" / row["disk"] / "rescore.txt").write_text(result.stdout + result.stderr)
        if result.returncode != 0 or not dest.is_file():
            raise SystemExit(f"{row['trial']} rescore failed")
    return load_jsonl(dest)


def cell_metrics(row):
    path = row["root"] / "raw" / row["disk"] / "metrics.json"
    if path.is_file():
        return json.loads(path.read_text())
    csv_path = client_jsonl(row["root"], row["disk"]).with_suffix(".csv")
    with csv_path.open(newline="") as handle:
        found = list(csv.DictReader(handle))
    if len(found) != 1:
        raise SystemExit(f"{row['trial']} has no speed row")
    return {"decode_tok_s": float(found[0]["Decode tok/s"]),
            "output_tok_s": float(found[0]["Output tok/s (wall)"])}


def accuracy(rows):
    ok = [row for row in rows if not row.get("error")]
    correct = sum(1 for row in ok if row.get("answer_status") == "correct")
    return {
        "scored": len(ok),
        "correct": correct,
        "accuracy": (correct / len(ok)) if ok else None,
        "invalid": sum(1 for row in ok if row.get("answer_status") == "invalid"),
        "truncated": sum(1 for row in ok if isinstance(row.get("finish_reason"), dict)
                         and row["finish_reason"].get("type") == "length"),
    }


def key_of(row, dataset):
    if dataset == "math500":
        return str(row.get("unique_id"))
    return str(row.get("question"))


def formal_rounds(text, rows):
    ids = set()
    for row in rows:
        meta = row.get("response_meta_info")
        rid = meta.get("id") if isinstance(meta, dict) else None
        if isinstance(rid, str) and rid:
            ids.add(rid)
    owned = []
    for line in text.splitlines():
        if ROUNDS not in line:
            continue
        record = json.loads(line.split(ROUNDS, 1)[1])
        rids = record.get("rids")
        if not isinstance(rids, list) or not rids or not all(isinstance(rid, str) and rid in ids for rid in rids):
            continue
        if record.get("excluded") or record.get("prefit") is True:
            continue
        if isinstance(record.get("accepted"), int):
            owned.append(record["accepted"])
    return owned


def pair(group, reference, dataset):
    by_key = {key_of(row, dataset): row for row in reference if not row.get("error")}
    both = ar_only = group_only = same = 0
    for row in group:
        if row.get("error"):
            continue
        other = by_key.get(key_of(row, dataset))
        if other is None or other.get("error"):
            continue
        both += 1
        if other.get("answer_status") == "correct" and row.get("answer_status") != "correct":
            ar_only += 1
        if other.get("answer_status") != "correct" and row.get("answer_status") == "correct":
            group_only += 1
        if row.get("output_ids") == other.get("output_ids") and isinstance(row.get("output_ids"), list):
            same += 1
    return {
        "paired": both,
        "ar_right_group_wrong": ar_only,
        "ar_wrong_group_right": group_only,
        "token_match": (same / both) if both else None,
    }


def primary(row, metrics):
    return metrics["decode_tok_s"] if int(row["concurrency"]) == 1 else metrics["output_tok_s"]


def table_rows():
    rows = [dict(row) for row in PRIOR_CELLS]
    for row in META["trials"]:
        rows.append({
            "trial": DISPLAY[row["trial"]],
            "disk": row["trial"],
            "root": RUN,
            "mode": row["mode"],
            "dataset": row["dataset"],
            "concurrency": int(row["concurrency"]),
        })
    return rows


def main():
    rows = table_rows()
    rescored = {}
    metrics = {}
    for row in rows:
        rescored[row["trial"]] = rescore(row)
        metrics[row["trial"]] = cell_metrics(row)
    reference = {}
    for row in rows:
        if row["mode"] == "ar":
            reference[(row["dataset"], int(row["concurrency"]))] = rescored[row["trial"]]
    summary = []
    for row in rows:
        trial = row["trial"]
        scored = accuracy(rescored[trial])
        base = reference[(row["dataset"], int(row["concurrency"]))]
        base_metrics = next(metrics[item["trial"]] for item in rows
                            if item["mode"] == "ar" and item["dataset"] == row["dataset"]
                            and int(item["concurrency"]) == int(row["concurrency"]))
        speed = primary(row, metrics[trial])
        base_speed = primary(row, base_metrics)
        item = {
            "trial": trial,
            "mode": row["mode"],
            "dataset": row["dataset"],
            "concurrency": int(row["concurrency"]),
            "items": len(rescored[trial]),
            "decode_tok_s": metrics[trial]["decode_tok_s"],
            "output_tok_s": metrics[trial]["output_tok_s"],
            "primary_tok_s": speed,
            "relative_to_ar": (speed / base_speed) if base_speed else None,
            **scored,
        }
        if row["mode"] == "ar":
            item["accept_per_round"] = None
            item["pair"] = None
        else:
            draft = row["root"] / "raw" / row["disk"] / "draft.log"
            accepted = formal_rounds(draft.read_text(encoding="utf-8", errors="replace"), rescored[trial])
            item["accept_rounds"] = len(accepted)
            item["accept_per_round"] = (sum(accepted) / len(accepted)) if accepted else None
            item["pair"] = pair(rescored[trial], base, row["dataset"])
        summary.append(item)
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logs = subprocess.run([sys.executable, "-B", str(TOOLS / "accept_logs.py"), "--raw", str(RAW)],
                          check=False, text=True, capture_output=True)
    (RAW / "accept_logs.txt").write_text(logs.stdout + logs.stderr)
    passed = all(item["items"] == 500 and item["scored"] == 500 for item in summary)
    checks = {"run_id": RUN.name, "passed": passed, "trials": len(summary),
              "accept_logs_exit": logs.returncode}
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    write_results(summary)
    if not passed:
        raise SystemExit("not every cell scored 500/500")


def write_results(summary):
    lines = ["\n## 结果\n",
             "每格都是并发 1，主指标是 Decode tok/s。"
             "相对自回归用同一数据集的主指标。接受量是正式轮 `d_round.accepted` 的均值，已去掉额外 token。"
             "准确率在本机重算。配对只统计两边都成功的题。\n",
             "| 轮次 | 数据集 | 并发 | 配置 | 主指标 | 相对自回归 | 接受量 | 准确率 | 自回归对、本组错 | 自回归错、本组对 | 逐 token 一致 |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"ar": "自回归", "greedy": "ClearTree 贪心", "rpd02": "RPD 0.2", "rpd04": "RPD 0.4"}
    for item in summary:
        pair = item["pair"] or {}
        lines.append(
            "| {trial} | {dataset} | {concurrency} | {label} | {speed:.3f} | {rel} | {accept} | {acc} | {wrong} | {right} | {match} |".format(
                trial=item["trial"], dataset=item["dataset"], concurrency=item["concurrency"],
                label=labels[item["mode"]], speed=item["primary_tok_s"],
                rel="1.00×" if item["mode"] == "ar" else f"{item['relative_to_ar']:.3f}×",
                accept="不适用" if item["accept_per_round"] is None else f"{item['accept_per_round']:.3f}",
                acc="—" if item["accuracy"] is None else f"{item['accuracy']:.4f}",
                wrong="不适用" if item["mode"] == "ar" else pair.get("ar_right_group_wrong"),
                right="不适用" if item["mode"] == "ar" else pair.get("ar_wrong_group_right"),
                match="不适用" if item["mode"] == "ar" else (
                    "—" if pair.get("token_match") is None else f"{pair['token_match']:.4f}"),
            )
        )
    text = (RUN / "run.md").read_text(encoding="utf-8")
    marker = "\n## 结果\n"
    if marker in text:
        text = text.split(marker, 1)[0]
    (RUN / "run.md").write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
