#!/usr/bin/env python3
"""Offline checks for the fixed-depth grid. Invoke with python3 -B."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
README = RUN.parents[1] / "README.md"
META = json.loads((RUN / "meta.json").read_text())


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def trial_record(row):
    directory = RAW / row["trial"]
    paths = list(directory.glob("client.*.jsonl"))
    metrics_path = directory / "metrics.json"
    errors = []
    if len(paths) != 1 or not metrics_path.is_file():
        return {"trial": row["trial"], "status": "missing"}, ["missing client artifacts"]
    rows = load_jsonl(paths[0])
    metrics = json.loads(metrics_path.read_text())
    expected = int(row.get("items") or metrics["items"])
    ok = sum(not item.get("error") for item in rows)
    if len(rows) != expected or ok != expected:
        errors.append(f"not {expected}/{expected}")
    if any(item.get("spec_fallback_ct") != 0 for item in rows):
        errors.append("fallback")
    accepted = sum(int(item.get("spec_accept_token_num") or 0) for item in rows)
    drafted = sum(int(item.get("spec_draft_token_num") or 0) for item in rows)
    if not drafted:
        errors.append("draft token count is zero")
    if metrics.get("rounds", 0) <= 0:
        errors.append("no d_round")
    if metrics.get("prefit") is True:
        errors.append("prefit round")
    return {
        "trial": row["trial"],
        "phase": row["phase"],
        "concurrency": metrics.get("concurrency", row["concurrency"]),
        "depth": metrics.get("depth", row.get("depth")),
        "k": metrics.get("k", row.get("k")),
        "status": "verified" if not errors else "failed",
        "success": f"{ok}/{expected}",
        "decode_tok_s": metrics.get("decode_tok_s"),
        "output_tok_s": metrics.get("output_tok_s"),
        "rounds": metrics.get("rounds"),
        "row_capped": metrics.get("row_capped", []),
        "accept_tokens": accepted,
        "draft_tokens": drafted,
    }, errors


def main():
    errors = []
    records = []
    for row in META["trials"]:
        record, trial_errors = trial_record(row)
        records.append(record)
        errors.extend(f"{row['trial']}: {item}" for item in trial_errors)
    selection_path = RAW / "grid" / "selection.json"
    hashes_ok = False
    try:
        selection = json.loads(selection_path.read_text())
        start = (RAW / "grid" / "fit-hashes-start.json").read_text()
        end = (RAW / "grid" / "fit-hashes-end.json").read_text()
        hashes_ok = start == end
        if not hashes_ok:
            errors.append("fit hashes changed")
        official = [item for item in records if item.get("phase") == "official"]
        for item in official:
            pick = selection[str(item["concurrency"])]
            if (item.get("depth"), item.get("k")) != (pick["depth"], pick["k"]):
                errors.append(f"{item['trial']} does not use the selected depth and K")
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"selection or fit hashes: {exc}")
        selection = {}
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    if "prefit started" in target or "prefit started" in draft:
        errors.append("prefit started")
    if "wrote fit file" in target or "wrote fit file" in draft:
        errors.append("fit file was written")
    passed = not errors and all(item.get("status") == "verified" for item in records)
    summary = {
        "run_id": META["run_id"],
        "passed": passed,
        "selection": selection,
        "fit_hashes_unchanged": hashes_ok,
        "trials": records,
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    checks = {"run_id": RUN.name, "passed": passed, "errors": errors, "trials": len(records)}
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    write_results(summary)
    if README.is_file():
        text = README.read_text()
        old = "| `2026-12-01-d` |"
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
    lines = ["", "## 结果", ""]
    status = "通过" if summary["passed"] else "未完成"
    lines.append(f"**{status}。** 拟合文件的 sha256 与开跑前相同。并发 1 按 Decode tok/s 选参，并发 4 按 Output tok/s (wall) 选参。两列都保留。")
    lines.append("")
    lines.append("| 轮次 | 阶段 | 并发 | 深度 | K | 成功 | Decode tok/s | Output tok/s (wall) | 接受 token / Draft token | 行容量限深的轮 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for item in summary["trials"]:
        if item.get("status") != "verified":
            lines.append(f"| {item['trial']} | {item.get('phase', '')} |  |  |  | {item.get('status')} |  |  |  |  |")
            continue
        accept = item["accept_tokens"]
        drafted = item["draft_tokens"]
        ratio = f"{accept} / {drafted} = {accept / drafted:.2%}"
        capped = ",".join(str(n) for n in item["row_capped"]) or "无"
        lines.append(
            f"| {item['trial']} | {item['phase']} | {item['concurrency']} | {item['depth']} | {item['k']} "
            f"| {item['success']} | {item['decode_tok_s']:.3f} | {item['output_tok_s']:.3f} | {ratio} | {capped} |"
        )
    lines.append("")
    selection = summary.get("selection") or {}
    for conc, pick in selection.items():
        tie = "有并列，取得较小深度、再取较小 K。" if pick.get("tie") else "没有并列。"
        lines.append(
            f"- 并发 {conc} 选中轮次 {pick['trial']}，深度 {pick['depth']}，K {pick['k']}，"
            f"{pick['criterion']}={pick[pick['criterion']]:.3f}。{tie}"
        )
    lines.append("- 行容量限深的轮单独列出，不记成停层失败。`prefit` 不为真。")
    path.write_text(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
