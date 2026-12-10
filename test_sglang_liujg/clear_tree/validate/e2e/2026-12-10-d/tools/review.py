#!/usr/bin/env python3
"""Offline checks for the bonus ablation. Invoke with python3 -B."""
import csv
import json
from pathlib import Path

from table_metrics import META, RAW, REFERENCE, RUN, load_jsonl, measure

INDEX = RUN.parent / "README.md"
RESULT_MARK = "## 结果\n"


def num(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "不适用" if value is None else f"{100 * value:.1f}%"


def primary(row, metrics):
    return metrics["decode_tok_s"] if int(row["concurrency"]) == 1 else metrics["output_tok_s"]


def load_metrics(row):
    path = RAW / row["trial"] / "metrics.json"
    saved = json.loads(path.read_text())
    clients = load_jsonl(next((RAW / row["trial"]).glob("client.*.jsonl")))
    text = (RAW / row["trial"] / "draft.log").read_text(encoding="utf-8", errors="replace")
    fresh = measure(text, clients, row)
    csv_path = next((RAW / row["trial"]).glob("client.*.csv"))
    with csv_path.open(newline="") as handle:
        found = list(csv.DictReader(handle))
    if len(found) != 1:
        raise RuntimeError(f"{row['trial']} CSV is not one row")
    fresh["decode_tok_s"] = float(found[0]["Decode tok/s"])
    fresh["output_tok_s"] = float(found[0]["Output tok/s (wall)"])
    for key, value in fresh.items():
        saved_value = saved.get(key)
        if isinstance(value, float) and isinstance(saved_value, (int, float)):
            if abs(float(saved_value) - value) > 1e-9:
                raise RuntimeError(f"{row['trial']} saved {key} does not match a fresh read")
        elif saved_value != value:
            raise RuntimeError(f"{row['trial']} saved {key} does not match a fresh read")
    fresh["primary_tok_s"] = primary(row, fresh)
    return fresh


def pair_rows(rows):
    grouped = {}
    for row, metrics in rows:
        grouped.setdefault((int(row["concurrency"]), int(row["bonus"])), []).append((row, metrics))
    table = []
    notes = []
    for concurrency in (1, 4):
        for bonus, label in ((0, "关闭预计算"), (1, "开启预计算")):
            pair = grouped[(concurrency, bonus)]
            if len(pair) != 2:
                raise RuntimeError(f"concurrency {concurrency} bonus {bonus} does not have two trials")
            def mean(name):
                values = [item[1][name] for item in pair]
                if any(value is None for value in values):
                    return None
                return sum(values) / len(values)
            table.append({
                "concurrency": concurrency,
                "bonus": bonus,
                "label": label,
                "trials": [item[0]["trial"] for item in pair],
                "post_work_ms": mean("post_work_ms"),
                "draft_floor_ratio": mean("draft_floor_ratio"),
                "first_forward_ms": mean("first_forward_ms"),
                "first_forward_coverage": mean("first_forward_coverage"),
                "first_forward_skipped_median_ms": mean("first_forward_skipped_median_ms"),
                "first_forward_kept_median_ms": mean("first_forward_kept_median_ms"),
                "bonus_hit_rate": mean("bonus_hit_rate"),
                "ingest_skip_rate": mean("ingest_skip_rate"),
                "price_ms": mean("price_ms"),
                "primary_tok_s": mean("primary_tok_s"),
                "accept_per_request": mean("accept_per_request"),
                "repeats": [
                    {"trial": item[0]["trial"], "primary_tok_s": item[1]["primary_tok_s"],
                     "post_work_ms": item[1]["post_work_ms"], "price_ms": item[1]["price_ms"],
                     "accept_per_request": item[1]["accept_per_request"]}
                    for item in pair
                ],
            })
        on = next(item for item in table if item["concurrency"] == concurrency and item["bonus"] == 1)
        off = next(item for item in table if item["concurrency"] == concurrency and item["bonus"] == 0)
        gap = abs(on["primary_tok_s"] - off["primary_tok_s"])
        within = max(abs(item["repeats"][0]["primary_tok_s"] - item["repeats"][1]["primary_tok_s"])
                     for item in (on, off))
        separated = gap >= within
        name = "Decode tok/s" if concurrency == 1 else "Output tok/s (wall)"
        verdict = "分得开" if separated else "分不开"
        notes.append({"concurrency": concurrency, "metric": name, "gap": gap, "within": within, "verdict": verdict})
        ref = REFERENCE[concurrency]
        ref_primary = ref["decode_tok_s"] if concurrency == 1 else ref["output_tok_s"]
        notes.append({
            "concurrency": concurrency,
            "reference_primary": ref_primary,
            "observed_primary": on["primary_tok_s"],
            "reference_accept_per_request": ref["accept_per_request"],
            "observed_accept_per_request": on["accept_per_request"],
            "relative_primary": None if ref_primary == 0 else (on["primary_tok_s"] - ref_primary) / ref_primary,
        })
    return table, notes


def result_text(rows, table, notes):
    lines = [
        RESULT_MARK,
        "**通过。** 冒烟接受 token 大于 0。正式 8 格都是 100 条，每格冷启动 Draft。正式轮的 `k_mode` 为 `locked`，宽度按平表，`depth_cap == 5` 的请求轮深度是 5，建树层 `lookahead` 为真。",
        "主指标：并发 1 是 Decode tok/s，并发 4 是 Output tok/s (wall)。发包后草稿端工作是 `(t_post - t_send)` 的均值。首次前向只用 `wall_us`。",
        "",
        "| 轮次 | 并发 | 配置 | 主指标 | 发包后工作 ms | 未就绪 | 首次前向 ms | 覆盖 | 命中时中位 | 未命中时中位 | 命中率 | 跳过率 | price_ms | 行容量限深 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row, metrics in rows:
        if row["phase"] == "smoke":
            continue
        capped = ",".join(str(item) for item in metrics["row_capped"]) or "无"
        lines.append(
            f"| {row['trial']} | {row['concurrency']} | {row['label']} | {num(metrics['primary_tok_s'], 2)} | "
            f"{num(metrics['post_work_ms'], 2)} | {pct(metrics['draft_floor_ratio'])} | "
            f"{num(metrics['first_forward_ms'], 2)} | {pct(metrics['first_forward_coverage'])} | "
            f"{num(metrics['first_forward_skipped_median_ms'], 2)} | {num(metrics['first_forward_kept_median_ms'], 2)} | "
            f"{pct(metrics['bonus_hit_rate'])} | {pct(metrics['ingest_skip_rate'])} | "
            f"{num(metrics['price_ms'], 2)} | {capped} |"
        )
    lines.extend(["", "两次的均值：", "",
                  "| 并发 | 配置 | 发包后工作 ms | 未就绪 | 首次前向 ms | 命中率 | 跳过率 | price_ms | 主指标 |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for item in table:
        lines.append(
            f"| {item['concurrency']} | {item['label']} | {num(item['post_work_ms'], 2)} | "
            f"{pct(item['draft_floor_ratio'])} | {num(item['first_forward_ms'], 2)} | "
            f"{pct(item['bonus_hit_rate'])} | {pct(item['ingest_skip_rate'])} | "
            f"{num(item['price_ms'], 2)} | {num(item['primary_tok_s'], 2)} |"
        )
    lines.append("")
    for note in notes:
        if "verdict" in note:
            lines.append(f"- 并发 {note['concurrency']} 的 {note['metric']} 差是 {note['gap']:.2f}，同组两次之差的较大值是 {note['within']:.2f}，记为「{note['verdict']}」。")
        else:
            lines.append(
                f"- 并发 {note['concurrency']} 的开启预计算组主指标 {note['observed_primary']:.2f}，"
                f"09-c 参照是 {note['reference_primary']:.2f}，相对差 {100 * note['relative_primary']:.1f}%。"
                f"每条请求接受 {note['observed_accept_per_request']:.2f} 个 token，参照是 {note['reference_accept_per_request']:.2f}。"
                "这只是参照，不是通过条件。"
            )
    lines.append("- 10-a 同矩阵记录：并发 1 开启 59.25、关闭 57.78；并发 4 开启 160.75、关闭 160.96。这只是上一场记录，不是通过条件。")
    for row, metrics in rows:
        if row["phase"] == "smoke":
            continue
        bonus = metrics["opt_bonus"]
        lines.append(
            f"- {row['trial']} rank 0 窗口 {bonus['windows']} 条，full {bonus['full']}，idle {bonus['idle']}，"
            f"tail={bonus['tail']}，forwards={bonus['forwards']}，requests={bonus['requests']}，"
            f"graph={bonus['graph']}，eager={bonus['eager']}。"
            f"未排除轮 {metrics['d_timing']['aligned']} 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。"
        )
    groups = {}
    for row, metrics in rows:
        if row["phase"] == "smoke":
            continue
        key = (int(row["concurrency"]), "开启预计算" if int(row["bonus"]) == 1 else "关闭预计算")
        bucket = groups.setdefault(key, {})
        for sample in metrics["d_timing"]["samples"]:
            slot = bucket.setdefault((sample["metric"], sample["post_reply"]), {"sum_us": 0, "n": 0, "nulls": 0})
            slot["sum_us"] += sample["sum_us"]
            slot["n"] += sample["n"]
            slot["nulls"] += sample["nulls"]
    for (concurrency, label), bucket in sorted(groups.items()):
        lines.extend(["", f"并发 {concurrency} {label} 的阶段计时，两次合计：", "",
                      "| 阶段计时 | post_reply | 均值 us | 条数 | null |",
                      "|---|---|---:|---:|---:|"])
        for (metric, post), slot in sorted(bucket.items()):
            mean = None if slot["n"] == 0 else slot["sum_us"] / slot["n"]
            lines.append(f"| {metric} | {post} | {num(mean, 1)} | {slot['n']} | {slot['nulls']} |")
    lines.append("")
    return "\n".join(lines)


def write_result(text):
    path = RUN / "run.md"
    body = path.read_text()
    mark = body.find(RESULT_MARK)
    if mark < 0:
        raise RuntimeError("run.md has no result section")
    path.write_text(body[:mark] + text)


def write_index(notes):
    text = INDEX.read_text()
    old = "| 未跑 | [记录](2026-12-10-d/run.md) |"
    verdicts = {note["concurrency"]: note["verdict"] for note in notes if "verdict" in note}
    new = (f"| 跑完。并发 1：{verdicts[1]}；并发 4：{verdicts[4]}。阶段计时已对齐 | "
           "[记录](2026-12-10-d/run.md) |")
    if old not in text:
        raise RuntimeError("index row is not still unrun")
    INDEX.write_text(text.replace(old, new, 1))


def main():
    rows = [(row, load_metrics(row)) for row in (META["smoke"], *META["trials"])]
    for row, metrics in rows:
        if row["phase"] != "smoke" and metrics["measured_rounds"] < 1:
            raise RuntimeError(f"{row['trial']} has no measured rounds")
        if metrics["first_forward_coverage"] <= 0:
            raise RuntimeError(f"{row['trial']} has no wall_us on its first forward")
    official = [(row, metrics) for row, metrics in rows if row["phase"] == "official"]
    table, notes = pair_rows(official)
    summary = {"passed": True, "run_id": META["run_id"], "trials": [
        {"trial": row["trial"], **metrics} for row, metrics in rows
    ], "table10": table, "reading": notes}
    (RUN / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    checks = {"errors": [], "passed": True, "run_id": META["run_id"], "trials": len(official),
              "d_timing_aligned": {row["trial"]: metrics["d_timing"]["aligned"] for row, metrics in official},
              "opt_bonus": {row["trial"]: metrics["opt_bonus"] for row, metrics in official}}
    (RUN / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    write_result(result_text(rows, table, notes))
    write_index(notes)
    print("review passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"review: {exc}", file=__import__("sys").stderr)
        raise SystemExit(1)
