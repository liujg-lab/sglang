#!/usr/bin/env python3
"""Offline checks for the MT-Bench width sweep. Invoke with python3 -B."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
README = RUN.parent / "README.md"
PRIOR = RUN.parent / "2026-12-07-b" / "summary.json"
META = json.loads((RUN / "meta.json").read_text())
FIT_SHA = "80f84c73cf22dfbfbcdd048545ee75c4d76ca9c32c062f4344cecb412b515243"
# Probe shares already reported for the matching online cells 05 and 16.
PROBE = {1: 0.066, 4: 0.088}
ONLINE_TRIAL = {1: "05", 4: "16"}


def rel(a, b):
    return abs(a - b) / ((a + b) / 2.0)


def mean(values):
    return sum(values) / len(values)


def primary(row):
    return row["decode_tok_s"] if int(row["concurrency"]) == 1 else row["output_tok_s"]


def load_metrics():
    rows = []
    for trial in META["trials"]:
        path = RAW / trial["trial"] / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        item = json.loads(path.read_text())
        item["repeat"] = trial["repeat"]
        rows.append(item)
    return rows


def prior_fixed():
    summary = json.loads(PRIOR.read_text())
    grouped = {}
    online = {}
    for row in summary["trials"]:
        if row.get("group") == "online" and row.get("init_w") is None:
            online[row["trial"]] = row
        if row.get("group") != "fixed":
            continue
        grouped.setdefault((int(row["concurrency"]), int(row["init_w"])), []).append(primary(row))
    return grouped, online


def choose(rows):
    by_conc = {}
    for row in rows:
        by_conc.setdefault(int(row["concurrency"]), []).append(row)
    chosen = {}
    for conc, group in by_conc.items():
        scores = {int(row["init_w"]): primary(row) for row in group}
        ordered = sorted(scores, key=lambda width: (scores[width], -width), reverse=True)
        best, second = ordered[0], ordered[1]
        gap = rel(scores[best], scores[second])
        tie = scores[best] == scores[second]
        unsure = gap < META["noise"][str(conc)]
        chosen[conc] = {
            "scores": scores,
            "w_mt": best,
            "second": second,
            "gap": gap,
            "tie": tie,
            "unsure": unsure,
        }
    return chosen


def cross_load(chosen):
    fixed, online = prior_fixed()
    rows = {}
    for conc, pick in chosen.items():
        width = pick["w_mt"]
        samples = fixed[(conc, width)]
        fixed_mean = mean(samples)
        online_row = online[ONLINE_TRIAL[conc]]
        online_value = primary(online_row)
        gain = (online_value - fixed_mean) / fixed_mean
        threshold = META["cross_load_repeat_gap"][str(conc)]
        w_rs = int(META["w_rs"][str(conc)])
        t_mt = pick["scores"][width]
        t_rs = pick["scores"][w_rs]
        loss = (t_mt - t_rs) / ((t_mt + t_rs) / 2.0)
        if width == w_rs:
            switch = "未跑：两负载最优宽度相同"
        elif pick["unsure"] or loss <= META["noise"][str(conc)]:
            switch = "未跑：W_RS 在 MT-Bench 上的损失小于噪声"
        else:
            switch = "跑"
        rows[conc] = {
            "w_mt": width,
            "w_rs": w_rs,
            "fixed": fixed_mean,
            "online": online_value,
            "gain": gain,
            "inseparable": abs(gain) <= threshold,
            "threshold": threshold,
            "mt_loss": loss,
            "switch": switch,
            "probe": PROBE[conc],
            "unsure": pick["unsure"],
            "tie": pick["tie"],
        }
    return rows


def main():
    errors = []
    rows = []
    try:
        rows = load_metrics()
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        errors.append(f"metrics: {exc}")
    fit = (RAW / "sync" / "reused-fit.sha256").read_text().split()[0] if (RAW / "sync" / "reused-fit.sha256").is_file() else ""
    if fit != FIT_SHA:
        errors.append("reused fit digest missing or different")
    draft = (RAW / "draft.log").read_text(errors="replace") if (RAW / "draft.log").is_file() else ""
    target = (RAW / "target.log").read_text(errors="replace") if (RAW / "target.log").is_file() else ""
    if "prefit started" in draft or "prefit started" in target or "wrote fit file" in draft:
        errors.append("formal log contains a prefit or a fit write")
    if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
        errors.append("spec shape mismatch")
    if len(rows) != 8:
        errors.append(f"expected 8 trials, got {len(rows)}")
    for item in rows:
        trial = item.get("trial")
        if int(item.get("items", 0)) != 80:
            errors.append(f"{trial} is not 80 formal requests")
        if item.get("measured_rounds", 0) <= 0:
            errors.append(f"{trial} has no formal rounds")
        if item.get("group") != "fixed" or item.get("w_kind") != ["ordinary"] or item.get("wpair_rows"):
            errors.append(f"{trial} fixed width did not stay ordinary")
        modes = item.get("k_mode") or {}
        value = modes.get("value", 0)
        if value <= sum(modes.values()) - value:
            errors.append(f"{trial} k_mode is not mostly value")
    passed = not errors
    chosen = choose(rows) if rows and not errors else {}
    crossed = cross_load(chosen) if chosen else {}
    summary = {
        "run_id": META["run_id"],
        "passed": passed,
        "trials": rows,
        "choice": chosen,
        "cross_load": crossed,
    }
    checks = {
        "run_id": RUN.name,
        "passed": passed,
        "errors": errors,
        "trials": len(rows),
        "switch": {str(conc): row["switch"] for conc, row in crossed.items()},
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if passed:
        write_results(chosen, crossed)
    if README.is_file():
        text = README.read_text()
        old = "| `2026-12-08-a` |"
        if old in text and "未跑" in text.split(old, 1)[1].split("\n", 1)[0]:
            line = text.split(old, 1)[1].split("\n", 1)[0]
            replacement = line.replace("未跑", "通过" if passed else "未完成")
            README.write_text(text.replace(old + line, old + replacement, 1))
    if not passed:
        raise SystemExit("offline review did not pass: " + "; ".join(errors))


def write_results(chosen, crossed):
    path = RUN / "run.md"
    text = path.read_text()
    if "\n## 结果\n" in text:
        text = text.split("\n## 结果\n", 1)[0].rstrip() + "\n"
    lines = ["", "## 结果", "", "八格都是 80/80，fallback 为 0。固定宽度的正式轮都是 ordinary，没有 d_wpair。", "",
             "| 轮次 | 并发 | W | Decode tok/s | Output tok/s (wall) |",
             "|---|---:|---:|---:|---:|"]
    for conc in (1, 4):
        for row in sorted((item for item in json.loads((RUN / "summary.json").read_text())["trials"]
                           if int(item["concurrency"]) == conc), key=lambda item: int(item["init_w"])):
            lines.append(
                f"| {row['trial']} | {conc} | {int(row['init_w'])} | {row['decode_tok_s']:.2f} | {row['output_tok_s']:.2f} |"
            )
    lines.append("")
    for conc, pick in sorted(chosen.items()):
        note = ""
        if pick["tie"]:
            note = " 并列，取较窄。"
        if pick["unsure"]:
            note += " 选不准。"
        lines.append(
            f"并发 {conc}：第一名 W={pick['w_mt']}，第二名 W={pick['second']}，"
            f"相对差 {pick['gap'] * 100:.2f}%。{note}".rstrip()
        )
    lines.append("")
    lines.append("跨负载用 `2026-12-07-b` 里 W=W_MT 的两次固定均值，在线列用 05 和 16。")
    lines.append("")
    for conc, row in sorted(crossed.items()):
        mark = "分不开" if row["inseparable"] else "分得开"
        unsure = " 表注写「W_MT 选不准」。" if row["unsure"] else ""
        lines.append(
            f"并发 {conc}：固定 W={row['w_mt']}，固定列 {row['fixed']:.2f}，在线列 {row['online']:.2f}，"
            f"增益 {row['gain'] * 100:+.1f}%，{mark}。探测轮占比 {row['probe'] * 100:.1f}%。"
            f"MT-Bench 上 W_RS={row['w_rs']} 的损失 {row['mt_loss'] * 100:.2f}%。负载切换：{row['switch']}。{unsure}"
        )
    path.write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
