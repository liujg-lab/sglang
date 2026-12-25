#!/usr/bin/env python3
"""Apply the decision rule fixed in run.md and write summary.json. Reads metrics.json only."""
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ORDER = "COOCCOOC"
NAMES = {"C": "ClearTree", "O": "OPT-Tree"}


def mean(values):
    return sum(values) / len(values)


def judge(values):
    """values: eight Decode tok/s in run order, arranged as ORDER."""
    if len(values) != len(ORDER):
        raise ValueError("the rule needs all eight cells")

    def group(name, start=0, stop=len(ORDER)):
        return [values[i] for i in range(start, stop) if ORDER[i] == name]

    clear, opt = group("C"), group("O")
    spread = max((max(g) - min(g)) / mean(g) for g in (clear, opt))
    gain = mean(clear) / mean(opt) - 1
    halves = [mean(group("C", *half)) / mean(group("O", *half)) - 1 for half in ((0, 4), (4, 8))]
    same_sign = halves[0] * halves[1] > 0
    separable = abs(gain) > spread and same_sign
    winner = NAMES["C" if gain > 0 else "O"]
    return dict(clear_mean=mean(clear), opt_mean=mean(opt), gain=gain, spread=spread, halves=halves,
                same_sign=same_sign, separable=separable,
                verdict=f"{winner} 更快" if separable else "分不开")


def load(row):
    """The original cell, or its rerun when the original was voided."""
    for name in (row["trial"], f"{row['trial']}r"):
        path = RUN / "raw" / row["segment"] / name / "metrics.json"
        if path.is_file():
            return json.loads(path.read_text())
    return None


def main():
    meta = json.loads((RUN / "meta.json").read_text())
    summary = {"run_id": meta["run_id"], "segments": {}}
    print("| 轮次 | 段 | 配置 | Decode tok/s | Output tok/s (wall) | MAL | 输出 token | Target 第几次启动 | 验收 |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|")
    for model in meta["models"]:
        rows = [row for row in meta["trials"] if row["segment"] == model["id"]]
        if "".join(row["config"] for row in rows) != ORDER:
            raise ValueError(f"{model['id']} trial order differs from {ORDER}")
        cells = [load(row) for row in rows]
        for row, cell in zip(rows, cells):
            if cell is None:
                print(f"| {row['trial']} | {model['id']} | {row['config']} | | | | | | 未跑 |")
                continue
            print(f"| {cell['trial']} | {model['id']} | {row['config']} | {cell['decode_tok_s']:.2f} | "
                  f"{cell['output_tok_s']:.2f} | {cell['mal']:.2f} | {cell['output_tokens']} | "
                  f"{cell['target_start']} | {cell['verdict']} |")
        record = {"cells": cells, "flagged": [c["trial"] for c in cells if c and c["tier"] == "C"],
                  "main_table": model["main_table"]}
        if all(cells):
            record["result"] = judge([cell["decode_tok_s"] for cell in cells])
        else:
            record["result"] = None
        summary["segments"][model["id"]] = record
    print()
    print("| 段 | ClearTree 均值 | OPT-Tree 均值 | 相对提升 | 组内波动 | 前半 | 后半 | 判定 | C 档格 |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for name, record in summary["segments"].items():
        result = record["result"]
        flagged = "、".join(record["flagged"]) or "无"
        if result is None:
            print(f"| {name} | | | | | | | 八格不齐，不判 | {flagged} |")
            continue
        print(f"| {name} | {result['clear_mean']:.2f} | {result['opt_mean']:.2f} | {result['gain']:+.2%} | "
              f"{result['spread']:.2%} | {result['halves'][0]:+.2%} | {result['halves'][1]:+.2%} | "
              f"{result['verdict']} | {flagged} |")
    (RUN / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
