"""Fill run.md results from per-cell metrics.json files."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())


def _load(trial):
    metrics = RAW / trial / "metrics.json"
    void = RAW / trial / "void.json"
    if metrics.is_file():
        return json.loads(metrics.read_text())
    if void.is_file():
        return json.loads(void.read_text())
    return None


def chosen(trial):
    """Prefer a measured rerun over a voided original."""
    rerun = _load(f"{trial}r")
    original = _load(trial)
    note = None
    if rerun and rerun.get("decode_tok_s") is not None:
        note = f"{trial} 作废，由 {trial}r 补跑，不在原交错位置"
        return rerun, note
    if original and original.get("decode_tok_s") is not None:
        return original, None
    if original and str(original.get("verdict", "")).startswith("作废"):
        return original, None
    if rerun:
        return rerun, f"{trial} 与 {trial}r 都作废"
    return None, None


def num(value, digits=2):
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def pct(value):
    if value is None:
        return ""
    return f"{100 * float(value):.1f}%"


def primary(row, concurrency):
    if row is None:
        return None
    return row.get("decode_tok_s") if int(concurrency) == 1 else row.get("output_tok_s")


def mean(rows, key):
    values = [row.get(key) for row in rows if row and row.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def rows_for(numbers):
    found = []
    notes = []
    for trial in numbers:
        row, note = chosen(f"{trial:02d}")
        if note:
            notes.append(note)
        if row and row.get("decode_tok_s") is not None:
            found.append(row)
    return found, notes


def rel(experiment, control):
    if not experiment or not control:
        return None
    return experiment / control - 1


def direction(left, right):
    if left is None or right is None or left == 0 or right == 0:
        return "缺数据"
    if left > 0 and right > 0:
        return "两块都更高"
    if left < 0 and right < 0:
        return "两块都更低"
    return "两块方向不一致"


def theta_text(row):
    ratios = row.get("theta") if row else None
    if not isinstance(ratios, dict) or not ratios:
        return ""
    return " ".join(f"{key}:{num(ratios[key], 3)}" for key in sorted(ratios, key=lambda item: (len(item), item)))


def policy_cell(rows, field, stat):
    values = []
    for row in rows:
        item = (row.get("policy") or {}).get(field) or {}
        if item.get(stat) is not None:
            values.append(item[stat])
    if not values:
        return None
    return sum(values) / len(values)


def publish():
    by_trial = {}
    notes = []
    measured = []
    for trial in META["trials"]:
        row, note = chosen(trial["trial"])
        by_trial[trial["trial"]] = row
        if note:
            notes.append(note)
        if row and row.get("decode_tok_s") is not None:
            measured.append(row)
    text = (RUN / "run.md").read_text()
    head = text.split("\n## 结果\n", 1)[0].rstrip()
    body = _render(by_trial, notes)
    (RUN / "run.md").write_text(head + "\n\n## 结果\n\n" + body)
    passed = bool(measured) and all(row.get("tier") == "pass" for row in measured)
    summary = {"run_id": META["run_id"], "passed": passed, "trials": measured, "notes": notes}
    checks = {
        "run_id": RUN.name,
        "passed": passed,
        "measured": len(measured),
        "expected": len(META["trials"]),
        "notes": notes,
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
    (RAW / "tables.json").write_text(json.dumps({"notes": notes, "trials": measured}, indent=2, ensure_ascii=False) + "\n")
    _index("跑完" if len(measured) == len(META["trials"]) else f"停在 {len(measured)} 格有客户端结果")


def _index(status):
    readme = RUN.parent / "README.md"
    body = readme.read_text()
    old = "| `2026-12-14-f` |"
    if old not in body:
        return
    line = body.split(old, 1)[1].split("\n", 1)[0]
    if "未跑" not in line and "停在" not in line and "跑完" not in line:
        return
    replacement = line
    for token in ("未跑", "停在", "跑完"):
        if token in replacement:
            # Replace only the result cell, which is the third column.
            parts = replacement.split("|")
            if len(parts) >= 4:
                parts[3] = f" {status} "
                replacement = "|".join(parts)
            break
    readme.write_text(body.replace(old + line, old + replacement, 1))


def _cell_line(trial, spec):
    row, _note = chosen(trial)
    gamma = "—" if spec["config"] == "F" else ("" if row is None else row.get("gamma_first") or "")
    gamma_last = "—" if spec["config"] == "F" else ("" if row is None else row.get("gamma_last") or "")
    samples = "—" if spec["config"] == "F" else ("" if row is None else row.get("samples_first") or "")
    samples_last = "—" if spec["config"] == "F" else ("" if row is None else row.get("samples_last") or "")
    solved = "—" if spec["config"] == "F" else ("" if row is None else str(row.get("solve_failed") if row.get("solve_failed") is not None else ""))
    verdict = "未跑" if row is None else row.get("verdict") or ""
    return (
        f"| {trial} | {spec['table']} | {spec['concurrency']} | {spec['config']} | {spec['rho']} | {spec['block']} | "
        f"{num(None if row is None else row.get('decode_tok_s'))} | "
        f"{num(None if row is None else row.get('output_tok_s'))} | "
        f"{num(None if row is None else row.get('round_tok_s'))} | "
        f"{num(None if row is None else row.get('accepted_mean'))} | "
        f"{num(None if row is None else row.get('depth_mean'))} | "
        f"{num(None if row is None else row.get('k_mean'))} | "
        f"{'' if row is None else row.get('measured_rounds') or ''} | "
        f"{gamma} | {gamma_last} | {samples} | {samples_last} | {solved} | {verdict} |"
    )


def _avg_line(concurrency, label, numbers, key_primary):
    found, _notes = rows_for(numbers)
    return (
        f"| {concurrency} | {label} | {num(mean(found, key_primary))} | {num(mean(found, 'round_tok_s'))} | "
        f"{num(mean(found, 'accepted_mean'))} | {num(mean(found, 'depth_mean'))} | {num(mean(found, 'k_mean'))} | "
        f"{pct(mean(found, 'uncovered_ratio'))} | {num(mean(found, 'layer_ms'))} | "
        f"{num(mean(found, 'hold_median'))} | {num(mean(found, 'q_median'))} | "
        f"{pct(mean(found, 'hold_coverage'))} | {len(found)} |"
    )


def _block(concurrency, block, label, experiment, control):
    exp, _ = rows_for(experiment)
    ctrl, _ = rows_for(control)
    left = mean(exp, "decode_tok_s" if concurrency == 1 else "output_tok_s")
    right = mean(ctrl, "decode_tok_s" if concurrency == 1 else "output_tok_s")
    return (
        f"| {concurrency} | {block} | {label} | {num(right)} | {num(left)} | {pct(rel(left, right))} |"
    ), rel(left, right)


def _price_line(concurrency, rho, numbers, count):
    found, _notes = rows_for(numbers)
    key = "decode_tok_s" if concurrency == 1 else "output_tok_s"
    ids = " ".join(f"{row.get('trial')}" for row in found)
    theta = " ".join(theta_text(row) for row in found)
    return (
        f"| {concurrency} | {rho} | {num(mean(found, key))} | {num(mean(found, 'round_tok_s'))} | "
        f"{num(mean(found, 'accepted_mean'))} | {num(mean(found, 'depth_mean'))} | {num(mean(found, 'k_mean'))} | "
        f"{pct(mean(found, 'cap_ratio'))} | {theta} | {len(found)} | {ids} |  |"
    )


def _policy_line(concurrency, label, numbers):
    found, _notes = rows_for(numbers)
    fields = (
        ("policy_plan_ms", "mean"), ("policy_plan_ms", "p50"), ("policy_plan_ms", "p90"),
        ("policy_grow_ms", "mean"), ("policy_grow_ms", "p50"), ("policy_grow_ms", "p90"),
        ("policy_final_k_ms", "mean"), ("policy_final_k_ms", "p50"), ("policy_final_k_ms", "p90"),
        ("policy_recv_ms", "mean"), ("policy_recv_ms", "p50"), ("policy_recv_ms", "p90"),
    )
    cells = " | ".join(num(policy_cell(found, name, stat)) for name, stat in fields)
    decision = mean([{ "decision": (row.get("policy") or {}).get("decision_mean") } for row in found], "decision")
    share = mean([{ "share": (row.get("policy") or {}).get("share") } for row in found], "share")
    return f"| {concurrency} | {label} | {cells} | {num(decision)} | {pct(share)} |"


def _pair(bucket):
    if not bucket or not bucket.get("n"):
        return None, None, None, 0
    n = bucket["n"]
    return bucket["bias"] / n, bucket["abs"] / n, (bucket["abs"] / bucket["actual"] if bucket["actual"] else None), n


def _ratio(bucket):
    if not bucket or not bucket.get("pred"):
        return ""
    return f"{bucket['actual'] / bucket['pred']:.3f}（{bucket['n']}）"


def _render(by_trial, notes):
    specs = {trial["trial"]: trial for trial in META["trials"]}
    lines = [
        "### 开跑前检查",
        "",
        "拟合头、sha256 和捕图见 `raw/00/fit-header.json` 与 `raw/reuse/target-captures.json`。",
        "",
        "### 逐格结果",
        "",
        "γ 和样本数按宽度写成 `W:值`。验收列的「通过」包括 `check_wcpg_widths.py` 的 `passed=true`。",
        "",
        "| 轮次 | 表 | 并发 | 配置 | ρ | 块 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 接受量 | 平均树深 | 平均 K | 计入轮 | γ 首 | γ 末 | 样本首 | 样本末 | solve_failed | 验收 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|",
    ]
    for trial in META["trials"]:
        spec = dict(trial)
        spec["table"] = trial.get("table")
        spec["block"] = "—" if trial.get("block") in (None, "—") else trial["block"]
        lines.append(_cell_line(trial["trial"], spec))
    lines.extend(["", "### 出错与补跑记录", ""])
    if notes:
        lines.extend(f"- {note}" for note in notes)
    else:
        lines.append("没有作废格。")
    c_rows = [row for row in by_trial.values() if row and row.get("tier") == "C"]
    lines.extend(["", "汇总表用到的 C 档格及失败项：", ""])
    if c_rows:
        lines.extend(f"- {row.get('trial')}：{row.get('verdict')}" for row in c_rows)
    else:
        lines.append("没有。")
    lines.extend([
        "",
        "### 表 4：固定、在线与批内选组（同场 4 次均值）",
        "",
        "| 并发 | 配置 | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K | 末层未入窗占比 | 建树（ms） | H（ms） | Q（ms） | H 覆盖率 | 次数 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _avg_line(1, "固定 $(D_0,K_0)$", [1, 4, 6, 7], "decode_tok_s"),
        _avg_line(1, "在线", [2, 3, 5, 8], "decode_tok_s"),
        _avg_line(4, "固定 $(D_0,K_0)$", [9, 14, 17, 18], "output_tok_s"),
        _avg_line(4, "在线", [10, 13, 16, 19], "output_tok_s"),
        _avg_line(4, "在线（批内选组）", [11, 12, 15, 20], "output_tok_s"),
        "",
        "### 表 4（续一）：块内差",
        "",
        "块内差是同一块内两次均值之比减 1。",
        "",
        "| 并发 | 块 | 比较 | 对照两次均值 | 实验两次均值 | 相对变化 |",
        "|---:|---:|---|---:|---:|---:|",
    ])
    b1, d1 = _block(1, 1, "在线 相对 固定", [2, 3], [1, 4])
    b2, d2 = _block(1, 2, "在线 相对 固定", [5, 8], [6, 7])
    b3, d3 = _block(4, 1, "在线 相对 固定", [10, 13], [9, 14])
    b4, d4 = _block(4, 1, "批内选组 相对 在线", [11, 12], [10, 13])
    b5, d5 = _block(4, 2, "在线 相对 固定", [16, 19], [17, 18])
    b6, d6 = _block(4, 2, "批内选组 相对 在线", [15, 20], [16, 19])
    lines.extend([
        b1, b2, b3, b4, b5, b6, "",
        "同一并发两块的方向：",
        f"- 并发 1，在线 相对 固定：{direction(d1, d2)}",
        f"- 并发 4，在线 相对 固定：{direction(d3, d5)}",
        f"- 并发 4，批内选组 相对 在线：{direction(d4, d6)}",
        "",
        "### 表 11：决策开销（ms/轮）",
        "",
        "并发 4 只统计 b≥2 的轮。合计为 plan、grow、final_k 的均值之和；占整轮为合计均值除以同组 `price_ms` 均值。",
        "",
        "| 并发 | 配置 | plan 均值 | plan p50 | plan p90 | grow 均值 | grow p50 | grow p90 | final_k 均值 | final_k p50 | final_k p90 | recv 均值 | recv p50 | recv p90 | 合计均值 | 占整轮 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _policy_line(1, "固定", [1, 4, 6, 7]),
        _policy_line(1, "在线", [2, 3, 5, 8]),
        _policy_line(4, "固定", [9, 14, 17, 18]),
        _policy_line(4, "在线", [10, 13, 16, 19]),
        _policy_line(4, "批内选组", [11, 12, 15, 20]),
        "",
        "### 表 5：价格缩放",
        "",
        "ρ=1 取本场表 4 的在线（并发 1）和批内选组（并发 4）。θ 比值按批大小写成 `b:值`。",
        "",
        "| 并发 | ρ | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K | 触顶占比 | θ 比值 | 次数 | 第 1 次 | 第 2 次 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _price_line(1, 0.5, [21, 28], 2),
        _price_line(1, 0.75, [22, 27], 2),
        _price_line(1, 1, [2, 3, 5, 8], 4),
        _price_line(1, 1.5, [23, 26], 2),
        _price_line(1, 2, [24, 25], 2),
        _price_line(4, 0.5, [29, 36], 2),
        _price_line(4, 0.75, [30, 35], 2),
        _price_line(4, 1, [11, 12, 15, 20], 4),
        _price_line(4, 1.5, [31, 34], 2),
        _price_line(4, 2, [32, 33], 2),
        "",
        "### 表 6：预测误差",
        "",
        *_table6(),
        "",
        "### 主表 Qwen3-VL（37–48）",
        "",
        "| 轮次 | 负载 | 并发 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 接受量 | 平均树深 | 平均 K | 宽度占比 | 探测轮占比 | 超集轮占比 | 换宽次数 | GSM8K 准确率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ])
    for trial in META["trials"]:
        if trial["group"] != "main":
            continue
        row = by_trial.get(trial["trial"]) or {}
        share = row.get("width_share") or {}
        share_text = " ".join(f"{width}:{pct(share[width])}" for width in sorted(share, key=int))
        accuracy = row.get("accuracy") or {}
        acc = accuracy.get("accuracy") if isinstance(accuracy, dict) else None
        lines.append(
            f"| {trial['trial']} | {trial['dataset']} | {trial['concurrency']} | "
            f"{num(row.get('decode_tok_s'))} | {num(row.get('output_tok_s'))} | {num(row.get('round_tok_s'))} | "
            f"{num(row.get('accepted_mean'))} | {num(row.get('depth_mean'))} | {num(row.get('k_mean'))} | "
            f"{share_text} | {pct(row.get('probe_share'))} | {pct(row.get('superset_share'))} | "
            f"{len(row.get('switches') or [])} | {'' if acc is None else pct(acc) if trial['dataset'] != 'gsm8k' else num(acc, 3)} |"
        )
    lines.extend(["", "### 在线选宽下的 W-CPG 学习（37–48）", "", *_learning(), "", "### 换宽事件（37–48）", ""])
    lines.append("| 轮次 | rpc_seq | 批档 | 旧宽度 | 新宽度 | 新宽度首条 ordinary 轮的 γ_W | 该宽度当时样本数 | 样本来源 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---|")
    any_switch = False
    for trial in META["trials"]:
        if trial["group"] != "main":
            continue
        row = by_trial.get(trial["trial"]) or {}
        for event in row.get("switches") or []:
            any_switch = True
            lines.append(
                f"| {trial['trial']} | {event.get('rpc_seq')} | {event.get('batch_bucket')} | "
                f"{event.get('old')} | {event.get('new')} | {event.get('gamma')} | "
                f"{event.get('samples')} | {event.get('sample_source')} |"
            )
    if not any_switch:
        lines.append("|  |  |  |  |  |  |  |  |")
    lines.extend(["", "### 图 1 与图 5 的实测中位数（41：RSTeller，并发 1）", "", *_figures(), "", "### 结论", ""])
    lines.append("- 表 4、表 5 和主表的数字在上面的汇总里。")
    lines.append("- 未跑或停下的格见逐格验收列。")
    lines.append("")
    return "\n".join(lines)


def _table6():
    buckets = {"accept": [], "delta": [], "hold": [], "tk": []}
    depth = {name: [] for name in ("2", "3", "4", "5", "6", "ge7")}
    bands = {name: [] for name, _test in (
        ("lt_0.1", None), ("0.1_0.2", None), ("0.2_0.4", None),
        ("0.4_0.6", None), ("0.6_0.8", None), ("ge_0.8", None),
    )}
    for numbers, concurrency in (([2, 3, 5, 8], 1), ([10, 13, 16, 19], 4)):
        found, _notes = rows_for(numbers)
        for row in found:
            calib = row.get("calib") or {}
            for key in buckets:
                if calib.get(key):
                    buckets[key].append((concurrency, calib[key]))
            for name, bucket in (calib.get("depth") or {}).items():
                depth.setdefault(name, []).append((concurrency, bucket))
            for name, bucket in (calib.get("u") or {}).items():
                bands.setdefault(name, []).append((concurrency, bucket))
    def merged(pairs, concurrency):
        out = {"n": 0, "bias": 0.0, "abs": 0.0, "pred": 0.0, "actual": 0.0}
        for item_concurrency, bucket in pairs:
            if item_concurrency != concurrency or not bucket:
                continue
            for key in out:
                out[key] += bucket.get(key, 0)
        return out
    lines = [
        "并发 1 取 O，并发 4 取 O。层耗时的逐层预测不在 `d_round` 里，这一行留空。$H$ 用 `h_pred_ms` 对 `hold_ms`，$T_K$ 用 `verify_pred_ms` 对 `t_k_us/1000`。",
        "",
        "| 并发 | 预测量 | 实测量 | 统计单位 | 样本数 | 平均偏差 | 平均绝对误差 | 相对误差 |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    labels = (
        ("accept", "$c_i M_i(K)$", "草稿接受数", "请求轮"),
        ("delta", "$\\widehat{\\Delta M_i}$", "路径权重实际增量", "请求层"),
        ("hold", "$\\widehat H(K)$", "$H$", "轮"),
        ("tk", "$\\widehat T(K)$", "$T_K$", "轮"),
    )
    for concurrency in (1, 4):
        lines.append(f"| {concurrency} | $\\widehat C_{{\\mathrm{{layer}}}}$ | 层耗时 | 层 |  |  |  |  |")
        for key, pred, actual, unit in labels:
            bias, absolute, relative, n = _pair(merged(buckets[key], concurrency))
            lines.append(
                f"| {concurrency} | {pred} | {actual} | {unit} | {n or ''} | {num(bias, 4)} | {num(absolute, 4)} | {num(relative, 4)} |"
            )
    lines.extend([
        "",
        "按新层深度分组：ΣΔM / Σ预测，括号内为样本数。",
        "",
        "| 并发 | 深度 2 | 深度 3 | 深度 4 | 深度 5 | 深度 6 | 深度 ≥7 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for concurrency in (1, 4):
        cells = " | ".join(_ratio(merged(depth.get(name, []), concurrency)) for name in ("2", "3", "4", "5", "6", "ge7"))
        lines.append(f"| {concurrency} | {cells} |")
    lines.extend([
        "",
        "按 U 分组：ΣΔM / Σ预测，括号内为样本数。U 取观测行的上界列。",
        "",
        "| 并发 | U<0.1 | 0.1–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | ≥0.8 | 总体 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for concurrency in (1, 4):
        cells = " | ".join(
            _ratio(merged(bands.get(name, []), concurrency))
            for name in ("lt_0.1", "0.1_0.2", "0.2_0.4", "0.4_0.6", "0.6_0.8", "ge_0.8")
        )
        lines.append(f"| {concurrency} | {cells} | {_ratio(merged(buckets['delta'], concurrency))} |")
    return lines


def _learning():
    lines = [
        "| 轮次 | 轮型 | 建树宽度 | 轮数 | eligible | 已提交 | 不学原因 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    found = False
    for trial in META["trials"]:
        if trial["group"] != "main":
            continue
        path = RAW / trial["trial"] / "check_wcpg_widths.json"
        if not path.is_file():
            continue
        try:
            report = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for width, stats in sorted((report.get("by_width") or {}).items(), key=lambda item: int(item[0])):
            for kind, counts in (stats.get("by_kind") or {}).items():
                found = True
                skips = stats.get("skips") or {}
                skip_text = " ".join(f"{name}:{count}" for name, count in sorted(skips.items()))
                lines.append(
                    f"| {trial['trial']} | {kind} | {width} | "
                    f"{counts.get('eligible', 0) + counts.get('skipped', 0)} | {counts.get('eligible', 0)} | "
                    f"{counts.get('committed', 0)} | {skip_text} |"
                )
    if not found:
        lines.append("|  |  |  |  |  |  |  |")
    return lines


def _figures():
    row, _note = chosen("41")
    figures = (row or {}).get("figures") or {}
    quotes = (row or {}).get("quotes") or {}
    lines = [
        "| 项 | 中位数 |",
        "|---|---:|",
        f"| 每轮建树（ms） | {num(figures.get('layer_ms'))} |",
        f"| 每层（ms） | {num(figures.get('per_layer_ms'))} |",
        f"| 平均层数 | {num(figures.get('mean_layers'))} |",
        f"| 发窗后草稿端工作 `post_ms`（ms） | {num(figures.get('post_ms'))} |",
        f"| $T_K$（ms） | {num(figures.get('t_k_ms'))} |",
        f"| $H$（ms） | {num(figures.get('hold_ms'))} |",
        f"| $Q$（ms） | {num(figures.get('q_ms'))} |",
        "",
        "图 5 的 $J_{\\mathrm{stop}}(K)$ 取 `verify_quotes`。日志没有把 $\\theta\\widehat T(K)$ 和层门槛拆开，这两列留空。$cM(K)$ 是该轮请求 $c\\times mass_k$ 的均值，再取轮次中位数。",
        "",
        "| $K$ | $cM(K)$ | $J_{\\mathrm{stop}}(K)$ |",
        "|---:|---:|---:|",
    ]
    cm = quotes.get("cm") or {}
    stop = quotes.get("j_stop") or {}
    for k in ("2", "4", "8", "16", "32"):
        lines.append(f"| {k} | {num(cm.get(k), 4)} | {num(stop.get(k), 4)} |")
    share = quotes.get("share")
    lines.append("")
    lines.append(f"计入轮占比（每个 $K\\le32$ 都有报价）：{pct(share)}")
    return lines
