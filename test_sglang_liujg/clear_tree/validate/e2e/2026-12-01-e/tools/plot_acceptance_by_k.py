import csv
import math
import runpy
from collections import defaultdict
from html import escape
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
TIERS = (2, 4, 8, 16, 32, 64)
MIN_PAIRS = 30
TRIALS = (
    ("01", 1, "预设 K 停层", 212, 108),
    ("02", 1, "联合在线", 542, 108),
    ("03", 4, "预设 K 停层 · 批内选组", 47, 343),
    ("04", 4, "联合在线 · 整批同进同停", 377, 343),
    ("05", 4, "联合在线 · 批内选组", 707, 343),
)


def collect(trial, helpers):
    folder = RUN / "raw" / trial
    (client,) = folder.glob("client.*.jsonl")
    ids = helpers["formal_ids"](helpers["load_jsonl"](client))
    groups = defaultdict(list)
    rounds = helpers["load_rounds"]((folder / "draft.log").read_text(encoding="utf-8"))
    for row in rounds:
        if (
            row.get("excluded")
            or row.get("prefit") is not None
            or helpers["classify"](row, ids) != "formal"
        ):
            continue
        k = row["k"]
        mode = row["k_mode"]
        pairs = []
        for item in row["e_rid"].values():
            predicted = item["c"] * item["mass_k"][str(k)]
            actual = item["accepted"]
            if not (
                math.isfinite(predicted)
                and predicted >= 0
                and 0 <= actual <= min(item["depth"], k)
            ):
                raise ValueError(f"{trial}: invalid acceptance pair at K={k}")
            pairs.append((predicted, actual, mode))
        if (
            len(pairs) != row["e_n"]
            or sum(a for _, a, _ in pairs) != row["accepted"]
            or not math.isclose(
                math.fsum(p for p, _, _ in pairs), row["e_pred"], abs_tol=1e-9
            )
        ):
            raise ValueError(f"{trial}: acceptance pairs disagree with ledger at K={k}")
        groups[k].extend(pairs)
    return groups


def stats(pairs):
    n = len(pairs)
    return (
        n,
        math.fsum(p for p, _, _ in pairs) / n,
        math.fsum(a for _, a, _ in pairs) / n,
        math.fsum(p - a for p, a, _ in pairs) / n,
        math.fsum(abs(p - a) for p, a, _ in pairs) / n,
        sum(mode == "probe" for _, _, mode in pairs),
        sum(mode == "tau" for _, _, mode in pairs),
    )


def text(x, y, label, klass="", anchor="start"):
    return f'<text x="{x}" y="{y}" class="{klass}" text-anchor="{anchor}">{escape(label)}</text>'


def line(x1, y1, x2, y2, klass):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{klass}"/>'


def marker(x, y, series, sparse=False):
    klass = f"mark {series}" + (" sparse" if sparse else "")
    if series == "predicted":
        return f'<rect x="{x - 5:g}" y="{y - 5:g}" width="10" height="10" class="{klass}"/>'
    return f'<circle cx="{x:g}" cy="{y:g}" r="3.5" class="{klass}"/>'


def panel(trial, concurrency, strategy, x, y, data, upper):
    if trial == "04":
        yield f'<rect x="{x - 4}" y="{y - 21}" width="308" height="222" rx="8" class="highlight"/>'
    yield text(x + 12, y, f"{trial}  并发 {concurrency} · {strategy}", "panel-title")
    left, top, bottom = x + 43, y + 20, y + 154
    xs = {k: left + i * 47 for i, k in enumerate(TIERS)}

    def yp(value):
        return round(bottom - (bottom - top) * value / upper, 2)

    for tick in range(upper + 1):
        grid_y = yp(tick)
        yield line(
            left - 10, grid_y, xs[64] + 8, grid_y, "axis" if tick == 0 else "grid"
        )
        yield text(left - 15, grid_y + 4, str(tick), "tick", "end")
    for series, col in (("actual", 2), ("predicted", 1)):
        for a, b in zip(TIERS, TIERS[1:]):
            if a in data and b in data and min(data[a][0], data[b][0]) >= MIN_PAIRS:
                yield line(
                    xs[a], yp(data[a][col]), xs[b], yp(data[b][col]), f"curve {series}"
                )
    yield text(left - 16, bottom + 34, "n", "count", "end")
    for k, pos in xs.items():
        yield text(pos, bottom + 16, str(k), "tick", "middle")
        if k not in data:
            yield text(pos, bottom + 34, "—", "count", "middle")
            continue
        n, pred, actual, _, _, probe, tau = data[k]
        yield marker(pos, yp(pred), "predicted", n < MIN_PAIRS)
        yield marker(pos, yp(actual), "actual", n < MIN_PAIRS)
        yield text(pos, bottom + 34, f"{n:,}", "count", "middle")
        details = f"K={k}；期望 {pred:.3f}，实际 {actual:.3f} token/请求轮；n={n:,}（探测 {probe}，τ 回退 {tau}）"
        yield (
            f'<g class="hit" tabindex="0" aria-label="{escape(details)}">'
            f"<title>{escape(details)}</title>"
            f'<rect x="{pos - 21}" y="{top}" width="42" height="{bottom - top}"/>'
            f'{line(pos, top, pos, bottom, "crosshair")}</g>'
        )


def plot(data):
    yield """<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="638" viewBox="0 0 1056 638" role="img" aria-labelledby="title desc" xml:lang="zh-CN">
<title id="title">RSTeller：期望与实际草稿接受量</title>
<desc id="desc">五个面板分别展示试验 01 至 05。按每轮实际选用的共享验证预算 K 分组，对同一批请求轮的预测与实测取均值。实际接受数不含额外 token。</desc>
<style>
  svg { --bg:#fff; --ink:#191919; --muted:#565e66; --grid:#dde2e7; --axis:#98a1aa; --focus:#e7edf5; --pred:#257de0; --actual:#d65b20; font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif; }
  @media screen and (prefers-color-scheme: dark) {
    svg { --bg:#191919; --ink:#efefef; --muted:#b9c0c8; --grid:#41464c; --axis:#818a93; --focus:#303d4e; --pred:#338ced; --actual:#e76624; }
  }
  .surface { fill:var(--bg); }
  .highlight { fill:none; stroke:var(--focus); stroke-width:2; }
  text { fill:var(--ink); font-size:15px; }
  .heading { font-size:24px; font-weight:700; }
  .panel-title { font-size:14px; font-weight:700; }
  .tick,.count,.note { fill:var(--muted); font-size:13px; }
  .tick,.count { font-variant-numeric:tabular-nums; }
  .grid { stroke:var(--grid); }
  .axis { stroke:var(--axis); }
  .predicted { --series:var(--pred); }
  .actual { --series:var(--actual); }
  .curve { stroke:var(--series); stroke-width:2.2; stroke-linecap:round; }
  .curve.predicted { stroke-dasharray:5 4; }
  .mark { fill:var(--series); stroke:var(--bg); stroke-width:1; }
  .mark.sparse { fill:var(--bg); stroke:var(--series); stroke-width:1.6; }
  .mark.sparse.actual { fill:none; }
  .hit rect { fill:transparent; }
  .crosshair { stroke:var(--axis); opacity:0; pointer-events:none; }
  .hit:hover .crosshair,.hit:focus .crosshair { opacity:1; }
</style>
<rect width="1056" height="638" class="surface"/>"""
    yield text(528, 31, "RSTeller：期望与实际草稿接受量", "heading", "middle")
    yield line(251, 60, 284, 60, "curve predicted")
    yield marker(267, 60, "predicted")
    yield text(293, 65, "期望接受量 cMᵢ(K)")
    yield line(534, 60, 568, 60, "curve actual")
    yield marker(551, 60, "actual")
    yield text(576, 65, "实际草稿接受量（不含额外 token）")
    upper = math.ceil(
        max(max(row[1:3]) for rows in data.values() for row in rows.values())
    )
    for trial, concurrency, strategy, x, y in TRIALS:
        yield from panel(trial, concurrency, strategy, x, y, data[trial], upper)
    for y in (195, 430):
        yield f'<text transform="translate(24 {y}) rotate(-90)" text-anchor="middle">接受量（token / 请求轮）</text>'
    yield text(528, 567, "实际选用的共享验证预算 K（离散档位）", anchor="middle")
    yield text(
        528,
        597,
        "每组使用相同请求轮配对取均值。n 为请求轮数；空心点表示 n < 30，不连线。",
        "note",
        "middle",
    )
    yield text(
        528,
        620,
        "数据：2026-12-01-e，Qwen3-VL，RSTeller 100 条/组。各点为在线选档后的条件均值，不代表固定 K 的扫描结果。",
        "note",
        "middle",
    )
    yield "</svg>"


def main():
    helpers = runpy.run_path(str(RUN / "tools" / "table_metrics.py"))
    data = {
        trial: {
            k: stats(points) for k, points in sorted(collect(trial, helpers).items())
        }
        for trial, *_ in TRIALS
    }
    header = (
        "trial",
        "concurrency",
        "policy",
        "k",
        "request_rounds",
        "expected_mean",
        "actual_mean",
        "mean_error",
        "mean_absolute_error",
        "probe_request_rounds",
        "tau_request_rounds",
    )
    with (RUN / "acceptance_by_k.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        for trial, concurrency, strategy, *_ in TRIALS:
            for k, (n, expected, actual, delta, mae, probe, tau) in data[trial].items():
                writer.writerow(
                    (
                        trial,
                        concurrency,
                        strategy,
                        k,
                        n,
                        *(f"{v:.9f}" for v in (expected, actual, delta, mae)),
                        probe,
                        tau,
                    )
                )
    (RUN / "acceptance_by_k.svg").write_text(
        "\n".join(plot(data)) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
