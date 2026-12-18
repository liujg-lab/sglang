"""Draw the calibration figure (predictions before and after c_i and gamma_W).

Reads the concurrency-1 online runs of this session and writes a one-column
FCS figure:
    python3 -I -B tools/plot_calibration.py OUT.svg
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_metrics import RAW, ROUNDS, classify, client_paths, formal_ids

TRIALS = "02 03 05 08".split()
ACCEPT_BIN, BOUND_BIN = 1.5, 0.2

WIDTH, HEIGHT = 235.3, 148
TOP, BOTTOM = 21, 106
BLUE, ORANGE, INK = "#004385", "#C66219", "#1A1A1A"
# key: left edge, right edge, x range, x ticks, y range, y ticks, letter, titles
PANELS = {
    "accept": (30, 113, (0, 9), (0, 3, 6, 9), (0, 8), (0, 2, 4, 6, 8), "a",
               "Total path weight", "Accepted draft tokens"),
    "gain": (148, 231, (0, 1), (0, 0.2, 0.4, 0.6, 0.8, 1), (0, 1), (0, 0.2, 0.4, 0.6, 0.8, 1), "b",
             'Upper bound <tspan font-style="italic">U</tspan>'
             '<tspan font-style="italic" font-size="7.5" dy="2.5">i</tspan>',
             "Weight increase"),
}


def load():
    """Sums per (panel, bin, trial): count, x, uncalibrated, calibrated, measured."""
    sums = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])

    def add(key, *values):
        row = sums[key]
        row[0] += 1
        for index, value in enumerate(values, 1):
            row[index] += value

    for trial in TRIALS:
        directory = RAW / trial
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["concurrency"] == 1 and metrics["scenario"] == "rsteller"
        (client,) = client_paths(directory)
        with client.open(encoding="utf-8") as rows:
            ids = formal_ids(json.loads(line) for line in rows if line.strip())
        with (directory / "draft.log").open(encoding="utf-8", errors="replace") as log:
            for line in log:
                if ROUNDS not in line:
                    continue
                record = json.loads(line.split(ROUNDS, 1)[1])
                if (classify(record, ids) != "formal" or record.get("excluded")
                        or record.get("prefit") is not None):
                    continue
                for item in record["e_rid"].values():
                    mass = item["mass_k"][str(record["k"])]
                    add(("accept", int(item["c_key"] // ACCEPT_BIN), trial),
                        item["c_key"], mass, item["c"] * mass, item["accepted"])
                # One-layer trees and a few other rounds carry no observation.
                for row in (record.get("w_cpg") or {}).get("observations") or []:
                    _, _, _, bound, predicted, actual, _, _ = row
                    index = min(int(bound / BOUND_BIN + 1e-9), 4)
                    add(("gain", index, trial), bound, bound, predicted, actual)
    return sums


def merge(sums, panel, trial=None):
    """Bin means of one panel, over all trials or one: bin -> (n, x, raw, cal, act)."""
    total = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    for (name, index, run), row in sums.items():
        if name == panel and trial in (None, run):
            for i, value in enumerate(row):
                total[index][i] += value
    return {k: (v[0], *(x / v[0] for x in v[1:])) for k, v in sorted(total.items())}


def check(sums):
    """The samples must be those of table 6."""
    for panel, count, bias in (("accept", 42770, -0.0045), ("gain", 166402, 0.0023)):
        rows = [row for key, row in sums.items() if key[0] == panel]
        n = sum(row[0] for row in rows)
        mean_bias = sum(row[3] - row[4] for row in rows) / n
        assert n == count and round(mean_bias, 4) == bias, (panel, n, mean_bias)


def describe(sums):
    parts = []
    for panel, label in (("accept", "(a) by total path weight, bins of 1.5"),
                         ("gain", "(b) by the upper bound U_i, bins of 0.2")):
        cells = "; ".join(
            f"x={x:.3f}: uncalibrated {raw:.3f}, calibrated {cal:.3f}, measured {act:.3f} (n={n})"
            for n, x, raw, cal, act in merge(sums, panel).values()
        )
        parts.append(f"{label}: {cells}.")
    return (
        "Predictions before and after online calibration against the measured values. "
        "Run validate/e2e/2026-12-14-f, trials 02, 03, 05 and 08: RSTeller, Qwen3-VL-2B/32B, "
        "concurrency 1, online stopping and K selection with a fixed width. "
        "Uncalibrated means a coefficient of 1: M_i(K) in (a), and U_i in (b), where it is the "
        "line y=x. Calibrated values are those used at decision time, before the round updated the "
        "coefficients. The weight increase in (b) is that of the total path weight in the window. All series come from the same trees, so this is not a run without "
        "calibration and says nothing about throughput. Each point is the mean of one bin at the "
        "bin's mean x; the error of a single round or layer is not shown. (a) counts requests times "
        "rounds, (b) requests times layers. " + " ".join(parts)
    )


def draw(panel, sums):
    left, right, (x0, x1), x_ticks, (y0, y1), y_ticks, letter, x_title, y_title = PANELS[panel]

    def px(value):
        assert x0 <= value <= x1, (panel, value)
        return left + (value - x0) / (x1 - x0) * (right - left)

    def py(value):
        assert y0 <= value <= y1, (panel, value)
        return BOTTOM - (value - y0) / (y1 - y0) * (BOTTOM - TOP)

    points = merge(sums, panel)
    spread = 0.0
    for index in points:
        runs = [merge(sums, panel, t).get(index) for t in TRIALS]
        for column in (2, 3, 4):
            values = [run[column] for run in runs if run and run[0] >= 2]
            spread = max(spread, py(min(values)) - py(max(values)))
            print(panel, index, column, f"run range {py(min(values)) - py(max(values)):.2f} pt")

    out = ['<g stroke="#D9D9D9" stroke-width="0.75">']
    out += [f'<path d="M{left} {py(t):.2f} H{right}"/>' for t in y_ticks if y0 < t < y1]
    out.append("</g>")
    out.append(f'<rect x="{left}" y="{TOP}" width="{right - left}" height="{BOTTOM - TOP}" '
               'fill="none" stroke="#000000" stroke-width="0.75"/>')
    out.append('<g stroke="#000000" stroke-width="0.75">')
    out += [f'<path d="M{left} {py(t):.2f} h2.5"/>' for t in y_ticks]
    out += [f'<path d="M{px(t):.2f} {BOTTOM} v-2.5"/>' for t in x_ticks]
    out.append("</g>")
    out += [f'<text x="{left - 3}" y="{py(t) + 3:.2f}" text-anchor="end">{t:g}</text>' for t in y_ticks]
    out += [f'<text x="{px(t):.2f}" y="{BOTTOM + 10}" text-anchor="middle">{t:g}</text>' for t in x_ticks]

    def line(column):
        return " ".join(f"{px(p[1]):.2f},{py(p[column]):.2f}" for p in points.values())

    out.append(f'<polyline points="{line(2)}" fill="none" stroke="{ORANGE}" '
               'stroke-width="1.8" stroke-dasharray="5 3"/>')
    out.append(f'<polyline points="{line(3)}" fill="none" stroke="{BLUE}" stroke-width="1.8"/>')
    for _, x, raw, cal, act in points.values():
        out.append(square(px(x), py(raw)) + dot(px(x), py(cal)) + ring(px(x), py(act)))
    mid = (left + right) / 2
    out.append(f'<g text-anchor="middle" font-size="10"><text x="{mid}" y="{BOTTOM + 23}">{x_title}</text>'
               f'<text transform="translate({left - 19} {(TOP + BOTTOM) / 2}) rotate(-90)">{y_title}</text>'
               f'<text x="{mid}" y="{HEIGHT - 4}">({letter})</text></g>')
    return out


def square(x, y):
    return f'<rect x="{x - 2.5:.2f}" y="{y - 2.5:.2f}" width="5" height="5" fill="{ORANGE}"/>'


def dot(x, y):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{BLUE}"/>'


def ring(x, y):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.7" fill="none" stroke="{INK}" stroke-width="1"/>'


def main():
    sums = load()
    check(sums)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="83mm" '
        f'height="{HEIGHT * 0.35278:.2f}mm" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Predictions before and after online calibration</title>',
        f'<desc id="desc">{describe(sums)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        "<g font-family=\"'Times New Roman',Tinos,'TeX Gyre Termes',serif\" "
        f'font-size="9" fill="{INK}">',
        f'<path d="M22 8 h5 M37 8 h5" stroke="{ORANGE}" stroke-width="1.8"/>{square(32, 8)}'
        '<text x="46" y="11">Uncalibrated</text>',
        f'<path d="M109 8 h20" stroke="{BLUE}" stroke-width="1.8"/>{dot(119, 8)}'
        '<text x="133" y="11">Calibrated</text>',
        f'{ring(190, 8)}<text x="197" y="11">Measured</text>',
    ]
    for panel in PANELS:
        out += draw(panel, sums)
    out += ["</g>", "</svg>"]
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
