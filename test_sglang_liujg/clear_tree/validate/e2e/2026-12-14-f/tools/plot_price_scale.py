"""Draw the price-scale figure (rate and mean tree depth against rho).

Reads raw/NN/metrics.json of this run and writes a one-column FCS figure:
    python3 -I -B tools/plot_price_scale.py OUT.svg
"""

import json
import math
import sys
from pathlib import Path
from statistics import mean

RAW = Path(__file__).resolve().parent.parent / "raw"
TRIALS = {
    1: {0.5: "21 28", 0.75: "22 27", 1: "02 03 05 08", 1.5: "23 26", 2: "24 25"},
    4: {0.5: "29 36", 0.75: "30 35", 1: "11 12 15 20", 1.5: "31 34", 2: "32 33"},
}
RATE = {1: "decode_tok_s", 4: "output_tok_s"}

WIDTH, HEIGHT = 235.3, 163
TOP, BOTTOM = 31, 123
PANEL_W, PAD = 76, 8
LEFT = {1: 30, 4: 137}
BLUE, ORANGE, INK = "#004385", "#C66219", "#1A1A1A"
# Both rate axes cover the same span relative to rho=1.
LOW, HIGH = 56 / 61.2025, 62 / 61.2025
RATE_TICKS = {1: (56, 58, 60, 62), 4: (155, 160, 165)}
# This range keeps the depth markers clear of the rate markers.
DEPTH_LOW, DEPTH_HIGH = 1, 8
DEPTH_TICKS = (2, 4, 6, 8)


def load():
    data = {}
    for conc, cells in TRIALS.items():
        for rho, trials in cells.items():
            runs = [
                json.loads((RAW / t / "metrics.json").read_text(encoding="utf-8"))
                for t in trials.split()
            ]
            for run in runs:
                assert run["concurrency"] == conc and float(run["rho"]) == rho
                assert run["scenario"] == "rsteller"
            rates = [run[RATE[conc]] for run in runs]
            data[conc, rho] = rates, mean(run["depth_mean"] for run in runs)
    return data


def describe(data):
    parts = []
    for conc in TRIALS:
        cells = "; ".join(
            f"rho={rho:g}: {mean(data[conc, rho][0]):.2f} "
            f"[{min(data[conc, rho][0]):.2f}, {max(data[conc, rho][0]):.2f}], "
            f"depth {data[conc, rho][1]:.2f}"
            for rho in TRIALS[conc]
        )
        parts.append(f"Concurrency {conc}: {cells}.")
    return (
        "Rate and mean tree depth when the decision uses the price rho*theta. "
        "Run validate/e2e/2026-12-14-f, RSTeller, Qwen3-VL-2B/32B, online stopping "
        "and K selection with fixed widths. The rate is the decoding rate at "
        "concurrency 1 and the end-to-end output throughput at concurrency 4. "
        "Points are means of 4 runs at rho=1 and of 2 runs elsewhere; error bars on "
        "the rate are the lowest and highest run. The depth of repeated runs differs "
        "by at most 0.05 layers and has no error bar. " + " ".join(parts) + " "
        "Within run-to-run variation of rho=1: rho=0.75 at concurrency 1 and rho=1.5 "
        "at concurrency 4. Concurrency 4 uses in-batch group selection, not the "
        "default whole-batch rule. The rho=1 runs came first, so drift within the "
        "session is not cancelled. The rate axes do not start at zero and differ "
        "between panels, but both span the same range relative to rho=1; the depth "
        "axis is the same in both. The crossing of the two lines has no meaning."
    )


def panel(conc, data):
    left, right = LEFT[conc], LEFT[conc] + PANEL_W
    base = mean(data[conc, 1][0])
    low, high = base * LOW, base * HIGH

    def px(rho):
        return left + PAD + (math.log2(rho) + 1) / 2 * (PANEL_W - 2 * PAD)

    def scale(value, lo, hi):
        assert lo <= value <= hi, (conc, value, lo, hi)
        return BOTTOM - (value - lo) / (hi - lo) * (BOTTOM - TOP)

    def ry(value):
        return scale(value, low, high)

    def dy(value):
        return scale(value, DEPTH_LOW, DEPTH_HIGH)

    out = ['<g stroke="#D9D9D9" stroke-width="0.75">']
    eps = 1e-6
    ticks = [t for t in RATE_TICKS[conc] if low - eps <= t <= high + eps]
    assert len(ticks) == len(RATE_TICKS[conc])
    y_tick = {t: ry(min(max(t, low), high)) for t in ticks}
    for t in ticks:
        if TOP + 0.5 < y_tick[t] < BOTTOM - 0.5:
            out.append(f'<path d="M{left} {y_tick[t]:.2f} H{right}"/>')
    out.append("</g>")
    out.append(
        f'<rect x="{left}" y="{TOP}" width="{PANEL_W}" height="{BOTTOM - TOP}" '
        'fill="none" stroke="#000000" stroke-width="0.75"/>'
    )
    out.append('<g stroke="#000000" stroke-width="0.75">')
    for t in ticks:
        out.append(f'<path d="M{left} {y_tick[t]:.2f} h2.5"/>')
    for d in DEPTH_TICKS:
        out.append(f'<path d="M{right} {dy(d):.2f} h-2.5"/>')
    for rho in TRIALS[conc]:
        out.append(f'<path d="M{px(rho):.2f} {BOTTOM} v-2.5"/>')
    out.append("</g>")
    for t in ticks:
        out.append(f'<text x="{left - 3}" y="{y_tick[t] + 3:.2f}" text-anchor="end">{t}</text>')
    for d in DEPTH_TICKS:
        out.append(f'<text x="{right + 3}" y="{dy(d) + 3:.2f}">{d}</text>')
    for rho in TRIALS[conc]:
        out.append(
            f'<text x="{px(rho):.2f}" y="{BOTTOM + 10}" text-anchor="middle" '
            f'font-size="8">{rho:g}</text>'
        )

    points = " ".join(f"{px(r):.2f},{dy(data[conc, r][1]):.2f}" for r in TRIALS[conc])
    out.append(
        f'<polyline points="{points}" fill="none" stroke="{ORANGE}" '
        'stroke-width="1.8" stroke-dasharray="5 3"/>'
    )
    for rho in TRIALS[conc]:
        x, y = px(rho), dy(data[conc, rho][1])
        out.append(f'<rect x="{x - 2.7:.2f}" y="{y - 2.7:.2f}" width="5.4" height="5.4" fill="{ORANGE}"/>')

    points = " ".join(f"{px(r):.2f},{ry(mean(data[conc, r][0])):.2f}" for r in TRIALS[conc])
    out.append(f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="1.8"/>')
    for rho in TRIALS[conc]:
        rates = data[conc, rho][0]
        x, y, y1, y2 = px(rho), ry(mean(rates)), ry(max(rates)), ry(min(rates))
        out.append(
            f'<path d="M{x:.2f} {y1:.2f} V{y2:.2f} M{x - 2.5:.2f} {y1:.2f} h5 '
            f'M{x - 2.5:.2f} {y2:.2f} h5" stroke="{BLUE}" stroke-width="1" fill="none"/>'
        )
        out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.7" fill="{BLUE}"/>')

    mid = left + PANEL_W / 2
    out.append(f'<text x="{mid}" y="{TOP - 5}" text-anchor="middle">Concurrency {conc}</text>')
    letter = {1: "a", 4: "b"}[conc]
    out.append(f'<text x="{mid}" y="{HEIGHT - 4}" text-anchor="middle" font-size="10">({letter})</text>')
    return out


def main():
    data = load()
    middle, centre = (TOP + BOTTOM) / 2, (LEFT[1] + LEFT[4] + PANEL_W) / 2
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="83mm" '
        f'height="{HEIGHT * 0.35278:.2f}mm" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Rate and mean tree depth against the price scale</title>',
        f'<desc id="desc">{describe(data)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        "<g font-family=\"'Times New Roman',Tinos,'TeX Gyre Termes',serif\" "
        f'font-size="9" fill="{INK}">',
        f'<path d="M50 8 H70" stroke="{BLUE}" stroke-width="1.8"/>'
        f'<circle cx="60" cy="8" r="2.7" fill="{BLUE}"/><text x="74" y="11">Rate</text>',
        f'<path d="M108 8 h5 M123 8 h5" stroke="{ORANGE}" stroke-width="1.8"/>'
        f'<rect x="115.3" y="5.3" width="5.4" height="5.4" fill="{ORANGE}"/>'
        '<text x="132" y="11">Mean tree depth</text>',
    ]
    for conc in TRIALS:
        out += panel(conc, data)
    out += [
        '<g text-anchor="middle" font-size="10">',
        f'<text x="{centre}" y="{BOTTOM + 23}">Price scale <tspan font-style="italic">ρ</tspan> (log scale)</text>',
        f'<text transform="translate(10 {middle}) rotate(-90)">Rate (tokens/s)</text>',
        f'<text transform="translate({WIDTH - 4} {middle}) rotate(-90)">Mean tree depth (layers)</text>',
        "</g>",
        "</g>",
        "</svg>",
    ]
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


main()
