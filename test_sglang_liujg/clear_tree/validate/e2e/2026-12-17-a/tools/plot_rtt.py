"""Draw table 13 as a figure: rate and accepted tokens against the added delay.

Reads summary.json of this run and writes a one-column FCS figure:
    python3 -I -B tools/plot_rtt.py OUT.svg
"""

import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent
DELTAS = (0, 5, 10, 20)
CONFIGS = ("F", "O")
NAME = {"F": "Fixed", "O": "w/o width"}

WIDTH, HEIGHT = 235.3, 163
TOP, BOTTOM = 31, 123
PANEL_W, PAD = 72, 7
LEFT = {1: 30, 4: 140}
BLUE, ORANGE, INK = "#004385", "#C66219", "#1A1A1A"
COLOR = {"F": ORANGE, "O": BLUE}
# Rate lines sit in the upper part of each panel and accepted lines in the
# lower part, so the two metrics never cross.
RATE_RANGE = {1: (32, 62), 4: (90, 170)}
RATE_TICKS = {1: (40, 50, 60), 4: (100, 120, 140, 160)}
ACC_RANGE = {1: (3.1, 4.0), 4: (9.8, 12.4)}
ACC_TICKS = {1: (3.2, 3.6, 4.0), 4: (10, 11, 12)}
ACC_FORMAT = {1: ".1f", 4: "d"}


def load():
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == "2026-12-17-a" and summary["passed"]
    groups = summary["groups"]
    assert len(groups) == 16
    data = {}
    for g in groups:
        key = g["concurrency"], g["delta"], g["config"]
        assert key not in data
        assert g["n"] == (2 if g["delta"] == 0 else 4), key
        assert len(g["primary_values"]) == g["n"]
        data[key] = g
    for conc in (1, 4):
        for delta in DELTAS:
            for config in CONFIGS:
                assert (conc, delta, config) in data
    # Spot checks against table 13.
    assert round(data[1, 0, "F"]["primary_mean"], 2) == 59.80
    assert round(data[1, 5, "O"]["primary_mean"], 2) == 55.30
    assert round(data[4, 20, "O"]["primary_mean"], 2) == 131.86
    return data


def describe(data):
    parts = []
    for conc in (1, 4):
        cells = []
        for config in CONFIGS:
            values = ", ".join(
                f"{data[conc, d, config]['primary_mean']:.2f}/"
                f"{data[conc, d, config]['accepted_mean']:.3f}"
                for d in DELTAS
            )
            cells.append(f"{NAME[config]} rate/accepted at delta 0, 5, 10, 20 ms: {values}")
        parts.append(f"Concurrency {conc}: " + "; ".join(cells) + ".")
    return (
        "Rate and accepted draft tokens per round against the added delay delta on "
        "the RPC link between Target and Draft. Run validate/e2e/2026-12-17-a "
        "(table 13), RSTeller, Qwen3-VL-2B/32B. Fixed keeps (D0,K0) from the "
        "original link; w/o width is ClearTree with online stopping and K selection "
        "and frozen widths (W=8 at batch size 1, W=4 at 2 or more). The rate is the "
        "decoding rate at concurrency 1 and the end-to-end output throughput at "
        "concurrency 4. Accepted is the mean of d_round.accepted over formal rounds, "
        "summed over the batch and excluding the extra token. Points are means of 2 "
        "runs at delta=0 and 4 runs elsewhere; no error bars. " + " ".join(parts) + " "
        "Within noise: the two configurations differ by less than 0.2% in rate at "
        "concurrency 4 for delta=10 and 20 ms; one Fixed run at concurrency 1, "
        "delta=5 is low (53.17, the other three 54.74-54.99). Twelve voided cells "
        "were rerun at the end of their delay level, so the run order does not fully "
        "cancel drift. The rate and accepted axes do not start at zero and differ "
        "between panels; their relative placement has no meaning."
    )


def panel(conc, data):
    left, right = LEFT[conc], LEFT[conc] + PANEL_W

    def px(delta):
        return left + PAD + delta / DELTAS[-1] * (PANEL_W - 2 * PAD)

    def scale(value, lo, hi):
        assert lo <= value <= hi, (conc, value, lo, hi)
        return BOTTOM - (value - lo) / (hi - lo) * (BOTTOM - TOP)

    def ry(value):
        return scale(value, *RATE_RANGE[conc])

    def ay(value):
        return scale(value, *ACC_RANGE[conc])

    out = ['<g stroke="#D9D9D9" stroke-width="0.75">']
    for t in RATE_TICKS[conc]:
        out.append(f'<path d="M{left} {ry(t):.2f} H{right}"/>')
    out.append("</g>")
    out.append(
        f'<rect x="{left}" y="{TOP}" width="{PANEL_W}" height="{BOTTOM - TOP}" '
        'fill="none" stroke="#000000" stroke-width="0.75"/>'
    )
    out.append('<g stroke="#000000" stroke-width="0.75">')
    for t in RATE_TICKS[conc]:
        out.append(f'<path d="M{left} {ry(t):.2f} h2.5"/>')
    for t in ACC_TICKS[conc]:
        out.append(f'<path d="M{right} {ay(t):.2f} h-2.5"/>')
    for d in DELTAS:
        out.append(f'<path d="M{px(d):.2f} {BOTTOM} v-2.5"/>')
    out.append("</g>")
    for t in RATE_TICKS[conc]:
        out.append(f'<text x="{left - 3}" y="{ry(t) + 3:.2f}" text-anchor="end">{t}</text>')
    for t in ACC_TICKS[conc]:
        out.append(f'<text x="{right + 3}" y="{ay(t) + 3:.2f}">{t:{ACC_FORMAT[conc]}}</text>')
    for d in DELTAS:
        out.append(
            f'<text x="{px(d):.2f}" y="{BOTTOM + 10}" text-anchor="middle" '
            f'font-size="8">{d}</text>'
        )

    for config in CONFIGS:
        color = COLOR[config]
        for field, ys, dash in (
            ("accepted_mean", ay, ' stroke-dasharray="5 3"'),
            ("primary_mean", ry, ""),
        ):
            pts = [(px(d), ys(data[conc, d, config][field])) for d in DELTAS]
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            out.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                f'stroke-width="1.8"{dash}/>'
            )
            for x, y in pts:
                out.append(marker(config, x, y))

    mid = left + PANEL_W / 2
    out.append(f'<text x="{mid}" y="{TOP - 5}" text-anchor="middle">Concurrency {conc}</text>')
    letter = {1: "a", 4: "b"}[conc]
    out.append(f'<text x="{mid}" y="{HEIGHT - 4}" text-anchor="middle" font-size="10">({letter})</text>')
    return out


def marker(config, x, y):
    if config == "O":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.7" fill="{BLUE}"/>'
    return (
        f'<rect x="{x - 2.5:.2f}" y="{y - 2.5:.2f}" width="5" height="5" '
        f'fill="{ORANGE}"/>'
    )


def legend():
    # Sample 14, gap 3 to the text, then the text width plus 9 to the next item.
    out = []
    x = 14
    for config, text_w in (("F", 20), ("O", 37)):
        color = COLOR[config]
        out.append(f'<path d="M{x} 8 h14" stroke="{color}" stroke-width="1.8"/>')
        out.append(marker(config, x + 7, 8))
        out.append(f'<text x="{x + 17}" y="11">{NAME[config]}</text>')
        x += 17 + text_w + 9
    for label, dash, text_w in (("Rate", "", 17), ("Accepted", ' stroke-dasharray="5 3"', 35)):
        out.append(f'<path d="M{x} 8 h14" stroke="{INK}" stroke-width="1.8"{dash}/>')
        out.append(f'<text x="{x + 17}" y="11">{label}</text>')
        x += 17 + text_w + 9
    assert x - 9 < WIDTH - 4, x
    return out


def main():
    data = load()
    middle, centre = (TOP + BOTTOM) / 2, (LEFT[1] + LEFT[4] + PANEL_W) / 2
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="83mm" '
        f'height="{HEIGHT * 0.35278:.2f}mm" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Rate and accepted tokens against the added delay</title>',
        f'<desc id="desc">{describe(data)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        "<g font-family=\"'Times New Roman',Tinos,'TeX Gyre Termes',serif\" "
        f'font-size="9" fill="{INK}">',
    ]
    out += legend()
    for conc in (1, 4):
        out += panel(conc, data)
    out += [
        '<g text-anchor="middle" font-size="10">',
        f'<text x="{centre}" y="{BOTTOM + 23}">Added delay <tspan font-style="italic">δ</tspan> (ms)</text>',
        f'<text transform="translate(10 {middle}) rotate(-90)">Rate (tokens/s)</text>',
        f'<text transform="translate({WIDTH - 4} {middle}) rotate(-90)">Accepted (tokens/round)</text>',
        "</g>",
        "</g>",
        "</svg>",
    ]
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


main()
