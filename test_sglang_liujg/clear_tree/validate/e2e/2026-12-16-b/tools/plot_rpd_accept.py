"""Table 12 as a 2x2 grid: top, change from greedy in acceptance and decode rate;
bottom, accuracy. Columns GSM8K and MATH-500.

Same data and checks as plot_rpd_tradeoff.py; acceptance is summary.json
continuation.accept (accepted tokens per formal round, bonus token excluded),
the column printed in table 12. Writes a one-column FCS figure:
    python3 -I -B tools/plot_rpd_accept.py OUT.svg
"""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rpd_tradeoff import FONT, GRAY, INK, describe, load

WIDTH, HEIGHT = 235.3, 202
PANEL_WIDTH, PANEL_HEIGHT = 90, 58
COLUMNS = {"gsm8k": (31, "GSM8K", "a"), "math500": (140, "MATH-500", "b")}
MODES = ("greedy", "rpd02", "rpd04")
BLUE, ORANGE = "#004385", "#C66219"
TOP = {"top": 33, "range": (-1, 9), "ticks": (0, 4, 8)}
BOTTOM = {"top": 104, "ranges": {"gsm8k": ((92, 100), (92, 96, 100)), "math500": ((76, 84), (76, 80, 84))}}
SERIES = {  # key -> color, marker, legend label
    "rate": (BLUE, "circle", "Decode rate"),
    "accept": (ORANGE, "square", "Accepted tokens per round"),
}
AR_LABEL_DY = {"gsm8k": -3, "math500": 8}  # the side the Greedy-0.2 connector leaves free


def marker(kind, x, y, color):
    edge = f'fill="{color}" stroke="{GRAY}" stroke-width="0.75"'
    if kind == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.8" {edge}/>'
    return f'<rect x="{x - 2.5:.2f}" y="{y - 2.5:.2f}" width="5" height="5" {edge}/>'


def changes(rows, dataset):
    """Percent change from greedy on the same dataset, per series and mode."""
    base = rows[dataset, "greedy"]
    out = {}
    for mode in MODES:
        cell = rows[dataset, mode]
        out["rate", mode] = 100 * (cell["decode_tok_s"] / base["decode_tok_s"] - 1)
        out["accept", mode] = 100 * (cell["continuation"]["accept"] / base["continuation"]["accept"] - 1)
    return out


def frame(left, top, low, high, ticks, label):
    right, bottom = left + PANEL_WIDTH, top + PANEL_HEIGHT

    def py(v):
        return bottom - (v - low) / (high - low) * PANEL_HEIGHT

    out = ['<g stroke="#D9D9D9" stroke-width="0.75">']
    out += [f'<path d="M{left} {py(t):.2f} H{right}"/>' for t in ticks if low < t < high]
    out.append("</g>")
    out.append('<g stroke="#000000" stroke-width="0.75">')
    out += [f'<path d="M{left} {py(t):.2f} h3"/>' for t in ticks]
    out += [f'<path d="M{px(left, i):.2f} {bottom} v-3"/>' for i in range(3)]
    out.append("</g>")
    out.append('<g text-anchor="end">')
    out += [f'<text x="{left - 3}" y="{py(t) + 3:.2f}">{label(t)}</text>' for t in ticks]
    out.append("</g>")
    return out, py


def px(left, index):
    return left + (2 * index + 1) / 6 * PANEL_WIDTH


def border(left, top):
    return (f'<rect x="{left}" y="{top}" width="{PANEL_WIDTH}" height="{PANEL_HEIGHT}" '
            f'fill="none" stroke="#000000" stroke-width="0.75"/>')


def top_panel(dataset, rows):
    left = COLUMNS[dataset][0]
    out, py = frame(left, TOP["top"], *TOP["range"], TOP["ticks"], lambda t: f"{t}")
    values = changes(rows, dataset)
    for key, (color, kind, _) in SERIES.items():
        points = [(px(left, i), py(values[key, mode])) for i, mode in enumerate(MODES)]
        path = " L".join(f"{x:.2f} {y:.2f}" for x, y in points)
        out.append(f'<path d="M{path}" stroke="{color}" stroke-width="1.8" fill="none"/>')
        out += [marker(kind, x, y, color) for x, y in points]
        for x, y in points:
            assert TOP["top"] + 3 < y < TOP["top"] + PANEL_HEIGHT - 3, (dataset, key, y)
    out.append(border(left, TOP["top"]))
    return out


def bottom_panel(dataset, rows, ar):
    left = COLUMNS[dataset][0]
    (low, high), ticks = BOTTOM["ranges"][dataset]
    out, py = frame(left, BOTTOM["top"], low, high, ticks, lambda t: f"{t}")
    base = py(100 * ar[dataset]["accuracy"])
    out.append(f'<path d="M{left} {base:.2f} H{left + PANEL_WIDTH}" stroke="#7F7F7F" stroke-width="1" '
               f'stroke-dasharray="4 3" fill="none"/>')
    out.append(f'<text x="{left + PANEL_WIDTH / 3:.2f}" y="{base + AR_LABEL_DY[dataset]:.2f}" '
               f'text-anchor="middle" font-size="8" fill="#444444" stroke="#FFFFFF" stroke-width="2" '
               f'paint-order="stroke">AR</text>')
    points = [(px(left, i), py(100 * rows[dataset, mode]["accuracy"])) for i, mode in enumerate(MODES)]
    path = " L".join(f"{x:.2f} {y:.2f}" for x, y in points)
    # neutral ink, open circles: not one of the two legend series above
    out.append(f'<path d="M{path}" stroke="{INK}" stroke-width="1.8" fill="none"/>')
    out += [f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.8" fill="#FFFFFF" stroke="{INK}" stroke-width="1.2"/>'
            for x, y in points]
    out.append(border(left, BOTTOM["top"]))
    return out


def footer(dataset):
    left, _, letter = COLUMNS[dataset]
    bottom = BOTTOM["top"] + PANEL_HEIGHT
    x = [px(left, i) for i in range(3)]
    return ['<g text-anchor="middle" font-size="8">',
            f'<text x="{x[0]:.2f}" y="{bottom + 10}">Greedy</text>',
            f'<text x="{x[1]:.2f}" y="{bottom + 10}">0.2</text>',
            f'<text x="{x[2]:.2f}" y="{bottom + 10}">0.4</text>',
            f'<text x="{(x[1] + x[2]) / 2:.2f}" y="{bottom + 21}">RPD, '
            f'<tspan font-style="italic">\u03c4</tspan><tspan dy="1.8" font-size="7">RPD</tspan></text>',
            "</g>",
            f'<path d="M{x[1] - 6:.2f} {bottom + 13.5} H{x[2] + 6:.2f}" stroke="#7F7F7F" stroke-width="0.75"/>',
            f'<text x="{left + PANEL_WIDTH / 2:.2f}" y="{bottom + 37}" text-anchor="middle" '
            f'font-size="10">({letter})</text>']


def legend():
    out, x, y = [], 40, 10
    for color, kind, label in SERIES.values():
        out.append(f'<path d="M{x} {y - 3} H{x + 14}" stroke="{color}" stroke-width="1.8"/>')
        out.append(marker(kind, x + 7, y - 3, color))
        out.append(f'<text x="{x + 18}" y="{y}">{label}</text>')
        x += 70
    return out


def summary_text(rows, ar):
    text = describe(rows, ar)
    old = text[text.index("x: decode tok/s"):text.index("Neither axis starts at zero.")]
    numbers = []
    for dataset, name in (("gsm8k", "GSM8K"), ("math500", "MATH-500")):
        values = changes(rows, dataset)
        accept = ", ".join(f'{rows[dataset, m]["continuation"]["accept"]:.3f}' for m in MODES)
        numbers.append(f"{name}: accepted tokens per round {accept}; change from greedy, "
                       f"decode rate {values['rate', 'rpd02']:+.2f}% / {values['rate', 'rpd04']:+.2f}%, "
                       f"acceptance {values['accept', 'rpd02']:+.2f}% / {values['accept', 'rpd04']:+.2f}% "
                       "(tau_RPD 0.2 / 0.4).")
    text = text.replace(old, (
        "Top row: percent change from greedy ClearTree on the same dataset in decode tok/s and in accepted "
        "tokens per formal round (mean of d_round.accepted, bonus token excluded); greedy is 0 by definition; "
        "both columns share the range -1 to 9. " + " ".join(numbers) + " Bottom row: correct answers / 500; "
        "each column spans 8 points at the same scale, but the offsets differ (GSM8K 92-100, MATH-500 76-84). "
        "Accuracy is drawn in black with open circles. The dashed line labelled AR is the autoregressive accuracy. The accuracy axes do not start at zero."))
    text = text.replace("Neither axis starts at zero.", "")
    text = text.replace("The gray line joins the three ClearTree cells in order of tau_RPD.", "")
    text = text.replace("Speed against accuracy for", "Acceptance, decode rate and accuracy of")
    text = text.replace("tools/plot_rpd_tradeoff.py.", "tools/plot_rpd_accept.py (data loading in plot_rpd_tradeoff.py).")
    text = text.replace("; greedy 3.", "; speedup over AR: greedy 3.")
    return " ".join(text.split())


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rows, ar = load()
    printed = {("gsm8k", "greedy"): "6.934", ("gsm8k", "rpd04"): "7.140", ("math500", "rpd04"): "7.208"}
    for key, value in printed.items():  # spot check against table 12
        assert f'{rows[key]["continuation"]["accept"]:.3f}' == value, key
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="83mm" height="{HEIGHT * 0.35278:.2f}mm" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc" xml:lang="en">',
        '<title id="title">Acceptance, decode rate and accuracy of ClearTree with greedy and RPD verification'
        '</title>',
        f'<desc id="desc">{html.escape(summary_text(rows, ar), quote=False)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        f'<g font-family="{FONT}" font-size="9" fill="{INK}">',
    ]
    out += legend()
    for dataset, (left, title, _) in COLUMNS.items():
        out.append(f'<text x="{left + PANEL_WIDTH / 2:.2f}" y="{TOP["top"] - 5}" text-anchor="middle">{title}</text>')
    middle = TOP["top"] + PANEL_HEIGHT / 2
    out.append(f'<text transform="translate(0 {middle:.2f}) rotate(-90)" text-anchor="middle" font-size="10">'
               f'<tspan x="0" y="8">Change from</tspan><tspan x="0" y="18">greedy (%)</tspan></text>')
    middle = BOTTOM["top"] + PANEL_HEIGHT / 2
    out.append(f'<text transform="translate(9 {middle:.2f}) rotate(-90)" text-anchor="middle" '
               f'font-size="10">Accuracy (%)</text>')
    for dataset in COLUMNS:
        out += top_panel(dataset, rows) + bottom_panel(dataset, rows, ar) + footer(dataset)
    out.append("</g></svg>")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
