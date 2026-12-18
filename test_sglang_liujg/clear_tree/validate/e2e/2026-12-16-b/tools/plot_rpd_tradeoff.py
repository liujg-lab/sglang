"""Table 12 as speed against accuracy: (a) GSM8K, (b) MATH-500.

ClearTree cells come from this run's summary.json (trials 01-06); the
autoregressive (AR) baseline comes from 2026-12-06-e trials 01 (GSM8K) and
02 (MATH-500), the same cells table 12 uses. Writes a one-column FCS figure:
    python3 -I -B tools/plot_rpd_tradeoff.py OUT.svg
"""

import html
import json
import re
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
AR_RUN = RUN.parent / "2026-12-06-e"
AR_TRIALS = {"gsm8k": "01", "math500": "02"}

WIDTH, HEIGHT = 235.3, 194
INK, GRAY = "#1A1A1A", "#444444"
FONT = "'Times New Roman',Tinos,'TeX Gyre Termes',serif"
# mode -> (color, marker, legend label); greedy is ClearTree's default color
STYLE = {
    "greedy": ("#004385", "circle", None),
    "rpd02": ("#C66219", "square", "0.2"),
    "rpd04": ("#FFC000", "triangle", "0.4"),
}
X_RANGE, X_TICKS = (3.04, 3.34), (3.1, 3.2, 3.3)  # shared by both panels; no 3.0 tick, it hits the y labels
Y_SPAN = 8  # percentage points; same span and scale in both panels, offsets differ
PANELS = {  # dataset -> left edge, title, letter, y range, y ticks
    "gsm8k": (29, "GSM8K", "a", (92, 100), (92, 94, 96, 98, 100)),
    "math500": (142, "MATH-500", "b", (76, 84), (76, 78, 80, 82, 84)),
}
PANEL_WIDTH, PLOT_TOP, PLOT_HEIGHT = 86, 46, 104


def load():
    cells = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))["cells"]
    ar = {}
    for dataset, trial in AR_TRIALS.items():
        raw = AR_RUN / "raw" / trial
        metrics = json.loads((raw / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["mode"] == "ar" and metrics["dataset"] == dataset and metrics["concurrency"] == 1
        found = re.search(r"accuracy=([0-9.]+)\s+correct=(\d+)/(\d+)", (raw / "rescore.txt").read_text())
        ar[dataset] = {"decode_tok_s": metrics["decode_tok_s"], "accuracy": float(found[1]),
                       "correct": int(found[2]), "scored": int(found[3])}
    rows = {}
    for cell in cells:
        base = ar[cell["dataset"]]
        assert abs(cell["relative_to_ar"] - cell["decode_tok_s"] / base["decode_tok_s"]) < 1e-9, cell["trial"]
        assert cell["scored"] == base["scored"] == 500 and cell["correct"] == round(500 * cell["accuracy"])
        rows[cell["dataset"], cell["mode"]] = cell
    assert len(rows) == 6 and {mode for _, mode in rows} == set(STYLE)
    # spot check against the three-decimal values printed in table 12
    assert f'{rows["gsm8k", "rpd04"]["relative_to_ar"]:.3f}' == "3.192"
    assert f'{rows["math500", "rpd02"]["relative_to_ar"]:.3f}' == "3.197"
    assert rows["math500", "greedy"]["accuracy"] == 0.816
    return rows, ar


def marker(kind, x, y, color):
    edge = f'fill="{color}" stroke="{GRAY}" stroke-width="0.75"'
    if kind == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.1" {edge}/>'
    if kind == "square":
        return f'<rect x="{x - 2.8:.2f}" y="{y - 2.8:.2f}" width="5.6" height="5.6" {edge}/>'
    return f'<path d="M{x:.2f} {y - 4.0:.2f} l3.7 6.4 h-7.4z" {edge}/>'  # centroid at y + 0.27


def tau(value):
    """tau_RPD = value, with an italic tau and an upright subscript."""
    return (f'<tspan font-style="italic">\u03c4</tspan><tspan dy="2" font-size="7">RPD</tspan>'
            f'<tspan dy="-2"> = {value}</tspan>')


def legend():
    out, y = [], 12
    x = 12
    for mode, (color, kind, value) in STYLE.items():
        out.append(marker(kind, x, y - 3, color))
        text = "Greedy" if value is None else "RPD, " + tau(value)
        out.append(f'<text xml:space="preserve" x="{x + 7}" y="{y}">{text}</text>')
        x += 46 if value is None else 82
    y = 25
    out.append(f'<path d="M{10} {y - 3} H{24}" stroke="#7F7F7F" stroke-width="1" stroke-dasharray="4 3"/>')
    out.append(f'<text x="28" y="{y}">Autoregressive (AR) accuracy</text>')
    return out


def panel(dataset, rows, ar):
    left, title, letter, y_range, y_ticks = PANELS[dataset]
    right, top, bottom = left + PANEL_WIDTH, PLOT_TOP, PLOT_TOP + PLOT_HEIGHT

    def px(value):
        return left + (value - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * PANEL_WIDTH

    def py(value):
        return bottom - (value - y_range[0]) / Y_SPAN * PLOT_HEIGHT

    middle = (left + right) / 2
    out = [f'<text x="{middle:.2f}" y="{top - 5}" text-anchor="middle">{title}</text>']
    out.append('<g stroke="#D9D9D9" stroke-width="0.75">')
    for tick in y_ticks[1:-1]:
        out.append(f'<path d="M{left} {py(tick):.2f} H{right}"/>')
    out.append("</g>")
    out.append('<g stroke="#000000" stroke-width="0.75">')
    for tick in y_ticks:
        out.append(f'<path d="M{left} {py(tick):.2f} h3"/>')
    for tick in X_TICKS:
        out.append(f'<path d="M{px(tick):.2f} {bottom} v-3"/>')
    out.append("</g>")
    base = 100 * ar[dataset]["accuracy"]
    out.append(f'<path d="M{left} {py(base):.2f} H{right}" stroke="#7F7F7F" stroke-width="1" '
               f'stroke-dasharray="4 3" fill="none"/>')
    points = [(px(rows[dataset, mode]["relative_to_ar"]), py(100 * rows[dataset, mode]["accuracy"]), mode)
              for mode in STYLE]
    path = " L".join(f"{x:.2f} {y:.2f}" for x, y, _ in points)
    out.append(f'<path d="M{path}" stroke="#9A9A9A" stroke-width="1" fill="none"/>')
    for x, y, mode in points:
        color, kind, _ = STYLE[mode]
        out.append(marker(kind, x, y, color))
    out.append(f'<rect x="{left}" y="{top}" width="{PANEL_WIDTH}" height="{PLOT_HEIGHT}" '
               f'fill="none" stroke="#000000" stroke-width="0.75"/>')
    out.append('<g text-anchor="end">')
    for tick in y_ticks:
        out.append(f'<text x="{left - 3}" y="{py(tick) + 3:.2f}">{tick}</text>')
    out.append("</g>")
    out.append('<g text-anchor="middle">')
    for tick in X_TICKS:
        out.append(f'<text x="{px(tick):.2f}" y="{bottom + 10}">{tick:.1f}</text>')
    out.append("</g>")
    out.append(f'<text x="{middle:.2f}" y="{bottom + 23}" text-anchor="middle" font-size="10">'
               f'Speedup over AR (\u00d7)</text>')
    out.append(f'<text x="{middle:.2f}" y="{bottom + 38}" text-anchor="middle" font-size="10">({letter})</text>')
    for x, y, _ in points:
        assert left < x < right and top < y < bottom, (dataset, x, y)
    return out


def describe(rows, ar):
    parts = [
        "Speed against accuracy for ClearTree with greedy verification and with RPD at tau_RPD = 0.2 and 0.4, "
        "Qwen3-VL-2B Draft and Qwen3-VL-32B Target, concurrency 1, temperature 0. "
        "GSM8K: first 500 test problems, 4-shot, generation limit 1024. MATH-500: all 500 problems, zero-shot, "
        "generation limit 2048. One run per cell; no error bars, because each cell is a single deterministic run "
        "on a fixed problem set. The gray line joins the three ClearTree cells in order of tau_RPD.",
        "x: decode tok/s divided by the AR decode tok/s on the same dataset. y: correct answers / 500. "
        f"Both panels share the x range {X_RANGE[0]:.2f}-{X_RANGE[1]:.2f}; each y axis spans {Y_SPAN} points "
        "at the same scale, but the offsets differ (GSM8K 92-100, MATH-500 76-84). Neither axis starts at zero.",
    ]
    values = []
    for dataset, name in (("gsm8k", "GSM8K"), ("math500", "MATH-500")):
        a = ar[dataset]
        cells = "; ".join(
            f'{mode} {rows[dataset, mode]["relative_to_ar"]:.3f}x, {rows[dataset, mode]["accuracy"]:.3f} '
            f'({rows[dataset, mode]["correct"]} correct)' for mode in STYLE)
        values.append(f"{name}: AR {a['decode_tok_s']:.2f} tok/s, accuracy {a['accuracy']:.3f} "
                      f"({a['correct']} correct); {cells}.")
    parts.append(" ".join(values))
    parts.append(
        "Accuracy differences are a few problems: on GSM8K every cell is within 2 problems of AR; on MATH-500 "
        "greedy is 4 above AR, tau_RPD 0.2 is 11 above, tau_RPD 0.4 equals AR. Paired counts and the exact "
        "McNemar tests are in table 12 and its continuation; MATH-500 accuracy also moves with 70-83 problems "
        "truncated at the generation limit per cell.")
    parts.append(
        "Sources: ClearTree cells from validate/e2e/2026-12-16-b/summary.json (trials 01-06); AR from "
        "validate/e2e/2026-12-06-e/raw/01 and raw/02 (metrics.json, rescore.txt), a different session. "
        "Script: 2026-12-16-b/tools/plot_rpd_tradeoff.py.")
    return " ".join(parts)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rows, ar = load()
    middle = PLOT_TOP + PLOT_HEIGHT / 2
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="83mm" height="{HEIGHT * 0.35278:.2f}mm" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc" xml:lang="en">',
        '<title id="title">Speed and accuracy of ClearTree with greedy and RPD verification</title>',
        f'<desc id="desc">{html.escape(describe(rows, ar), quote=False)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        f'<g font-family="{FONT}" font-size="9" fill="{INK}">',
        f'<text transform="translate(9 {middle:.2f}) rotate(-90)" text-anchor="middle" '
        f'font-size="10">Accuracy (%)</text>',
    ]
    out += legend()
    for dataset in PANELS:
        out += panel(dataset, rows, ar)
    out.append("</g></svg>")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
