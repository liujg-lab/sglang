"""Table 7 as two side-by-side scatters, (a) concurrency 1 and (b) concurrency 4.

Same data, checks and marker styles as plot_replay_scatter.py. The panels share
the axis ranges and one y-axis title; the legend sits above both. Writes a
one-column FCS figure:
    python3 -I -B tools/plot_replay_scatter_row.py OUT.svg
"""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_replay_scatter import GRAY, INK, STYLE, describe, label, load

WIDTH = 235.3
X_RANGE, Y_RANGE = (-9, 12), (-5, 11)  # -9 keeps the widest repeat-gap bar inside
X_TICKS, Y_TICKS = (-8, -4, 0, 4, 8), (-4, 0, 4, 8)  # no 12: it would clip at the right edge
PANEL_WIDTH = 96
SCALE = PANEL_WIDTH / (X_RANGE[1] - X_RANGE[0])  # same scale on both axes: diagonal at 45 degrees
PLOT_TOP = 44
PLOT_HEIGHT = SCALE * (Y_RANGE[1] - Y_RANGE[0])
PANELS = {1: (31, "Concurrency 1", "a"), 4: (136, "Concurrency 4", "b")}  # left edge, title, letter
HEIGHT = 162
# No point labels: the two filled points inside the +/-1% band are the ones the caption names.


def marker(kind, x, y, color, filled):
    """Every marker: color fill with the same thin dark-gray edge. Not separable: white center."""
    edge = f'fill="{color}" stroke="{GRAY}" stroke-width="0.75"'
    hole = 'fill="#FFFFFF" stroke="none"'
    if kind == "circle":
        shape = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" {edge}/>'
        inner = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.9" {hole}/>'
    elif kind == "square":
        shape = f'<rect x="{x - 2.7:.2f}" y="{y - 2.7:.2f}" width="5.4" height="5.4" {edge}/>'
        inner = f'<rect x="{x - 1.7:.2f}" y="{y - 1.7:.2f}" width="3.4" height="3.4" {hole}/>'
    else:  # centroid of the triangle is at y + 0.3
        shape = f'<path d="M{x:.2f} {y - 3.9:.2f} l3.6 6.3 h-7.2z" {edge}/>'
        inner = f'<path d="M{x:.2f} {y - 2.22:.2f} l2.16 3.78 h-4.32z" {hole}/>'
    return shape if filled else shape + inner


class Axes:
    def __init__(self, left):
        self.left, self.right = left, left + PANEL_WIDTH
        self.top, self.bottom = PLOT_TOP, PLOT_TOP + PLOT_HEIGHT

    def x(self, value):
        return self.left + (value - X_RANGE[0]) * SCALE

    def y(self, value):
        return self.bottom - (value - Y_RANGE[0]) * SCALE


def panel(axes, rows, concurrency, title, letter):
    middle = (axes.left + axes.right) / 2
    out = [f'<text x="{middle:.2f}" y="{axes.top - 5:.2f}" text-anchor="middle">{title}</text>']
    out.append(f'<rect x="{axes.left}" y="{axes.y(1):.2f}" width="{PANEL_WIDTH}" '
               f'height="{axes.y(-1) - axes.y(1):.2f}" fill="#EBEBEB"/>')
    out.append('<g stroke="#000000" stroke-width="0.75">')
    for tick in Y_TICKS:
        out.append(f'<path d="M{axes.left} {axes.y(tick):.2f} h3"/>')
    for tick in X_TICKS:
        out.append(f'<path d="M{axes.x(tick):.2f} {axes.bottom:.2f} v-3"/>')
    out.append("</g>")
    out.append(f'<g stroke="{GRAY}" stroke-width="0.75"><path d="M{axes.left} {axes.y(0):.2f} H{axes.right}"/>'
               f'<path d="M{axes.x(0):.2f} {axes.top} V{axes.bottom:.2f}"/></g>')
    low, high = max(X_RANGE[0], Y_RANGE[0]), min(X_RANGE[1], Y_RANGE[1])
    out.append(f'<path d="M{axes.x(low):.2f} {axes.y(low):.2f} L{axes.x(high):.2f} {axes.y(high):.2f}" '
               f'stroke="#7F7F7F" stroke-width="1" stroke-dasharray="4 3" fill="none"/>')
    out.append(f'<rect x="{axes.left}" y="{axes.top}" width="{PANEL_WIDTH}" height="{PLOT_HEIGHT:.2f}" '
               f'fill="none" stroke="#000000" stroke-width="0.75"/>')
    if concurrency == 1:  # shared y range: tick labels only on the left panel
        out.append('<g text-anchor="end">')
        for tick in Y_TICKS:
            out.append(f'<text x="{axes.left - 3}" y="{axes.y(tick) + 3:.2f}">{label(tick)}</text>')
        out.append("</g>")
    out.append('<g text-anchor="middle">')
    for tick in X_TICKS:
        out.append(f'<text x="{axes.x(tick):.2f}" y="{axes.bottom + 10:.2f}">{label(tick)}</text>')
    out.append("</g>")
    out.append(f'<text x="{middle:.2f}" y="{axes.bottom + 23:.2f}" text-anchor="middle" '
               f'font-size="10">Measured change (%)</text>')
    out.append(f'<text x="{middle:.2f}" y="{axes.bottom + 37:.2f}" text-anchor="middle" '
               f'font-size="10">({letter})</text>')
    mine = [row for row in rows if row["concurrency"] == concurrency]
    out.append('<g stroke="#9A9A9A" stroke-width="1">')
    for row in mine:
        x, gap = 100 * row["actual_relative"], 100 * row["replicate_gap"]
        y = axes.y(100 * row["replay_relative"])
        out.append(f'<path d="M{axes.x(x - gap):.2f} {y:.2f} H{axes.x(x + gap):.2f}"/>')
    out.append("</g>")
    for row in mine:
        color, kind = STYLE[row["pair"]]
        x, y = axes.x(100 * row["actual_relative"]), axes.y(100 * row["replay_relative"])
        out.append(marker(kind, x, y, color, row["direction"] == "一致"))
    return out


def legend():
    """Two rows above the panels."""
    out = []
    x, y = 18, 11
    for pair, (color, kind) in STYLE.items():
        out.append(marker(kind, x + 3, y - 3, color, True))
        out.append(f'<text x="{x + 9:.2f}" y="{y}">{pair.replace("->", " \u2192 ")}</text>')
        x += 44
    out.append(marker("circle", x + 3, y - 3, "#7F7F7F", False))
    out.append(f'<text x="{x + 9:.2f}" y="{y}">Not separable</text>')
    x, y = 18, 24
    out.append(f'<path d="M{x - 2} {y - 3} H{x + 10}" stroke="#9A9A9A" stroke-width="1"/>')
    out.append(f'<text x="{x + 13}" y="{y}">Repeat gap (\u00b1)</text>')
    x += 85
    out.append(f'<path d="M{x - 2} {y - 3} H{x + 10}" stroke="#7F7F7F" stroke-width="1" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{x + 13}" y="{y}">Estimate = measured</text>')
    x += 98
    out.append(f'<rect x="{x - 2}" y="{y - 7}" width="9" height="8" fill="#EBEBEB"/>')
    out.append(f'<text x="{x + 10}" y="{y}">\u00b11%</text>')
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rows, dropped = load()
    for row in rows:  # every point and bar must fit the shared ranges
        x, gap, y = (100 * row[name] for name in ("actual_relative", "replicate_gap", "replay_relative"))
        assert X_RANGE[0] < x - gap and x + gap < X_RANGE[1] and Y_RANGE[0] < y < Y_RANGE[1], row
    text = describe(rows, dropped).replace(
        "Black outline: concurrency 4 (batch sizes 2-4); no outline: concurrency 1 (batch size 1).",
        "Panel (a): concurrency 1 (batch size 1); panel (b): concurrency 4 (batch sizes 2-4). "
        "All markers have the same thin dark-gray edge; a white center marks a pair that is not separable. "
        f"Both panels share the axis ranges, x {X_RANGE} and y {Y_RANGE}, at the same scale on both axes.")
    text = text.replace("Open marker:", "White-center marker:")
    assert "Panel (a)" in text and "White-center marker:" in text
    middle = PLOT_TOP + PLOT_HEIGHT / 2
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="83mm" height="{HEIGHT * 0.35278:.2f}mm" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">Replay estimate against measured change, by concurrency</title>',
        f'<desc id="desc">{html.escape(text, quote=False)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        f'<g font-family="\'Times New Roman\',Tinos,\'TeX Gyre Termes\',serif" font-size="9" fill="{INK}">',
        f'<text transform="translate(8 {middle:.2f}) rotate(-90)" text-anchor="middle" '
        f'font-size="10">Replay estimate (%)</text>',
    ]
    out += legend()
    for concurrency, (left, title, letter) in PANELS.items():
        out += panel(Axes(left), rows, concurrency, title, letter)
    out.append("</g></svg>")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
