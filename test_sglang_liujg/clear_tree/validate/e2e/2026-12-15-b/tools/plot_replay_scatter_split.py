"""Table 7 as two stacked scatters, (a) concurrency 1 and (b) concurrency 4.

Same data, checks and marker styles as plot_replay_scatter.py; both panels share
the axis ranges. Writes a one-column FCS figure:
    python3 -I -B tools/plot_replay_scatter_split.py OUT.svg
"""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_replay_scatter import GRAY, INK, STYLE, describe, label, load, marker

WIDTH = 235.3
LEFT, RIGHT = 34, 227
X_RANGE, Y_RANGE = (-9, 12), (-5, 11)  # -9 keeps the widest repeat-gap bar inside
X_TICKS, Y_TICKS = (-8, -4, 0, 4, 8, 12), (-4, 0, 4, 8)
PLOT_HEIGHT = 105
# concurrency: panel top, title, letter
PANELS = {1: (15, "Concurrency 1", "a"), 4: (165, "Concurrency 4", "b")}
HEIGHT = 313
NOTES = {  # (concurrency, kv bucket, pair): label, dx, dy, anchor
    (1, 256, "8->16"): ("KV \u2264 256", -4, 11.5, "middle"),
    (4, 512, "4->8"): ("KV \u2264 512", 6, 10, "start"),
}


class Axes:
    def __init__(self, top):
        self.top, self.bottom = top, top + PLOT_HEIGHT

    def x(self, value):
        return LEFT + (value - X_RANGE[0]) * (RIGHT - LEFT) / (X_RANGE[1] - X_RANGE[0])

    def y(self, value):
        return self.bottom - (value - Y_RANGE[0]) * PLOT_HEIGHT / (Y_RANGE[1] - Y_RANGE[0])


def panel(axes, rows, concurrency, title, letter, notes):
    out = [f'<text x="{(LEFT + RIGHT) / 2:.2f}" y="{axes.top - 5:.2f}" text-anchor="middle">{title}</text>']
    out.append(f'<rect x="{LEFT}" y="{axes.y(1):.2f}" width="{RIGHT - LEFT}" '
               f'height="{axes.y(-1) - axes.y(1):.2f}" fill="#EBEBEB"/>')
    out.append('<g stroke="#000000" stroke-width="0.75">')
    for tick in Y_TICKS:
        out.append(f'<path d="M{LEFT} {axes.y(tick):.2f} h3"/>')
    for tick in X_TICKS:
        out.append(f'<path d="M{axes.x(tick):.2f} {axes.bottom:.2f} v-3"/>')
    out.append("</g>")
    out.append(f'<g stroke="{GRAY}" stroke-width="0.75"><path d="M{LEFT} {axes.y(0):.2f} H{RIGHT}"/>'
               f'<path d="M{axes.x(0):.2f} {axes.top} V{axes.bottom:.2f}"/></g>')
    low, high = max(X_RANGE[0], Y_RANGE[0]), min(X_RANGE[1], Y_RANGE[1])
    out.append(f'<path d="M{axes.x(low):.2f} {axes.y(low):.2f} L{axes.x(high):.2f} {axes.y(high):.2f}" '
               f'stroke="#7F7F7F" stroke-width="1" stroke-dasharray="4 3" fill="none"/>')
    out.append(f'<rect x="{LEFT}" y="{axes.top}" width="{RIGHT - LEFT}" height="{PLOT_HEIGHT}" '
               f'fill="none" stroke="#000000" stroke-width="0.75"/>')
    out.append(f'<text x="{RIGHT - 3}" y="{axes.y(1) - 2:.2f}" font-size="8" fill="{GRAY}" '
               f'text-anchor="end">\u00b11%</text>')
    out.append('<g text-anchor="end">')
    for tick in Y_TICKS:
        out.append(f'<text x="{LEFT - 3}" y="{axes.y(tick) + 3:.2f}">{label(tick)}</text>')
    out.append('</g><g text-anchor="middle">')
    for tick in X_TICKS:
        out.append(f'<text x="{axes.x(tick):.2f}" y="{axes.bottom + 10:.2f}">{label(tick)}</text>')
    out.append("</g>")
    middle = (axes.top + axes.bottom) / 2
    out.append(f'<text transform="translate(11 {middle:.2f}) rotate(-90)" text-anchor="middle" '
               f'font-size="10">Replay estimate (%)</text>')
    below = axes.bottom + 24
    if concurrency == 4:
        out.append(f'<text x="{(LEFT + RIGHT) / 2:.2f}" y="{below:.2f}" text-anchor="middle" '
                   f'font-size="10">Measured change (%)</text>')
        below += 14
    out.append(f'<text x="{(LEFT + RIGHT) / 2:.2f}" y="{below:.2f}" text-anchor="middle" '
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
        out.append(marker(kind, axes.x(100 * row["actual_relative"]), axes.y(100 * row["replay_relative"]),
                          color, row["direction"] == "一致"))
        key = (concurrency, row["kv_bucket"], row["pair"])
        if key in notes:
            text, ox, oy, anchor = notes.pop(key)
            x = axes.x(100 * row["actual_relative"]) + ox
            y = axes.y(100 * row["replay_relative"]) + oy
            out.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="7" fill="{GRAY}" '
                       f'text-anchor="{anchor}">{text}</text>')
    return out


def legend(axes):
    lx, ly = axes.x(-8.3), axes.y(11) + 11
    out = []
    for index, (pair, (color, kind)) in enumerate(STYLE.items()):
        x = lx + 4 + index * 40
        out.append(marker(kind, x, ly - 3, color, True))
        out.append(f'<text x="{x + 6:.2f}" y="{ly:.2f}">{pair.replace("->", " \u2192 ")}</text>')
    out.append(marker("circle", lx + 4, ly + 8, "#7F7F7F", False))
    out.append(f'<text x="{lx + 10:.2f}" y="{ly + 11:.2f}">Open: not separable</text>')
    out.append(f'<path d="M{lx - 2:.2f} {ly + 19:.2f} H{lx + 10:.2f}" stroke="#9A9A9A" stroke-width="1"/>')
    out.append(f'<text x="{lx + 13:.2f}" y="{ly + 22:.2f}">Repeat gap (\u00b1)</text>')
    out.append(f'<path d="M{lx - 2:.2f} {ly + 30:.2f} H{lx + 10:.2f}" stroke="#7F7F7F" stroke-width="1" '
               f'stroke-dasharray="4 3"/>')
    out.append(f'<text x="{lx + 13:.2f}" y="{ly + 33:.2f}">Estimate = measured</text>')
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
        f"Both panels share the axis ranges, x {X_RANGE} and y {Y_RANGE}; the y scale is smaller than "
        "the x scale, so the dashed diagonal is not at 45 degrees.")
    assert "Panel (a)" in text
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="83mm" height="{HEIGHT * 0.35278:.2f}mm" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">Replay estimate against measured change, by concurrency</title>',
        f'<desc id="desc">{html.escape(text, quote=False)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        f'<g font-family="\'Times New Roman\',Tinos,\'TeX Gyre Termes\',serif" font-size="9" fill="{INK}">',
    ]
    notes = dict(NOTES)
    for concurrency, (top, title, letter) in PANELS.items():
        out += panel(Axes(top), rows, concurrency, title, letter, notes)
    assert not notes, notes
    out += legend(Axes(PANELS[1][0]))
    out.append("</g></svg>")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
