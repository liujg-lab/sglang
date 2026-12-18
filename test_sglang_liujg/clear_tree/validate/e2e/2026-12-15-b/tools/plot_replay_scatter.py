"""Draw table 7 as a scatter: replay estimate against measured change.

Reads raw/tables.json of this session (table 7, 18 rows; 15 drawn) and writes a
one-column FCS figure:
    python3 -I -B tools/plot_replay_scatter.py OUT.svg
"""

import html
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 235.3, 232
LEFT, RIGHT, TOP = 34, 227, 8
LOW, HIGH = -9, 12  # -9 keeps the widest repeat-gap bar (to -8.5) inside
SCALE = (RIGHT - LEFT) / (HIGH - LOW)
BOTTOM = TOP + SCALE * (HIGH - LOW)
TICKS = (-8, -4, 0, 4, 8, 12)
INK, GRAY = "#1A1A1A", "#444444"
STYLE = {  # width pair: color, marker
    "2->4": ("#004385", "circle"),
    "4->8": ("#C66219", "square"),
    "8->16": ("#FFC000", "triangle"),
}
NOTES = {  # (concurrency, kv bucket, pair): label, dx, dy, anchor
    (1, 256, "8->16"): ("Conc. 1, KV \u2264 256", -8, 11.5, "middle"),
    (4, 512, "4->8"): ("Conc. 4, KV \u2264 512", 6, 10, "start"),
}


def DUPLICATE(row):
    return row["concurrency"] == 1 and row["pair"] == "8->16" and row["source"] == "flat"


def load():
    rows = json.loads((RUN / "raw" / "tables.json").read_text(encoding="utf-8"))["table7"]
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    counts = {}
    for row in rows:
        counts[row["direction"]] = counts.get(row["direction"], 0) + 1
    assert len(rows) == summary["table7_rows"] == 18, len(rows)
    assert counts == summary["table7_direction"] == {"一致": 13, "分不开": 5}, counts
    for row in rows:  # the rule behind the direction column
        separable = abs(row["actual_relative"]) >= row["replicate_gap"]
        assert separable == (row["direction"] == "一致"), row
        assert (row["actual_relative"] > 0) == (row["replay_relative"] > 0) or not separable, row
    # Concurrency 1, 8->16 appears twice in table 7 (from the default widths and from
    # W=16) over the same fixed runs; plot only the W=16 start.
    dropped = [row for row in rows if DUPLICATE(row)]
    kept = [row for row in rows if not DUPLICATE(row)]
    assert len(dropped) == 3 and len(kept) == 15, (len(dropped), len(kept))
    assert sum(row["direction"] == "分不开" for row in kept) == 3
    return kept, dropped


def x_of(value):
    return LEFT + (value - LOW) * SCALE


def y_of(value):
    return BOTTOM - (value - LOW) * SCALE


def marker(kind, x, y, color, filled):
    stroke = GRAY if kind == "triangle" else color
    fill = color if filled else "#FFFFFF"
    width = 0.75 if (kind == "triangle" and filled) else 1.2
    style = f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"'
    if kind == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" {style}/>'
    if kind == "square":
        return f'<rect x="{x - 2.7:.2f}" y="{y - 2.7:.2f}" width="5.4" height="5.4" {style}/>'
    return f'<path d="M{x:.2f} {y - 3.9:.2f} l3.6 6.3 h-7.2z" {style}/>'


def ring(kind, x, y):
    """Black outline around a concurrency-4 marker, clear of the marker itself."""
    style = 'fill="none" stroke="#000000" stroke-width="0.9"'
    if kind == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.2" {style}/>'
    if kind == "square":
        return f'<rect x="{x - 4.9:.2f}" y="{y - 4.9:.2f}" width="9.8" height="9.8" {style}/>'
    return f'<path d="M{x:.2f} {y - 7:.2f} l6.4 11.1 h-12.8z" {style}/>'


def describe(rows, dropped):
    lines = [
        "Table 7 of the ClearTree paper as a scatter. Source: "
        "test_sglang_liujg/clear_tree/validate/e2e/2026-12-15-b/raw/tables.json (table7), "
        "drawn by tools/plot_replay_scatter.py.",
        "RSTeller, Qwen3-VL-2B/32B, whole-batch stopping. Each width was run fixed twice; "
        "each online run (from W=2, from the default widths, from W=16) once.",
        "x: measured relative change of the decoding-round rate, wider width over narrower, "
        "in the same batch-size and KV cell, from the two fixed runs pooled. "
        "y: replay estimate of the same change from paired samples of one online run.",
        "Horizontal gray bar: +/- the replicate gap (relative difference between the two fixed runs, "
        "larger of the two widths). Open marker: |measured| < gap, direction not separable (3 of 15).",
        "Gray band: +/-1%, the switching margin; the controller actually requires the estimate "
        "minus two standard errors to exceed 1%, so the band is a lower bound.",
        "Black outline: concurrency 4 (batch sizes 2-4); no outline: concurrency 1 (batch size 1).",
        "Each point is one adjacent width pair in one KV bucket: concurrency 1 has three KV buckets "
        "(<=256, <=512, <=1024), concurrency 4 two (<=512, <=1024, batch sizes 2-4).",
        "Table 7 lists concurrency 1, 8->16 twice, from the default-width start and from W=16, over the same "
        "fixed runs; only the W=16 start is drawn. Omitted rows (KV, replay %, measured %): "
        + "; ".join(f'{row["kv_bucket"]}, {100 * row["replay_relative"]:+.2f}, '
                    f'{100 * row["actual_relative"]:+.2f}' for row in dropped) + ".",
        "Rows (conc, batch bucket, KV, pair, start, samples, replay %, measured %, gap %):",
    ]
    for row in rows:
        lines.append(
            f'{row["concurrency"]}, {row["bucket"]}, {row["kv_bucket"]}, {row["pair"]}, {row["source"]}, '
            f'{row["pair_samples"]}, {100 * row["replay_relative"]:+.2f}, '
            f'{100 * row["actual_relative"]:+.2f}, {100 * row["replicate_gap"]:.2f}')
    return "\n".join(lines)


def label(value):
    return f"{value}".replace("-", "\u2212")


def draw(rows, dropped):
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="83mm" height="{HEIGHT * 0.35278:.2f}mm" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">Replay estimate against measured change for adjacent widths</title>',
        f'<desc id="desc">{html.escape(describe(rows, dropped), quote=False)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
        f'<g font-family="\'Times New Roman\',Tinos,\'TeX Gyre Termes\',serif" font-size="9" fill="{INK}">',
    ]
    # +/-1% band
    out.append(f'<rect x="{LEFT}" y="{y_of(1):.2f}" width="{RIGHT - LEFT}" '
               f'height="{y_of(-1) - y_of(1):.2f}" fill="#EBEBEB"/>')
    # no grid; short inward ticks on the frame instead
    out.append('<g stroke="#000000" stroke-width="0.75">')
    for tick in TICKS:
        out.append(f'<path d="M{LEFT} {y_of(tick):.2f} h3"/><path d="M{x_of(tick):.2f} {BOTTOM:.2f} v-3"/>')
    out.append("</g>")
    out.append(f'<g stroke="{GRAY}" stroke-width="0.75"><path d="M{LEFT} {y_of(0):.2f} H{RIGHT}"/>'
               f'<path d="M{x_of(0):.2f} {TOP} V{BOTTOM:.2f}"/></g>')
    out.append(f'<path d="M{x_of(LOW):.2f} {y_of(LOW):.2f} L{x_of(HIGH):.2f} {y_of(HIGH):.2f}" '
               f'stroke="#7F7F7F" stroke-width="1" stroke-dasharray="4 3" fill="none"/>')
    out.append(f'<rect x="{LEFT}" y="{TOP}" width="{RIGHT - LEFT}" height="{BOTTOM - TOP:.2f}" '
               f'fill="none" stroke="#000000" stroke-width="0.75"/>')
    # labels on the reference lines
    out.append(f'<text x="{RIGHT - 3}" y="{y_of(-1) - 2.2:.2f}" font-size="8" fill="{GRAY}" '
               f'text-anchor="end">\u00b11%</text>')
    # ticks and axis titles
    out.append('<g text-anchor="end">')
    for tick in TICKS:
        out.append(f'<text x="{LEFT - 3}" y="{y_of(tick) + 3:.2f}">{label(tick)}</text>')
    out.append('</g><g text-anchor="middle">')
    for tick in TICKS:
        out.append(f'<text x="{x_of(tick):.2f}" y="{BOTTOM + 10:.2f}">{label(tick)}</text>')
    out.append("</g>")
    out.append(f'<text x="{(LEFT + RIGHT) / 2:.2f}" y="{BOTTOM + 23:.2f}" text-anchor="middle" '
               f'font-size="10">Measured change (%)</text>')
    middle = (TOP + BOTTOM) / 2
    out.append(f'<text transform="translate(11 {middle:.2f}) rotate(-90)" text-anchor="middle" '
               f'font-size="10">Replay estimate (%)</text>')
    # gap bars, then markers
    out.append('<g stroke="#9A9A9A" stroke-width="1">')
    for row in rows:
        x, gap, y = 100 * row["actual_relative"], 100 * row["replicate_gap"], y_of(100 * row["replay_relative"])
        out.append(f'<path d="M{x_of(x - gap):.2f} {y:.2f} H{x_of(x + gap):.2f}"/>')
    out.append("</g>")
    for row in rows:
        color, kind = STYLE[row["pair"]]
        x, y = x_of(100 * row["actual_relative"]), y_of(100 * row["replay_relative"])
        out.append(marker(kind, x, y, color, row["direction"] == "一致"))
        if row["concurrency"] == 4:
            out.append(ring(kind, x, y))
    for row in rows:
        key = (row["concurrency"], row["kv_bucket"], row["pair"])
        if key in NOTES:  # label each cell once; the two 8->16 starts coincide
            text, ox, oy, anchor = NOTES.pop(key)
            x, y = x_of(100 * row["actual_relative"]) + ox, y_of(100 * row["replay_relative"]) + oy
            out.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="7" fill="{GRAY}" '
                       f'text-anchor="{anchor}">{text}</text>')
    assert not NOTES, NOTES
    # legend in the empty upper-left quadrant
    lx, ly = x_of(-7.4), y_of(11.1)
    for index, (pair, (color, kind)) in enumerate(STYLE.items()):
        x = lx + 4 + index * 40
        out.append(marker(kind, x, ly - 3, color, True))
        out.append(f'<text x="{x + 6:.2f}" y="{ly:.2f}">{pair.replace("->", " \u2192 ")}</text>')
    out.append(marker("circle", lx + 4, ly + 10, "#7F7F7F", False))
    out.append(f'<text x="{lx + 10:.2f}" y="{ly + 13:.2f}">Open: not separable</text>')
    out.append(f'<path d="M{lx - 2:.2f} {ly + 23:.2f} H{lx + 10:.2f}" stroke="#9A9A9A" stroke-width="1"/>')
    out.append(f'<text x="{lx + 13:.2f}" y="{ly + 26:.2f}">Repeat gap (\u00b1)</text>')
    out.append(f'<path d="M{lx - 2:.2f} {ly + 36:.2f} H{lx + 10:.2f}" stroke="#7F7F7F" stroke-width="1" '
               f'stroke-dasharray="4 3"/>')
    out.append(f'<text x="{lx + 13:.2f}" y="{ly + 39:.2f}">Estimate = measured</text>')
    out.append(marker("circle", lx + 4, ly + 47, "#7F7F7F", True))
    out.append(ring("circle", lx + 4, ly + 47))
    out.append(f'<text x="{lx + 13:.2f}" y="{ly + 50:.2f}">Outline: conc. 4</text>')
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rows, dropped = load()
    Path(sys.argv[1]).write_text(draw(rows, dropped), encoding="utf-8")
    for row in rows:
        print(row["concurrency"], row["kv_bucket"], row["pair"], row["source"],
              f'{row["replay_relative"]:+.3f}', f'{row["actual_relative"]:+.3f}', row["direction"])


if __name__ == "__main__":
    main()
