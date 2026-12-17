"""Cell selection for the 2026-12-17-b mixed-set sweep. No service imports."""
import math

SOURCES = ("alpaca", "humaneval", "mtbench", "gsm8k")
TABLE4 = {1: (5, 32), 4: (5, 16)}


def round2(value):
    """Decimal half-up to two places. Rates are positive."""
    return math.floor(float(value) * 100 + 0.5) / 100


def usable(item):
    if not isinstance(item, dict) or item.get("decode_tok_s") is None:
        return False
    return not str(item.get("verdict") or "").startswith("作废")


def by_base(results):
    kept = {}
    for item in results:
        trial = str(item.get("trial") or "")
        base = trial[:-1] if trial.endswith("r") else trial
        if usable(item):
            kept[base] = item
    return kept


def _rate(item):
    key = "decode_tok_s" if int(item["concurrency"]) == 1 else "output_tok_s"
    return float(item[key])


def grid_cells(kept, specs):
    """specs is (trial, depth, budget). Repeated trials of one pair are averaged."""
    grouped = {}
    for trial, depth, budget in specs:
        item = kept.get(trial)
        if item is None:
            continue
        grouped.setdefault((depth, budget), []).append(item)
    cells = []
    for (depth, budget), items in grouped.items():
        rates = [_rate(item) for item in items]
        sources = {}
        for name in SOURCES:
            vals = []
            for item in items:
                value = (item.get("source_decode") or {}).get(name)
                if type(value) in (int, float):
                    vals.append(float(value))
            if vals:
                sources[name] = sum(vals) / len(vals)
        cells.append({
            "d": depth,
            "k": budget,
            "rate": sum(rates) / len(rates),
            "runs": rates,
            "trials": [str(item["trial"]) for item in items],
            "source_decode": sources,
            "n": len(items),
        })
    return cells


def pick(cells):
    return sorted(cells, key=lambda cell: (-round2(cell["rate"]), cell["d"], cell["k"]))[0]


def expand_c1(depth, budget):
    cells = []
    if depth == 5:
        cells.append(("depth", 4, budget))
    if budget == 16:
        cells.append(("budget", depth, 8))
    elif budget == 32 and depth >= 8:
        cells.append(("budget", depth, 64))
    return cells


def expand_c4(depth, budget):
    cells = []
    if depth == 5:
        cells.append(("depth", 4, budget))
    if budget == 8:
        cells.append(("budget", depth, 4))
    elif budget == 16 and depth >= 8:
        cells.append(("budget", depth, 32))
    return cells


def c1_slots(cells):
    """One expansion uses 11. Two use 11 then 12, depth before budget."""
    return {("11", "12")[index]: cell for index, cell in enumerate(cells)}


def c4_slots(cells):
    """One expansion uses 36 and 39. Two use 36, 37, 38, 39 as first, second, second, first."""
    if not cells:
        return {}
    if len(cells) == 1:
        return {"36": (*cells[0], 1), "39": (*cells[0], 2)}
    first, second = cells
    return {
        "36": (*first, 1),
        "37": (*second, 1),
        "38": (*second, 2),
        "39": (*first, 2),
    }


def retest_pool(cells, best):
    """Other cells within 1% of the current best, plus the best, at most three."""
    others = [
        cell for cell in cells
        if (cell["d"], cell["k"]) != (best["d"], best["k"])
        and best["rate"] > 0
        and (best["rate"] - cell["rate"]) / best["rate"] < 0.01
    ]
    if not others:
        return []
    return sorted([best, *others], key=lambda cell: -cell["rate"])[:3]


def geo_choice(cells):
    """Equal-weight geometric mean of per-source rates scaled by that source's best."""
    best = {}
    for name in SOURCES:
        vals = [cell["source_decode"][name] for cell in cells if name in cell.get("source_decode", {})]
        if not vals:
            return None
        best[name] = max(vals)
    scored = []
    for cell in cells:
        if any(name not in cell.get("source_decode", {}) for name in SOURCES):
            continue
        product = 1.0
        for name in SOURCES:
            product *= cell["source_decode"][name] / best[name]
        scored.append((product ** (1 / len(SOURCES)), cell))
    if not scored:
        return None
    _score, cell = max(scored, key=lambda item: (round2(item[0]), -item[1]["d"], -item[1]["k"]))
    return {"d": cell["d"], "k": cell["k"], "score": _score}


def c1_base():
    specs = []
    number = 1
    for depth in (5, 6, 7, 8, 9):
        for budget in (16, 32):
            specs.append((f"{number:02d}", depth, budget))
            number += 1
    return specs


def c4_base():
    forward = []
    number = 16
    for depth in (5, 6, 7, 8, 9):
        for budget in (8, 16):
            forward.append((f"{number:02d}", depth, budget))
            number += 1
    backward = []
    number = 35
    for depth in (5, 6, 7, 8, 9):
        for budget in (8, 16):
            backward.append((f"{number:02d}", depth, budget))
            number -= 1
    return forward + backward
