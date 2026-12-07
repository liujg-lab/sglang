"""Compare T_K prediction forms on the ledger's own d_round stream.

Usage:
    python verify_fit_compare.py draft.log [more.log ...]
        [--warm prefit_draft.log ...] [--client client.jsonl ...]
        [--burn N] [--by-k] [--json out.json]

Every ``[CLEAR ledger d_round]`` row is replayed in log order: predict first,
then update. Rows are read one line at a time, so large logs are fine.

Forms (the measured value is ``t_k_us / 1000``, in ms):
    table       logged ``h_pred_ms + q_pred_ms``: the H table (prefix curve,
                cell offset, isotonic in K) plus Q. This is what chooses K.
    shadow_log  logged ``verify_pred_ms``: the Draft shadow regression. Only
                a Draft with ``SGLANG_CLEAR_TARGET_BACKEND=cuda`` logs it;
                NPU logs leave it null.
    shadow      replay of the shadow regression: one ``ForgettingRegressor``
                on [1, b, sum_ell, (K+1) * sum_ell], min samples 6, as in the
                ledger. On a CUDA log it should equal ``shadow_log``; the
                script prints the largest difference as a check.
    cell_sum    like a Draft layer cell: one regressor per (b, K) on
                [1, sum_ell], with the layer ridge, min samples and span check.
    cell_max    the same per (b, K), on [1, max_ell].

The replayed forms update on the same rounds the ledger's shadow fit uses:
not excluded, not ``draft_floor``, no ``row_short_rids``, not
``over_bucket``, with ``t_k_us``. Prefit keep rounds are not excluded, so
they warm the fits when the log holds an in-process prefit. A run that loads
a fit file has no prefit rounds: its replayed fits start cold while the table
starts from the file. Pass the prefit run's Draft log with ``--warm`` (it is
replayed into every fresh fit set first, update only), or skip early rounds
with ``--burn``. The script warns when no prefit round reached the fits.

Evaluated rounds: not excluded, ``prefit`` null, with ``t_k_us``. With
``--client`` (one per log, or one for all), only rounds whose rids are all
formal ids (``response_meta_info.id``) count, as in table 4 and table 6.

Errors are reported on the rounds where every compared form has a price, so
the forms are scored on the same rounds. ``shadow_log`` joins the comparison
only when the logs have it. Bias is predicted minus measured (ms), MAE is the
mean absolute error (ms), rel is MAE over the mean measured value. Rows with
b > 1 are also split by prefix spread, ``max_ell - mean(ell)``: a CUDA Target
whose cost follows sum_ell, not max_ell, would show the table's bias rising
with spread.

Standard library only. The ledger module is loaded from this repository by
file path, so ``sglang`` does not need to import.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PKG = os.path.join(REPO, "python", "sglang", "srt", "speculative", "clear_tree_remote")
TAG = "[CLEAR ledger d_round]"
FORMS = ("table", "shadow_log", "shadow", "cell_sum", "cell_max")
REPLAYED = ("shadow", "cell_sum", "cell_max")
SPREAD_BINS = ((0, 64), (64, 256), (256, None))


def _load_ledger():
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.speculative",
        "sglang.srt.speculative.clear_tree_remote",
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
    full = "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger"
    spec = importlib.util.spec_from_file_location(
        full, os.path.join(PKG, "clear_tree_ledger.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load_ledger()


def _num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def rounds(path):
    """Yield d_round records in log order, one line at a time."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            at = line.find(TAG)
            if at < 0:
                continue
            text = line[at + len(TAG) :].strip()
            try:
                record = json.loads(text)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def formal_ids(path):
    found = set()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            meta = json.loads(line).get("response_meta_info")
            rid = meta.get("id") if isinstance(meta, dict) else None
            if isinstance(rid, str) and rid:
                found.add(rid)
    return found


class Fits:
    """The replayed forms, fresh per log."""

    def __init__(self):
        self.shadow = L.ForgettingRegressor(4, L.VERIFY_MIN_SAMPLES)
        self.cells = {"cell_sum": {}, "cell_max": {}}
        self.updates = 0
        self.prefit_updates = 0

    @staticmethod
    def _shape(record):
        lens = [int(x) for x in record.get("prefix_lens") or []]
        b = int(record["b"])
        k = int(record["k"])
        sum_ell = sum(lens) if lens else int(record.get("sum_ell") or 0)
        max_ell = max(lens) if lens else int(record.get("max_ell") or 0)
        return b, k, sum_ell, max_ell

    def _cell(self, form, b, k):
        table = self.cells[form]
        model = table.get((b, k))
        if model is None:
            model = L.ForgettingRegressor(
                2, L.LAYER_MIN_SAMPLES, ridge=L.LAYER_RIDGE, span_feature=1
            )
            table[(b, k)] = model
        return model

    def predict(self, record):
        b, k, sum_ell, max_ell = self._shape(record)
        out = {}
        if self.shadow.n >= L.VERIFY_MIN_SAMPLES:
            pred = self.shadow.predict(L._cuda_features(b, sum_ell, k))
            out["shadow"] = pred if pred not in (None, 0.0) else None
        else:
            out["shadow"] = None
        for form, x in (("cell_sum", sum_ell), ("cell_max", max_ell)):
            model = self.cells[form].get((b, k))
            features = [1.0, float(x)]
            pred = None
            if model is not None and model.span_allows(features):
                pred = model.predict(features)
                if pred is not None and pred <= 0:
                    pred = None
            out[form] = pred
        return out

    def update(self, record):
        b, k, sum_ell, max_ell = self._shape(record)
        measured = float(record["t_k_us"]) / 1000.0
        self.shadow.update(L._cuda_features(b, sum_ell, k), measured)
        self._cell("cell_sum", b, k).update([1.0, float(sum_ell)], measured)
        self._cell("cell_max", b, k).update([1.0, float(max_ell)], measured)
        self.updates += 1
        if record.get("prefit") is not None:
            self.prefit_updates += 1


def fits_on(record):
    """Rounds the ledger's shadow regression would update on."""
    return (
        _num(record.get("t_k_us"))
        and _num(record.get("b"))
        and _num(record.get("k"))
        and not record.get("excluded")
        and not record.get("draft_floor")
        and not record.get("row_short_rids")
        and not record.get("over_bucket")
    )


def evaluated(record, ids):
    if record.get("excluded") or record.get("prefit") is not None:
        return False
    if not _num(record.get("t_k_us")) or not _num(record.get("b")):
        return False
    if ids is None:
        return True
    rids = record.get("rids")
    return isinstance(rids, list) and bool(rids) and all(rid in ids for rid in rids)


def replay(path, fits, ids, burn, rows, check):
    """Predict, then update. Append evaluated rows; return per-log counts."""
    seen = 0
    kept = 0
    for record in rounds(path):
        if rows is not None and evaluated(record, ids):
            seen += 1
            if seen > burn:
                pred = fits.predict(record)
                h = record.get("h_pred_ms")
                q = record.get("q_pred_ms")
                pred["table"] = float(h) + float(q or 0.0) if _num(h) else None
                logged = record.get("verify_pred_ms")
                pred["shadow_log"] = float(logged) if _num(logged) else None
                if pred["shadow_log"] is not None and pred["shadow"] is not None:
                    diff = abs(pred["shadow_log"] - pred["shadow"])
                    check["n"] += 1
                    check["max_abs_ms"] = max(check["max_abs_ms"], diff)
                lens = [int(x) for x in record.get("prefix_lens") or []]
                spread = (max(lens) - sum(lens) / len(lens)) if lens else 0.0
                rows.append(
                    {
                        "b": int(record["b"]),
                        "k": int(record["k"]),
                        "spread": spread,
                        "measured": float(record["t_k_us"]) / 1000.0,
                        "pred": pred,
                    }
                )
                kept += 1
        if fits_on(record):
            fits.update(record)
    return seen, kept


def stats(pairs):
    if not pairs:
        return None
    n = len(pairs)
    bias = sum(p - m for p, m in pairs) / n
    mae = sum(abs(p - m) for p, m in pairs) / n
    mean = sum(m for _p, m in pairs) / n
    return {"n": n, "bias_ms": bias, "mae_ms": mae, "rel": mae / mean if mean else None}


def score(rows, forms, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    out = {}
    for name in sorted(groups, key=lambda item: (str(type(item)), item)):
        items = groups[name]
        out[name] = {
            form: stats([(row["pred"][form], row["measured"]) for row in items])
            for form in forms
        }
    return out


def spread_label(spread):
    for low, high in SPREAD_BINS:
        if spread >= low and (high is None or spread < high):
            return f"[{low},{high})" if high is not None else f">={low}"
    return "?"


def print_block(title, table, forms):
    print(f"\n## {title}")
    head = f"{'group':>12} {'n':>7}"
    for form in forms:
        head += f" | {form + ' bias/MAE/rel':>27}"
    print(head)
    for name, by_form in table.items():
        first = next((s for s in by_form.values() if s), None)
        line = f"{str(name):>12} {first['n'] if first else 0:>7}"
        for form in forms:
            s = by_form[form]
            if s is None:
                line += f" | {'-':>27}"
            else:
                rel = "-" if s["rel"] is None else f"{100 * s['rel']:.2f}%"
                line += f" | {s['bias_ms']:+8.3f} {s['mae_ms']:8.3f} {rel:>8}"
        print(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+", help="Draft logs to evaluate")
    parser.add_argument("--warm", nargs="*", default=[], help="Draft logs replayed first, update only")
    parser.add_argument("--client", nargs="*", default=[], help="client jsonl per log, or one for all")
    parser.add_argument("--burn", type=int, default=0, help="skip the first N evaluated rounds per log")
    parser.add_argument("--by-k", action="store_true", help="also score per (b, K)")
    parser.add_argument("--json", help="write the scores here")
    args = parser.parse_args(argv)

    if args.client and len(args.client) not in (1, len(args.logs)):
        parser.error("--client takes one file, or one per log")
    rows = []
    check = {"n": 0, "max_abs_ms": 0.0}
    per_log = []
    for index, path in enumerate(args.logs):
        ids = None
        if args.client:
            ids = formal_ids(args.client[0 if len(args.client) == 1 else index])
        fits = Fits()
        for warm in args.warm:
            replay(warm, fits, None, 0, None, check)
        warm_updates = fits.updates
        warm_prefit = fits.prefit_updates
        seen, kept = replay(path, fits, ids, args.burn, rows, check)
        per_log.append(
            {
                "log": path,
                "evaluated": seen,
                "kept_after_burn": kept,
                "warm_updates": warm_updates,
                "prefit_updates": fits.prefit_updates,
                "fit_updates": fits.updates,
            }
        )
        print(
            f"{path}: evaluated {seen}, kept {kept}, fit updates {fits.updates} "
            f"(warm {warm_updates}, prefit rounds {fits.prefit_updates}, of which warm {warm_prefit})"
        )
        if fits.prefit_updates == 0:
            print(
                "  warning: no prefit round reached the replayed fits; they start cold "
                "while the table starts from the fit file. Use --warm or --burn."
            )

    if not rows:
        print("no evaluated rounds")
        return 1
    forms = [form for form in FORMS if any(row["pred"][form] is not None for row in rows)]
    print("\n## coverage (rounds with a price / evaluated rounds)")
    for form in FORMS:
        priced = sum(row["pred"][form] is not None for row in rows)
        print(f"{form:>12} {priced:>7} / {len(rows)}")
    if check["n"]:
        print(
            f"\nshadow replay vs logged verify_pred_ms: {check['n']} rounds, "
            f"max |diff| {check['max_abs_ms']:.6f} ms"
        )
    elif "shadow_log" not in forms:
        print("\nno verify_pred_ms in the logs (NPU backend on the Draft); shadow_log left out")

    common = [row for row in rows if all(row["pred"][form] is not None for form in forms)]
    print(f"\ncommon rounds (every form in {forms} priced): {len(common)} / {len(rows)}")
    report = {"logs": per_log, "forms": forms, "common": len(common), "shadow_check": check}
    blocks = [
        ("all", lambda row: "all"),
        ("by b", lambda row: f"b={row['b']}"),
    ]
    if args.by_k:
        blocks.append(("by (b, K)", lambda row: f"b={row['b']},K={row['k']}"))
    for title, key in blocks:
        table = score(common, forms, key)
        print_block(title, table, forms)
        report[title] = table
    multi = [row for row in common if row["b"] > 1]
    if multi:
        table = score(multi, forms, lambda row: f"b={row['b']} {spread_label(row['spread'])}")
        print_block("b > 1 by prefix spread (max_ell - mean ell)", table, forms)
        report["b>1 by spread"] = table
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
