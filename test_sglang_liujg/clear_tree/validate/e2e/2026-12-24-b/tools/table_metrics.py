"""Ledger readers used by trial_accept.py, copied from 2026-12-16-c."""
import json
import math
import re
import sys
import types
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[4]
PIN_LINE = "[CLEAR] continuation gain ratio pinned at 1.0"
W_CPG_LINE = "[CLEAR] width-wise child-scored paired gain (winning K)"
W_PGC_LINE = "[CLEAR] width-wise paired gain calibration (winning K)"
TRACE_ROUNDS = 200
TOP1_KEYS = ("top1_ema_p", "top1_ema_samples", "top1_ema_trace")


def _load_width_functions():
    """Import the live helpers without executing ``sglang/__init__.py``."""
    root = REPO / "python" / "sglang"
    packages = {
        "sglang": root,
        "sglang.srt": root / "srt",
        "sglang.srt.speculative": root / "srt" / "speculative",
        "sglang.srt.speculative.clear_tree_remote": root / "srt" / "speculative" / "clear_tree_remote",
    }
    for name, path in packages.items():
        module = sys.modules.get(name)
        if module is None or not hasattr(module, "__path__"):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            module.__package__ = name
            sys.modules[name] = module
    sys.path.insert(0, str(REPO / "python"))
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import batch_bucket
    from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import width_kv_bucket
    return batch_bucket, width_kv_bucket


batch_bucket, width_kv_bucket = _load_width_functions()
ROUNDS = "[CLEAR ledger d_round] "
PAIRS = "[CLEAR ledger d_wpair] "


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def finite_gain(value):
    return type(value) in (int, float) and math.isfinite(float(value))


def carries_top1(record):
    return any(key in record for key in TOP1_KEYS)


def carries_wpgc(record):
    return "w_pgc" in record or "w_pgc_committed" in record


def carries_wcpg(record):
    return "w_cpg" in record or "w_cpg_committed" in record


def _gamma_ok(value):
    return type(value) in (int, float) and math.isfinite(float(value)) and 0 < float(value) <= 1


def _same_gamma(left, right):
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)


def _snapshot_ok(value):
    """[gamma, A, U, n]. Gamma is the solved value, not (A+3)/(U+3)."""
    return (
        isinstance(value, list) and len(value) == 4
        and _gamma_ok(value[0])
        and type(value[1]) in (int, float) and math.isfinite(float(value[1]))
        and type(value[2]) in (int, float) and math.isfinite(float(value[2]))
        and type(value[3]) is int and value[3] >= 0
    )


def _observation_ok(row, decision):
    if not isinstance(row, list) or len(row) != 8:
        return False
    rid, depth, winner, bound, predicted, delta, ratio, n_pairs = row
    if not isinstance(rid, str) or not rid or type(depth) is not int or depth < 2:
        return False
    if type(winner) is not int or winner < 1 or type(n_pairs) is not int or n_pairs < 0:
        return False
    if any(type(item) not in (int, float) or not math.isfinite(float(item))
           for item in (bound, predicted, delta, ratio)):
        return False
    return _gamma_ok(ratio) and _same_gamma(ratio, decision)


def samples_advanced(by_width):
    """Each width has its own counter. A later width may still be near zero."""
    if not by_width:
        return False
    advanced = False
    for samples in by_width.values():
        if any(later < earlier for earlier, later in zip(samples, samples[1:])):
            return False
        if len(samples) >= 2 and samples[-1] > samples[0]:
            advanced = True
    return advanced


def seed_only_uncommitted(record):
    """A depth-1 tree is only the seed, so W-CPG has no grown layer to commit."""
    return (
        record.get("tree_depth") == 1
        and record.get("w_cpg_committed") is False
        and "w_cpg" not in record
        and not carries_wpgc(record)
    )


def opening_widths(records):
    """First committed snapshot of each width in the trial slice, warmup included."""
    seen = {}
    for record in records:
        if record.get("w_cpg_committed") is not True:
            continue
        body = record.get("w_cpg")
        if not isinstance(body, dict):
            continue
        width = body.get("width")
        if width not in seen:
            seen[width] = body.get("before")
    return seen


def fresh_width(before):
    return (
        _same_gamma(before[0], 1.0)
        and float(before[1]) == 0.0
        and float(before[2]) == 0.0
        and int(before[3]) == 0
    )


def _pair_ok(item):
    return (
        isinstance(item, list) and len(item) == 2
        and all(type(value) in (int, float) and math.isfinite(float(value)) for value in item)
    )


def pairs_aligned(body, observations):
    """Each observation has one [[a, b], ...] row whose length is its pair count."""
    pairs = body.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != len(observations):
        return False
    for pair_rows, obs in zip(pairs, observations):
        count = obs[-1]
        if type(count) is not int or not isinstance(pair_rows, list) or len(pair_rows) != count:
            return False
        if any(not _pair_ok(item) for item in pair_rows):
            return False
    return True


def committed_indexes(records):
    """0-based index of each committed round in log order. Uncommitted rounds are absent."""
    found = {}
    seen = 0
    for record in records:
        if record.get("w_cpg_committed") is not True or not isinstance(record.get("w_cpg"), dict):
            continue
        found[id(record)] = seen
        seen += 1
    return found, seen


def trace_cutoff(records):
    """First 200 committed rounds carry pairs; every later committed round does not."""
    indexes, seen = committed_indexes(records)
    errors = []
    if seen <= TRACE_ROUNDS:
        errors.append(f"committed rounds {seen} did not exceed {TRACE_ROUNDS}")
    traced = plain = 0
    for record in records:
        if record.get("w_cpg_committed") is True and not isinstance(record.get("w_cpg"), dict):
            errors.append(f"round {record.get('rpc_seq')} committed without a w_cpg body")
            continue
        index = indexes.get(id(record))
        if index is None:
            continue
        body = record["w_cpg"]
        rows = body.get("observations")
        if index < TRACE_ROUNDS:
            if not isinstance(rows, list) or not pairs_aligned(body, rows):
                errors.append(f"round {record.get('rpc_seq')} missing aligned trace pairs")
            else:
                traced += 1
        elif "pairs" in body:
            errors.append(f"round {record.get('rpc_seq')} trace pairs present after cutoff")
        else:
            plain += 1
    if traced != TRACE_ROUNDS:
        errors.append(f"traced commits {traced} != {TRACE_ROUNDS}")
    return traced, plain, errors


def committed_wcpg(record, expect_width, expect_pairs):
    """Return ((samples, gamma, failed, before), None) or (None, reason)."""
    if record.get("w_cpg_committed") is not True:
        return None, "not committed"
    if carries_wpgc(record):
        return None, "carries w_pgc"
    body = record.get("w_cpg")
    if not isinstance(body, dict):
        return None, "missing body"
    if body.get("width") != expect_width:
        return None, f"width {body.get('width')} expected {expect_width}"
    before, after = body.get("before"), body.get("after")
    if not _snapshot_ok(before) or not _snapshot_ok(after):
        return None, "snapshot"
    failed = body.get("solve_failed", False)
    if failed is not False and failed is not True:
        return None, "solve_failed"
    if failed and not _same_gamma(after[0], before[0]):
        return None, "solve_failed changed gamma"
    rows = body.get("observations")
    if not isinstance(rows, list) or not rows or any(not _observation_ok(row, before[0]) for row in rows):
        return None, "observations"
    if expect_pairs:
        if not pairs_aligned(body, rows):
            return None, "trace pairs"
    elif "pairs" in body:
        return None, "trace pairs present"
    if int(after[3]) != int(before[3]) + len(rows):
        return None, "sample count"
    return (int(after[3]), float(after[0]), bool(failed), before), None


def formal_ids(rows):
    found = set()
    for record in rows:
        meta = record.get("response_meta_info")
        rid = meta.get("id") if isinstance(meta, dict) else None
        if isinstance(rid, str) and rid:
            found.add(rid)
    return found


def _records(text, marker):
    rows = []
    for line in text.splitlines():
        if marker not in line:
            continue
        rows.append(json.loads(line.split(marker, 1)[1]))
    return rows


def load_rounds(text):
    return _records(text, ROUNDS)


def load_pairs(text):
    return _records(text, PAIRS)


def classify(record, ids):
    """formal when every rid is a formal request; mixed when only some are."""
    rids = record.get("rids")
    if not isinstance(rids, list) or not rids or not all(isinstance(rid, str) and rid for rid in rids):
        return "unmatched"
    inside = [rid in ids for rid in rids]
    if all(inside):
        return "formal"
    if any(inside):
        return "mixed"
    return "unmatched"
