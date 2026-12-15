import argparse
import json
import math
from pathlib import Path

_ROUND = "[CLEAR ledger d_round] "
_KINDS = {"ordinary", "probe_w", "superset"}
_SKIPS = {
    "prefit",
    "reply_failed",
    "fallback",
    "reply_not_all_new",
    "no_tree",
    "non_value",
    "seed_only",
    "smart",
    "probe",
    "locked",
    "tau",
}


def _gamma(value):
    return type(value) in (int, float) and 0 < value <= 1


def _snapshot(value):
    return (
        isinstance(value, list)
        and len(value) == 4
        and _gamma(value[0])
        and all(type(x) in (int, float) and math.isfinite(x) for x in value[1:3])
        and type(value[3]) is int
        and value[3] >= 0
    )


def _committed(record):
    body = record.get("w_cpg")
    width = record.get("w")
    if (
        record.get("policy_estimator") != "w_cpg"
        or record.get("w_cpg_committed") is not True
        or record.get("gain_ratio") is not None
        or not isinstance(body, dict)
        or body.get("width") != width
    ):
        return None, "expected a W-CPG commit for the actual width"
    before, after = body.get("before"), body.get("after")
    if not _snapshot(before) or not _snapshot(after):
        return None, "invalid before/after snapshots"
    observations = body.get("observations")
    if (
        not isinstance(observations, list)
        or not observations
        or after[3] - before[3] != len(observations)
        or any(
            not isinstance(row, list)
            or len(row) != 8
            or not _gamma(row[6])
            or row[6] != before[0]
            for row in observations
        )
    ):
        return None, "observations, sample increment or decision gamma do not match"
    failed = body.get("solve_failed", False)
    if type(failed) is not bool or (failed and after[0] != before[0]):
        return None, "invalid solve_failed state"
    return (before, after, failed), None


def _short(count):
    return type(count) in (int, float) and 0 <= count <= 1


def check_widths(records, formal_rids, verify_counts=None):
    """Check W-CPG per actual width, and that the rounds cover every request.

    The Draft logs a round only for a STEP, and the Target sends STEP after a
    verify, to unfinished requests. A request that joins a running batch and
    ends at its first verify therefore has no round. ``verify_counts`` maps a
    request ID to the client's ``spec_verify_ct``. An uncovered request with at
    most one verify is listed in ``uncovered_short``. Any other uncovered
    request, or one without a count, is an error.
    """
    widths, previous, errors = {}, {}, []
    owned = set()
    unbuilt_skips = {}
    eligible = 0
    for record in records:
        rpc = f"{record.get('session_id')}/{record.get('rpc_seq')}"
        width, kind = record.get("w"), record.get("w_kind")
        status = record.get("w_cpg_eligibility")
        has_build = type(width) is int and width > 0 and kind in _KINDS
        rids = set(record.get("rids") or ()) | set(record.get("row_short_rids") or ())
        formal = bool(rids) and rids <= formal_rids
        if formal:
            owned.update(rids)
            if type(record.get("excluded")) is not bool:
                errors.append(f"{rpc}: missing round exclusion status")
        clean = formal and not record.get("prefit") and record.get("excluded") is False
        committed = record.get("w_cpg_committed") is True or "w_cpg" in record
        parsed = None
        if committed:
            if status != "eligible" or not has_build:
                errors.append(f"{rpc}: W-CPG commit without an eligible real build")
            else:
                parsed, reason = _committed(record)
                if parsed is None:
                    errors.append(f"{rpc} W={width}: {reason}")
                else:
                    before, after, _ = parsed
                    if before != previous.get(width, [1, 0, 0, 0]):
                        errors.append(
                            f"{rpc} W={width}: discontinuous state or missing cold start"
                        )
                    previous[width] = after
        if not clean:
            continue
        if status != "eligible" and status not in _SKIPS:
            errors.append(f"{rpc}: missing or unknown W-CPG eligibility")
            continue
        if not has_build:
            if status == "eligible" or kind is not None:
                errors.append(f"{rpc}: missing actual build width or kind")
            else:
                unbuilt_skips[status] = unbuilt_skips.get(status, 0) + 1
            continue
        stats = widths.setdefault(
            width,
            {
                "eligible": 0,
                "committed": 0,
                "solve_failed": 0,
                "skips": {},
                "before": None,
                "after": None,
                "by_kind": {},
            },
        )
        counts = stats["by_kind"].setdefault(
            kind, {"eligible": 0, "committed": 0, "skipped": 0}
        )
        if status != "eligible":
            stats["skips"][status] = stats["skips"].get(status, 0) + 1
            counts["skipped"] += 1
            continue
        eligible += 1
        stats["eligible"] += 1
        counts["eligible"] += 1
        if parsed is None:
            if not committed:
                errors.append(
                    f"{rpc} W={width}: eligible {kind} round did not commit W-CPG"
                )
            continue
        before, after, failed = parsed
        if stats["before"] is None:
            stats["before"] = before
        stats["after"] = after
        stats["committed"] += 1
        stats["solve_failed"] += int(failed)
        counts["committed"] += 1

    verify_counts = verify_counts or {}
    missing = formal_rids - owned
    short = {
        rid: verify_counts[rid] for rid in missing if _short(verify_counts.get(rid))
    }
    if not formal_rids or missing - set(short):
        errors.append(
            f"missing formal Draft coverage: {len(owned)}/{len(formal_rids)} request IDs"
            f", unexplained: {sorted(missing - set(short))[:5]}"
        )
    if not eligible:
        errors.append("no eligible formal W-CPG rounds")
    return {
        "passed": not errors,
        "errors": errors,
        "eligible_widths": sorted(
            w for w, stats in widths.items() if stats["eligible"]
        ),
        "by_width": widths,
        "unbuilt_skips": unbuilt_skips,
        "uncovered_short": short,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Check W-CPG on a complete Draft log slice from one cold start and verify regime."
    )
    parser.add_argument("--draft-log", required=True, type=Path)
    parser.add_argument(
        "--client", required=True, type=Path, help="formal client JSONL"
    )
    args = parser.parse_args()
    try:
        with args.client.open(encoding="utf-8") as stream:
            verify_counts = {}
            for line in stream:
                if not line.strip():
                    continue
                meta = json.loads(line).get("response_meta_info") or {}
                rid = meta.get("id")
                if isinstance(rid, str) and rid:
                    verify_counts[rid] = meta.get("spec_verify_ct")
        with args.draft_log.open(encoding="utf-8") as stream:
            records = []
            for line in stream:
                if "[CLEAR] target verify changed " in line:
                    raise ValueError("multiple verify regimes in the Draft log slice")
                if _ROUND in line:
                    records.append(json.loads(line.split(_ROUND, 1)[1]))
        report = check_widths(records, set(verify_counts), verify_counts)
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        report = {"passed": False, "errors": [str(exc)]}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
