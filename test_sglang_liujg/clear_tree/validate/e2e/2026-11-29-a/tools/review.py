#!/usr/bin/env python3
"""Review this run's saved evidence offline. Invoke with python3 -B.

Never write raw/ or any earlier run. Reports are exclusive-create. Exit 0
means verified, 1 means incomplete/unverified, and 2 means no report written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import review_helpers
from review_helpers import DATASETS, FIT_FILES, N, ROLES, TAU, Evidence, finite, obj, sha
from warmup_logs import S_CAP, WARMUP_COMPLETE, startup_error

RUN = Path(__file__).resolve().parents[1]
META = json.loads((RUN / "meta.json").read_text())
RUN_ID = META["run_id"]
COMMIT = META["commit"]
REFERENCE = RUN.with_name(META["reference"])
FIT_REFERENCE = RUN.with_name(META["fit_reference"])
prior = vars(review_helpers)
MATRIX = [(f"{i:02d}", mode, dataset, concurrency)
          for i, (mode, dataset, concurrency) in enumerate(
              ((m, d, c) for m in FIT_FILES for d in DATASETS for c in (1, 4)), 1)]
BUCKETS = [256, 512, 1024, 2048, 4096]
SHARED = {
    "python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py",
    "python/sglang/srt/speculative/standalone_remote/verifier/sr_target_tree_fia.py",
}
CAPTURE_END = re.compile(r"TP0\].*Capture npu graph end\. Time elapsed: (\d+(?:\.\d+)?) s")
STAMP = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.\d+)?(?: TP\d+)?\]")
EARLY_N = 100
SPIKE_MS = 150


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def sealed_files(evidence, archive):
    return dict((match[2], match[1]) for match in re.finditer(
        r"^([a-f0-9]{64})  (\S+)$", evidence.text(archive / "raw/SHA256SUMS"), re.M))


def fit_baseline(evidence):
    published = sealed_files(evidence, FIT_REFERENCE)
    hashes = {}
    for mode, name in FIT_FILES.items():
        relative = f"{mode}/{name}"
        path = FIT_REFERENCE / "raw" / relative
        actual = evidence.read(path, digest, None)
        hashes[mode] = actual if sha(actual) and published.get(relative) == actual else None
    return hashes


def runtime_review(evidence, sync):
    records = {action: evidence.json(sync / f"shared-target-{action}.json")
               for action in ("before", "installed", "restored")}
    before, installed, restored = (obj(records[action].get("files")) for action in records)
    expected = obj(records["before"].get("expected"))
    imports = obj(records["installed"].get("imports"))
    paths = obj(imports.get("files"))
    installed_ok = (set(before) == set(installed) == set(expected) == set(paths) == SHARED
                    and records["installed"].get("expected") == expected
                    and records["installed"].get("matches") is True
                    and all(sha(obj(before[p]).get("sha256")) and sha(expected[p])
                            and installed[p] == dict(before[p], sha256=expected[p])
                            and isinstance(paths[p], str) and paths[p].startswith("/") and paths[p].endswith("/" + p)
                            for p in SHARED)
                    and all(isinstance(imports.get(key), str) and imports[key] for key in ("torch", "torch_npu")))
    restored_ok = (set(before) == SHARED and restored == before and records["restored"].get("matches") is True)
    return records, installed_ok, restored_ok


def stamp(line):
    if match := STAMP.search(line):
        return datetime.fromisoformat(match[1])
    return None


def target_startup(path, before):
    result = dict(capture_rank0_s=None, graph_start_to_http_startup_s=None, geometry=[], warmup=[], warmup_errors=[])
    capture_start = None
    with path.open("rb") as handle:
        end = 0
        for raw in handle:
            end += len(raw)
            if before is not None and end > before:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if "TP0] Capture npu graph begin." in line:
                capture_start = stamp(line)
            if match := S_CAP.search(line):
                result["geometry"].append(dict(rank=int(match[1]), s_cap=int(match[2]), buckets=json.loads(match[3])))
            if match := CAPTURE_END.search(line):
                value = float(match[1])
                result["capture_rank0_s"] = value if finite(value) else None
            if match := WARMUP_COMPLETE.match(line):
                elapsed = float(match[3])
                result["warmup"].append(dict(baked=int(match[1]), tree=int(match[2]),
                                             elapsed_ms=elapsed if finite(elapsed) else None))
            elif startup_error(line) and len(result["warmup_errors"]) < 10:
                result["warmup_errors"].append(line)
            if "Application startup complete." in line:
                arrived = stamp(line)
                if capture_start and arrived and arrived >= capture_start:
                    result["graph_start_to_http_startup_s"] = (arrived - capture_start).total_seconds()
                if before is None:
                    break
    return result


def warmup_review(evidence, path, startup, captures):
    receipt = evidence.json(path)
    observed = startup.get("warmup", [])
    geometry = sorted(startup.get("geometry", []), key=lambda row: row["rank"])
    shapes = [list(shape) for shape in sorted(captures) if shape[1] > 1]
    expect = len(shapes) * len(BUCKETS)
    values = {key: receipt.get(key) for key in ("baked", "tree", "elapsed_ms")}
    bad = any(receipt.get(key) for key in ("skipped", "skip", "error", "errors", "skip_lines", "error_lines"))
    passed = (geometry == [dict(rank=rank, s_cap=max(BUCKETS), buckets=BUCKETS) for rank in (0, 1)]
              and type(values["baked"]) is int and values["baked"] == 0
              and type(values["tree"]) is int and values["tree"] == expect == 90
              and finite(values["elapsed_ms"]) and values["elapsed_ms"] > 0
              and all(receipt.get(key, want) == want for key, want in
                      dict(expected_tree=expect, s_cap=max(BUCKETS), buckets=BUCKETS, verify_shapes=shapes).items())
              and observed == [values] and not bad and not startup.get("warmup_errors"))
    return receipt, passed


def timer_sample(path, interval, kind, own=None):
    """Sample an early fixed set of formal timings, never align host clocks."""
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        return None
    lo, hi = interval
    if not all(type(v) is int for v in interval) or not 0 <= lo < hi:
        return None
    target = kind == "t_verify"
    metric = "verify_wall_us" if target else "hold_ms"
    fence = set()
    samples = []
    with path.open("rb") as handle:
        handle.seek(lo)
        for raw in handle:
            lo += len(raw)
            if lo > hi:
                break
            line = raw.decode("utf-8", errors="replace")
            if target and fence != {"0", "1", "200"}:
                fence.update(prior["FLUSH"].findall(line))
                fence.update(prior["HTTP_FLUSH"].findall(line))
                continue
            if not (match := prior["LEDGER"].search(line)) or match[1] != kind:
                continue
            row = prior["parse_object"](line[match.end():], suffix=target)
            if not target:
                rids = prior["ids_in"](row)
                if not own or not rids or not rids <= own or row.get("prefit") is not None or row.get("excluded") is not False:
                    continue
            value = row.get(metric)
            if finite(value) and value >= 0:
                samples.append(value / 1000 if target else value)
            if len(samples) == EARLY_N:
                break
    return dict(samples=len(samples), max_ms=max(samples, default=None),
                over_150_ms=sum(v > SPIKE_MS for v in samples)) if samples else None


def read_comparison(reader, default=None):
    # Timing diagnostics are descriptive, not pass/fail criteria. Missing
    # historical logs must not be interpreted as zero spikes or timing deltas.
    try:
        return reader()
    except (OSError, ValueError, OverflowError):
        return default


def reference_ids(raw, trial_id):
    paths = list((raw / trial_id).glob("client.*.jsonl"))
    if len(paths) != 1:
        return set()
    ids = set()
    with paths[0].open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rid = obj(prior["parse_object"](line).get("response_meta_info")).get("id")
                if isinstance(rid, str) and rid:
                    ids.add(rid)
    return ids


def early(raw, trial, own):
    bounds = obj(trial.get("log_boundaries"))
    root = raw / trial["mode"]
    return dict(target_verify=read_comparison(lambda: timer_sample(root / "target.log", bounds.get("target"), "t_verify")),
                draft_hold=read_comparison(lambda: timer_sample(root / "draft.log", bounds.get("draft"), "d_round", own)))


def compare(trials, references, modes, raw, trial_ids):
    old_raw = REFERENCE / "raw"
    paired, early_rows, startup = [], [], {}
    for trial in trials:
        key = trial_key(trial)
        ref = references.get(key, {})
        metrics = ("tok_s", "accept_ratio", "total_accepted", "total_draft", "output_tokens", "wall_s")
        old, new = ({k: row.get(k) for k in metrics} for row in (ref, trial))
        comparable = (ref.get("status") == trial["status"] == "verified"
                      and sha(ref.get("ordered_items_sha256"))
                      and ref["ordered_items_sha256"] == trial["ordered_items_sha256"])
        paired.append(dict(trial=trial["id"], mode=key[0], dataset=key[1], concurrency=key[2],
                           reference_trial=ref.get("id"), comparable=comparable, reference=old, current=new,
                           tok_s_change_pct=100 * (new["tok_s"] / old["tok_s"] - 1)
                               if comparable and finite(new["tok_s"]) and finite(old["tok_s"]) and old["tok_s"] > 0 else None,
                           accept_change_pp=100 * (new["accept_ratio"] - old["accept_ratio"])
                               if comparable and finite(new["accept_ratio"]) and finite(old["accept_ratio"]) else None))
        old_ids = read_comparison(lambda: reference_ids(old_raw, ref["id"]), set()) if ref else set()
        early_rows.append(dict(trial=trial["id"], reference=early(old_raw, ref, old_ids) if ref else None,
                               current=early(raw, trial, set(trial_ids[trial["id"]]))))
    for mode in FIT_FILES:
        reference_first = references.get((mode, DATASETS[0], 1), {})
        interval = obj(reference_first.get("log_boundaries")).get("target")
        before = interval[0] if isinstance(interval, list) and interval and type(interval[0]) is int else None
        startup[mode] = dict(reference=read_comparison(lambda: target_startup(old_raw / mode / "target.log", before)),
                             current=modes[mode]["target_startup"])
    return dict(reference=REFERENCE.name, paired_formal=paired, startup=startup, early_formal=early_rows,
                timing_note="Startup times are separate from formal wall. Early timing uses up to 100 Target verify rows "
                            "after the local flush fence and up to 100 non-excluded, request-ID-matched Draft hold rows. "
                            "Null means unobserved, not zero. One trial per cell; no repeatability or causal claim.")


def trial_key(row):
    # The published reference has one verified trial per mode/dataset/concurrency.
    key = (row.get("mode"), row.get("dataset"), row.get("concurrency"))
    return key if isinstance(key[0], str) and isinstance(key[1], str) and type(key[2]) is int else None


def review(run):
    evidence = Evidence(run)
    raw = run / "raw"
    sync = raw / "sync"
    modes, mode_gates, trials, trial_gates, trial_ids = {}, {}, [], {}, {}
    manifests = [evidence.text(sync / f"{name}.manifest") for name in ("head", "draft", "npu")]
    ref_hashes = fit_baseline(evidence)
    sync_hashes = {when: evidence.json(sync / f"fit-hashes-{when}.json") for when in ("preflight", "post-sync")}
    receipt = "sync/data-identity.json"
    identity = evidence.json(raw / receipt)
    reference_path = REFERENCE / "raw" / receipt
    reference_identity = evidence.json(reference_path)
    reference_digest = evidence.read(reference_path, digest, None)
    reference_seal = sealed_files(evidence, REFERENCE)
    reference = evidence.json(REFERENCE / "summary.json")
    reference_trials = reference.get("trials")
    references = {key: row for row in reference_trials if (key := trial_key(obj(row))) is not None} if isinstance(reference_trials, list) else {}
    reference_orders = {dataset: {ref.get("ordered_items_sha256") for (_, name, _), ref in references.items()
                                  if name == dataset and sha(ref.get("ordered_items_sha256"))} for dataset in DATASETS}
    runtime, installed_ok, restored_ok = runtime_review(evidence, sync)

    for i, mode, dataset, concurrency in MATRIX:
        ordinal = (int(i) - 1) % 4 + 1
        result, gates, ids = prior["client"](evidence, raw / i, mode, concurrency, ordinal)
        trials.append(dict(id=i, mode=mode, dataset=dataset, concurrency=concurrency,
                           flush_ordinal=ordinal, rpd_tau=TAU if mode == "rpd" else None, **result))
        trial_gates[i], trial_ids[i] = gates, ids
    ids = Counter(rid for values in trial_ids.values() for rid in values)
    all_formal = set(ids)
    ledger_ids = {role: set() for role in ROLES}
    for mode in FIT_FILES:
        root = raw / mode
        logs = {role: prior["scan"](evidence, root / f"{role}.log", role) for role in ROLES}
        for role, kind in (("draft", "d_round"), ("target", "t_verify")):
            for _, _, row in logs[role]["events"][kind]:
                if row.get("prefit") is None:
                    ledger_ids[role].update(prior["ids_in"](row) & all_formal)
        modes[mode], mode_gates[mode] = prior["mode_review"](evidence, raw, mode, logs, ref_hashes)
        old_end = dict.fromkeys(ROLES, 0)
        first_target_byte = None
        for trial in (t for t in trials if t["mode"] == mode):
            trial_id = trial["id"]
            interval = prior["bounds"](evidence, raw / trial_id / "log-boundaries.json", logs)
            if trial["flush_ordinal"] == 1 and "target" in interval:
                first_target_byte = interval["target"][0]
            nonoverlap = all(role in interval and interval[role][0] >= old_end[role] for role in ROLES)
            for role, (_, end) in interval.items():
                old_end[role] = max(old_end[role], end)
            own = set(trial_ids[trial_id])
            draft, layers, dg = prior["draft_review"](logs["draft"], own, all_formal, interval.get("draft"), mode)
            target, tg = prior["target_review"](logs["target"], own, all_formal, interval.get("target"), mode,
                                                 trial["flush_ordinal"])
            gates = trial_gates[trial_id]
            gates.update(log_boundaries=nonoverlap, **dg, **tg)
            trial.update(log_boundaries=interval, draft_rounds=draft, draft_layers=layers, target_verify=target,
                         status="verified" if all(gates.values()) else "incomplete_or_unverified")
        startup = evidence.read(root / "target.log", lambda p: target_startup(p, first_target_byte), {})
        warmup, passed = warmup_review(evidence, root / "target-warmup.json", startup, logs["target"]["captures"])
        modes[mode].update(target_startup=startup, target_warmup_receipt=warmup)
        mode_gates[mode]["target_graph_warmup"] = passed

    orders = {dataset: {trial["ordered_items_sha256"] for trial in trials if trial["dataset"] == dataset} for dataset in DATASETS}
    failures = sorted(p.relative_to(raw).as_posix() for root in (sync, *(raw / m for m in FIT_FILES))
                      for p in root.glob("*-failure.txt"))
    cross = dict(packages_match=bool(manifests[0].strip()) and len(set(manifests)) == 1,
                 fit_hashes_preflight_and_sync=all(sha(h) for h in ref_hashes.values())
                     and all(snapshot == ref_hashes for snapshot in sync_hashes.values()),
                 data_identity=all(prior["dataset_receipt"](obj(identity.get(name))) for name in DATASETS),
                 reference_identity_sealed=sha(reference_digest) and reference_digest == reference_seal.get(receipt),
                 reference_summary=reference.get("run_id") == REFERENCE.name and reference.get("status") == "passed"
                     and set(references) == {(m, d, c) for _, m, d, c in MATRIX}
                     and all(row.get("status") == "verified" and sha(row.get("ordered_items_sha256"))
                             for row in references.values()),
                 rsteller_reference_identity=bool(reference_identity.get("RSTeller"))
                     and identity.get("RSTeller") == reference_identity["RSTeller"],
                 watercaption_reference_identity=bool(reference_identity.get("WaterCaption"))
                     and identity.get("WaterCaption") == reference_identity["WaterCaption"],
                 same_order_within_dataset=all(len(order) == 1 and None not in order for order in orders.values()),
                 rsteller_reference_order=bool(reference_orders["RSTeller"]) and orders["RSTeller"] == reference_orders["RSTeller"],
                 watercaption_reference_order=bool(reference_orders["WaterCaption"])
                     and orders["WaterCaption"] == reference_orders["WaterCaption"],
                 global_unique_response_ids=len(ids) == len(MATRIX) * N and all(n == 1 for n in ids.values()),
                 shared_target_installed=installed_ok,
                 shared_target_restored=restored_ok,
                 no_driver_failure_receipts=not failures)
    passed = not evidence.errors and all(cross.values()) and all(
        all(gates.values()) for gates in (*trial_gates.values(), *mode_gates.values()))
    checks = dict(run_id=RUN_ID, commit=COMMIT, passed=passed, cross=cross, modes=mode_gates, trials=trial_gates,
                  errors=evidence.errors, driver_failure_receipts=failures)
    expected = len(MATRIX) * N
    credits = dict(expected=expected, observed=sum(ids.values()), unique=len(ids),
                   duplicate_ids=sum(n > 1 for n in ids.values()), missing=max(0, expected - len(ids)),
                   draft_ids_matched=len(ledger_ids["draft"]), target_ids_matched=len(ledger_ids["target"]))
    summary = dict(run_id=RUN_ID, commit=COMMIT, status="passed" if passed else "incomplete_or_unverified",
                   trials=trials, modes=modes, response_id_coverage=credits, shared_target=runtime,
                   fit_hash_reference=f"{FIT_REFERENCE.name}/raw/SHA256SUMS", sync_fit_hashes=sync_hashes,
                   layer_predicate="fit is true and raw_ms > 1.5 * positive pred_ms; raw_ms uses wall_us, otherwise host_us + gpu_us",
                   layer_note="Above-threshold is necessary, not sufficient: span/readiness can suppress an update clip. "
                              "Offset-only Draft counts can include warmup; do not treat them as formal clipping evidence.",
                   data_note=f"Both dataset/image receipts and client item order are compared to {REFERENCE.name}.",
                   comparison=compare(trials, references, modes, raw, trial_ids))
    return checks, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN, help="directory containing raw/")
    parser.add_argument("--output-dir", type=Path, help="existing output directory (defaults to --run-dir)")
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    output = args.output_dir.resolve() if args.output_dir else run
    paths = [output / name for name in ("checks.json", "summary.json")]
    try:
        if not output.is_dir():
            raise OSError(f"output directory does not exist: {output}")
        if (output.is_relative_to(RUN.parent) and not output.is_relative_to(RUN)) or any(
                output.is_relative_to((p / "raw").resolve()) for p in (RUN, run)):
            raise OSError("refusing to write into another run or raw/")
        if any(path.exists() or path.is_symlink() for path in paths):
            raise FileExistsError("refusing to overwrite checks.json or summary.json; select a new --output-dir")
        try:
            checks, summary = review(run)
            serialized = [json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n" for report in (checks, summary)]
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            checks = dict(run_id=RUN_ID, commit=COMMIT, passed=False,
                          errors=[f"could not review evidence: {type(exc).__name__}: {exc}"])
            summary = dict(run_id=RUN_ID, commit=COMMIT, status="incomplete_or_unverified", trials=[], errors=checks["errors"])
            serialized = [json.dumps(report, indent=2) + "\n" for report in (checks, summary)]
        for path, text in zip(paths, serialized):
            with path.open("x", encoding="utf-8") as handle:
                handle.write(text)
    except OSError as exc:
        print(f"review: {exc}", file=sys.stderr)
        return 2
    print(f"review: {summary['status']} ({sum(t['status'] == 'verified' for t in summary['trials'])}/{len(MATRIX)} trials verified)")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
