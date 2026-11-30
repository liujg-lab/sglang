#!/usr/bin/env python3
"""Run fresh-prefit Greedy and RPD blocks and check tree-mass accept bins."""
import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from staging import META, RAW, REPO, SYNC, StagingDriver, base, fit_coverage, require
from supervisor_base import guard_output
from warmup_logs import S_CAP, WARMUP_COMPLETE, WARMUP_LOG, startup_error

FIT_LOG = (r"no fit file|stashed fit file|wrote fit file|accept ratio binned by tree mass|"
           r"layer slope priors installed|prefit layer weight capped|"
           r"installed [0-9]+ hold cells from the fit file|prefit required|fit file.*unreadable|"
           r"target verifies with RPD|prefit started|prefit driver finished state=|CLEAR fit_state|rpd_flat")
BIN_LOG = "[CLEAR] accept ratio binned by tree mass, width 1.5"
TERMINAL_BAD = {"failed", "disabled", "legacy", "breaker"}
MODES = ("greedy", "rpd")
FIT_NAMES = {"greedy": "clear_tree_fit.json", "rpd": "clear_tree_fit.rpd.json"}


def validate_file(path, mode, shapes):
    fit = json.loads(path.read_text())
    report = fit_coverage(fit, mode, shapes)
    require((report["schema"], report["fingerprint"], report["required_h"], report["required_layers"])
            == (META["fit_schema"], META["fit_fingerprint"], 90, 18), "unexpected fresh FIT coverage")
    return report


def warmup_receipt(text, shapes):
    lines = text.splitlines()
    error = next((line for line in lines if startup_error(line)), None)
    require(error is None, f"Target graph startup error: {error}")
    completed = [match for line in lines if (match := WARMUP_COMPLETE.match(line))]
    require(len(completed) == 1, "expected one TP0 Target verify graph warmup completion and no skip/error")
    complete = completed[0]
    geometry = [S_CAP.search(line) for line in lines if "tree slot-gather graph buffers:" in line]
    require(len(geometry) == 2 and all(geometry) and {m[1] for m in geometry} == {"0", "1"},
            "missing or duplicate per-rank Target S_cap geometry")
    cap, buckets = int(geometry[0][2]), json.loads(geometry[0][3])
    require((cap, buckets) == (int(geometry[1][2]), json.loads(geometry[1][3])),
            "Target ranks disagree on S_cap geometry")
    require(cap == max(base.BUCKETS) and buckets == list(base.BUCKETS),
            "Target S_cap buckets differ from the planned FIT geometry")
    verify_shapes = sorted((batch, ntpb) for batch, ntpb in shapes if ntpb > 1)
    expected_tree = len(verify_shapes) * len(buckets)
    require(expected_tree == META["target_expected_verify_graph_keys"], "unexpected Target verify graph geometry")
    baked, tree, elapsed_ms = int(complete[1]), int(complete[2]), float(complete[3])
    require(baked == 0 and tree == expected_tree and math.isfinite(elapsed_ms) and elapsed_ms > 0,
            f"unexpected Target graph warmup: baked={baked}, tree={tree} (expected {expected_tree}), elapsed_ms={elapsed_ms}")
    return dict(baked=baked, tree=tree, elapsed_ms=elapsed_ms, expected_tree=expected_tree,
                s_cap=cap, buckets=buckets, verify_shapes=verify_shapes)


class Driver(StagingDriver):
    def fit_file(self, role, mode):
        return f"{self._root(role)}/{FIT_NAMES[mode]}"

    def fits_clear(self, role, dest):
        script = ('shopt -s nullglob; files=("$1"/clear_tree_fit*.json "$1"/clear_tree_fit*.json.tmp); '
                  'printf "%s\\n" "${files[@]:-}"')
        result = self.container(role, "bash", "-c", script, "list-fits", self._root(role), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0 and result.stdout.strip() == "", f"{role} still has fit files")

    def coverage(self, mode, captures):
        root = self.cfg["draft"]["ROOT"]
        result = self.container("draft", "env", f"PYTHONPATH={root}/python", "python3", "-B",
                                f"{root}/{Path(__file__).resolve().relative_to(REPO)}", "check-file",
                                self.fit_file("draft", mode), mode, json.dumps(sorted(captures)))
        return json.loads(result.stdout)

    def fit_logs(self, mode):
        return {role: self.logpart(role, mode, FIT_LOG) for role in base.ROLES}

    def warmup_evidence(self, mode, out):
        text = self.logpart("target", mode, WARMUP_LOG)
        (out / "target-warmup.txt").write_text(text)
        return text

    def listed_fits(self, role):
        script = ('shopt -s nullglob; files=("$1"/clear_tree_fit*.json "$1"/clear_tree_fit*.json.tmp); '
                  'printf "%s\\n" "${files[@]:-}"')
        result = self.container(role, "bash", "-c", script, "list-fits", self._root(role), check=False)
        require(result.returncode == 0, f"{role} fit listing failed")
        return [line for line in result.stdout.splitlines() if line]

    def prepare_fits(self, mode, out):
        greedy = self.fit_file("draft", "greedy")
        for role in base.ROLES:
            found = self.listed_fits(role)
            (out / f"fits-before-{role}.txt").write_text("".join(f"{path}\n" for path in found))
            if mode == "greedy" or role == "target":
                require(found == [], f"{role} still has fit files before {mode}")
            else:
                require(found == [greedy], "RPD must start from the new Greedy fit only")

    def fit_gate(self, mode, out, owned):
        logs = self.fit_logs(mode)
        (out / "fit-gate.txt").write_text(logs["draft"] + logs["target"])
        draft = logs["draft"].splitlines()
        greedy, rpd = self.fit_file("draft", "greedy"), self.fit_file("draft", "rpd")
        active = greedy if mode == "greedy" else rpd
        require(sum(line.endswith(f"no fit file at {active}") for line in draft) == 1,
                "Draft did not record this mode's fit file as absent exactly once")
        if mode == "greedy":
            require(sum(line.endswith(f"no fit file at {rpd}") for line in draft) == 1,
                    "Draft did not record the RPD fit file as absent exactly once")
        else:
            require(sum(line.endswith(f"no fit file at {greedy}") for line in draft) == 0,
                    "RPD block lost the Greedy fit file")
            require(sum(line.endswith(f"stashed fit file {greedy} for the Target header check")
                        for line in draft) == 1,
                    "Draft did not keep the new Greedy fit for the header check")
        writes = [line for line in draft if "wrote fit file" in line]
        require(len(writes) == 1 and writes[0].endswith(f"wrote fit file {active} cells=90"),
                "expected exactly one write of this mode's fit with 90 H cells")
        require(sum(BIN_LOG in line for line in draft) == 1, "accept-bin log was not emitted once")
        ack = [line for line in draft if "target verifies with RPD" in line]
        if mode == "rpd":
            require(ack == [line for line in ack if line.endswith(
                f"target verifies with RPD (tau=0.4); W/K run online on fit file {rpd}")] and len(ack) == 1,
                    "wrong RPD mode, tau, or FIT file")
        else:
            require(not ack and "rpd_flat" not in logs["draft"] + logs["target"], "Greedy block negotiated RPD")
        require(logs["target"].count("[CLEAR] prefit started") == 1
                and re.findall(r"prefit driver finished state=(\w+)", logs["target"]) == ["ready"],
                "expected one successful Target prefit driver")
        states = self.fit_states(logs["target"])
        require(not any(item.get("state") in TERMINAL_BAD for item in states.values()),
                "Target entered a terminal non-ready FIT state")

        name = FIT_NAMES[mode]
        local = out / name
        self.copyout("draft", active, local)
        digest = base.sha_bytes(local)
        live = self.container("draft", "sha256sum", active).stdout.split()
        require(live and live[0] == digest, "copied fit bytes differ from the Draft file")
        (out / f"{name}.sha256").write_text(f"{digest}  {name}\n")
        fit = json.loads(local.read_text())
        for rank in ("0", "1"):
            record = states.get(rank, {})
            require((record.get("state"), record.get("reason"), record.get("run")) ==
                    ("ready", "prefit", fit["run"]) and record.get("session"),
                    f"Target TP{rank} did not report ready/prefit for this generation")
        session = states["0"]["session"]
        require(states["1"]["session"] == session, "Target ranks disagree on the FIT session")

        warmup = self.warmup_evidence(mode, out)
        captures = {}
        for role in base.ROLES:
            self.assert_owner(role, owned[role])
            require(self.ready_http(role), f"{role} HTTP not 200 at FIT gate")
            text = self.logpart(role, mode, "Capturing: bs=")
            (out / f"{role}-captures.txt").write_text(text)
            captures[role] = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            require({a for a, _ in captures[role]} == set(base.BATCHES), f"{role} capture batches differ")
        target_shapes = {(a, n) for a in base.BATCHES for n in (1, 3, 5, 9, 17, 33, 65)}
        draft_shapes = target_shapes | {(a, n) for a in base.BATCHES for n in base.TIERS}
        require(target_shapes <= captures["target"] and draft_shapes - {(4, 65)} <= captures["draft"]
                and (4, 65) not in captures["draft"], "missing or over-capacity graph shapes")
        base.write_json(out / "target-warmup.json", warmup_receipt(warmup, captures["target"]))
        report = self.coverage(mode, captures["draft"])
        base.write_json(out / "fit-coverage.json", dict(
            report, session=session, sha256=digest, reused=False, verify_mode=mode,
            draft_health=200, target_health=200, draft_captures=len(captures["draft"]),
            target_captures=len(captures["target"]), draft_capacity_skip=[4, 65]))
        return session

    def log_sizes(self, mode):
        return {role: int(self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout)
                for role in base.ROLES}

    def client(self, mode, trial, ordinal):
        number, dataset, concurrency = (trial[key] for key in ("trial", "dataset", "concurrency"))
        out = RAW / number
        out.mkdir()
        dest = f"{self.work}/{number}"
        self.container("target", "mkdir", dest)
        before = self.log_sizes(mode)
        data, images = self.datasets[dataset]
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}", f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh", number, dataset,
                str(concurrency), data, images, dest]
        print(f"formal {number} {mode} {dataset} concurrency={concurrency} started", flush=True)
        result = self.container("target", "bash", "-c", f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1",
                                capture=False, check=False)
        (out / "exit-code.txt").write_text(f"{result.returncode}\n")
        self.copyout("target", dest, RAW)
        time.sleep(3)
        base.write_json(out / "log-boundaries.json", {"before": before, "after": self.log_sizes(mode)})
        paths = list(out.glob("client.*.jsonl"))
        require(result.returncode == 0 and len(paths) == 1, f"formal {number} failed or JSONL missing")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
        require(len(rows) == META["max_items"] and all(not row.get("error") for row in rows), f"formal {number}: not 100/100")
        require(all(row.get("spec_fallback_ct") == 0 for row in rows), f"formal {number}: fallback or missing counter")
        require(paths[0].with_suffix(".csv").stat().st_size and paths[0].with_suffix(".run.json").stat().st_size,
                f"formal {number}: missing CSV or manifest")
        flush = self.logpart("target", mode, "Cache flushed successfully|POST /flush_cache")
        (out / "target-flush.txt").write_text(flush)
        require(re.findall(r'"POST /flush_cache HTTP/\S+" (\d+)', flush) == ["200"] * ordinal and
                all(len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) == ordinal for rank in (0, 1)),
                f"formal {number}: flush not confirmed by HTTP 200 and both ranks")
        print(f"formal {number} complete (100/100, no fallback, flush confirmed)", flush=True)

    def confirm_fit(self, mode, out):
        name = FIT_NAMES[mode]
        local = out / name
        live = self.container("draft", "sha256sum", self.fit_file("draft", mode)).stdout.split()
        require(live and live[0] == base.sha_bytes(local), f"{mode} fit file changed after the gate")
        if mode == "rpd":
            kept = self.container("draft", "sha256sum", self.fit_file("draft", "greedy")).stdout.split()
            require(kept and kept[0] == base.sha_bytes(RAW / "greedy" / FIT_NAMES["greedy"]),
                    "RPD rewrote the Greedy fit")
        draft = self.fit_logs(mode)["draft"]
        require(draft.count(BIN_LOG) == 1 and draft.count("wrote fit file") == 1,
                "accept-bin log or fit write count changed during the block")

    def block(self, mode):
        self.verify_synced()
        trials = [row for row in META["trials"] if row["mode"] == mode]
        require(len(trials) == 4 and not any((RAW / trial["trial"]).exists() for trial in trials),
                "bad matrix or existing trial output")
        if mode == "rpd":
            require((RAW / "greedy" / "block-complete.txt").is_file(),
                    "Greedy must complete and clean up before RPD")
        out = RAW / mode
        out.mkdir()
        owned, attempted, errors = {}, set(), []
        failed = False
        try:
            self.prepare_fits(mode, out)
            for role in base.ROLES:
                self.precheck(role, out / f"before-parse-{role}.txt")
                self.validate_argv(role, mode, out / f"parse-{role}.txt")
            for role in base.ROLES:
                self.start(role, mode, out, attempted, owned)
                self.wait_ready(role, mode, owned)
                print(f"{mode} {role} HTTP ready", flush=True)
            session = self.fit_gate(mode, out, owned)
            print(f"{mode} fresh prefit, graph capture, and Target warmup gate passed", flush=True)
            for ordinal, trial in enumerate(trials, 1):
                for role in base.ROLES:
                    self.assert_owner(role, owned[role])
                self.client(mode, trial, ordinal)
            require(self.fit_states(self.fit_logs(mode)["target"])["0"]["session"] == session,
                    "FIT session changed after launch")
        except BaseException:
            failed = True
            raise
        finally:
            for role in reversed(base.ROLES):
                if role not in attempted:
                    continue
                try:
                    if role not in owned:
                        owned[role] = self.discover_owner(role, mode)
                        base.write_json(out / f"{role}-identity.json", owned[role])
                    self.stop(role, owned[role], out)
                except Exception as exc:
                    errors.append(f"{role} stop: {exc}")
            for role in reversed(base.ROLES):
                if role in attempted:
                    try:
                        self.copyout(role, f"{self.work}/{mode}/{role}.log", out / f"{role}.log")
                    except Exception as exc:
                        errors.append(f"{role} log copy: {exc}")
                try:
                    self.precheck(role, out / f"postcheck-{role}.txt")
                except Exception as exc:
                    errors.append(f"{role} postcheck: {exc}")
            if "target" in attempted and not (out / "target-warmup.txt").exists():
                try:
                    self.warmup_evidence(mode, out)
                except Exception as exc:
                    errors.append(f"Target warmup log: {exc}")
            try:
                self.confirm_fit(mode, out)
            except Exception as exc:
                errors.append(f"FIT preservation: {exc}")
            if errors:
                (out / "cleanup-errors.txt").write_text("\n".join(errors) + "\n")
                print("\n".join(errors), file=sys.stderr, flush=True)
                require(failed, "cleanup evidence incomplete")
        (out / "block-complete.txt").write_text(
            "four formal trials completed; owned sessions stopped and postchecks matched\n")
        print(f"{mode} cleaned up: ports, devices, and tunnel identities match", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check-file", "setup", "sync", *MODES, "restore"))
    parser.add_argument("parameters", nargs="*")
    args = parser.parse_args()
    if args.step == "check-file":
        path, mode, shapes = args.parameters
        print(json.dumps(validate_file(Path(path), mode, set(map(tuple, json.loads(shapes))))))
        return 0
    if args.parameters:
        parser.error("unexpected parameters")
    for sig in (base.signal.SIGTERM, base.signal.SIGINT):
        base.signal.signal(sig, base.interrupted)
    try:
        driver = Driver()
        if args.step == "setup":
            driver.setup()
        elif args.step == "sync":
            driver.sync()
            driver.verify_synced()
        elif args.step == "restore":
            driver.restore_shared()
        else:
            driver.block(args.step)
    except (RuntimeError, OSError, ValueError, KeyError, KeyboardInterrupt, subprocess.SubprocessError) as exc:
        failure = f"ClearTree {args.step}: {exc}"
        print(failure, file=sys.stderr, flush=True)
        try:
            guard_output()
            dest = RAW / args.step if args.step in MODES else SYNC
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"{args.step}-failure.txt").open("x") as stream:
                stream.write(failure + "\n")
        except (OSError, RuntimeError) as exc:
            print(f"could not write failure receipt: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
