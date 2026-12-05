#!/usr/bin/env python3
"""Run one fresh-prefit Greedy block per model pair."""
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
           r"target verifies with RPD|prefit started|prefit driver finished state=|CLEAR fit_state|rpd_flat|ablation switches")
BIN_LOG = "[CLEAR] accept ratio binned by tree mass, width 1.5"
ABLATION = ("[CLEAR] ablation switches frozen=False init=flat stop=joint "
            "group=whole_batch rho=1.0 depth=online")
TERMINAL_BAD = {"failed", "disabled", "legacy", "breaker"}
MODELS = ("vl", "qwen3", "qwen25")
BLOCK_TRIALS = {"vl": 12, "qwen3": 8, "qwen25": 8}
FIT_NAMES = {"greedy": "clear_tree_fit.json", "rpd": "clear_tree_fit.rpd.json"}


def validate_file(path, mode, shapes):
    fit = json.loads(path.read_text())
    report = fit_coverage(fit, mode, shapes)
    require((report["schema"], report["fingerprint"], report["required_h"])
            == (META["fit_schema"], META["fit_fingerprint"], 90)
            and report["required_layers"] > 0, "unexpected fresh FIT coverage")
    return report


UNTAGGED_COMPLETE = re.compile(
    r"^(?:\[[^\]]*\] )?\[SR CudaGraph\] Target verify graph warmup complete\. "
    r"baked=(\d+) tree=(\d+) elapsed_ms=(\d+(?:\.\d+)?)$")
UNTAGGED_CAP = re.compile(r"tree slot-gather graph buffers:.*\bs_cap=(\d+) buckets=(\[[^\]]*\])")


def warmup_receipt(text, shapes, ranks):
    lines = text.splitlines()
    single = ranks == ("0",)
    if single:
        error = next((line for line in lines if startup_error(line) and not UNTAGGED_COMPLETE.match(line)), None)
        completed = [match for line in lines if (match := UNTAGGED_COMPLETE.match(line))]
        geometry = [match for line in lines if (match := UNTAGGED_CAP.search(line))]
        cap_at, buckets_at = 1, 2
    else:
        error = next((line for line in lines if startup_error(line)), None)
        completed = [match for line in lines if (match := WARMUP_COMPLETE.match(line))]
        geometry = [match for line in lines if (match := S_CAP.search(line))]
        require(len(geometry) == len(ranks) and {match[1] for match in geometry} == set(ranks),
                "missing or duplicate per-rank Target S_cap geometry")
        cap_at, buckets_at = 2, 3
    require(error is None, f"Target graph startup error: {error}")
    require(len(completed) == 1, "expected one Target verify graph warmup completion and no skip/error")
    require(len(geometry) == len(ranks), "missing or duplicate Target S_cap geometry")
    complete = completed[0]
    parsed = [(int(match[cap_at]), json.loads(match[buckets_at])) for match in geometry]
    cap, buckets = parsed[0]
    require(all(item == (cap, buckets) for item in parsed), "Target ranks disagree on S_cap geometry")
    require(cap == max(base.BUCKETS) and buckets == list(base.BUCKETS),
            "Target S_cap buckets differ from the planned FIT geometry")
    verify_shapes = sorted((batch, ntpb) for batch, ntpb in shapes if ntpb > 1)
    expected_tree = len(verify_shapes) * len(buckets)
    baked, tree, elapsed_ms = int(complete[1]), int(complete[2]), float(complete[3])
    require(baked == 0 and tree == expected_tree and math.isfinite(elapsed_ms) and elapsed_ms > 0,
            f"unexpected Target graph warmup: baked={baked}, tree={tree} (expected {expected_tree}), elapsed_ms={elapsed_ms}")
    return dict(baked=baked, tree=tree, elapsed_ms=elapsed_ms, expected_tree=expected_tree,
                s_cap=cap, buckets=buckets, verify_shapes=verify_shapes)


class Driver(StagingDriver):
    def apply_model(self, model_id):
        model = next(item for item in META["models"] if item["id"] == model_id)
        self.model = model
        self.ranks = tuple(str(rank) for rank in range(int(model["tp"])))
        self.cfg["draft"]["MODEL"] = model["draft_model"]
        self.cfg["draft"]["DEVICE"] = "0"
        self.cfg["draft"]["MM"] = model["draft_mm"]
        self.cfg["draft"]["TP"] = "1"
        self.cfg["target"]["MODEL"] = model["target_model"]
        self.cfg["target"]["DEVICE"] = model["target_device"]
        self.cfg["target"]["TP"] = str(model["tp"])
        self.cfg["target"]["MM"] = "ascend_attn"

    def fit_states(self, text):
        states = super().fit_states(text)
        if states or getattr(self, "ranks", ()) != ("0",):
            return states
        found = {}
        for line in text.splitlines():
            prefix, sep, payload = line.partition("[CLEAR fit_state]")
            if not sep or re.search(r"\bTP\d+\]", prefix):
                continue
            found["0"] = json.JSONDecoder().raw_decode(payload.lstrip())[0]
        return found

    def start(self, role, mode, out, attempted, owned):
        self.precheck(role, out / "precheck-{role}.txt".format(role=role))
        work = f"{self.work}/{mode}"
        self.container(role, "mkdir", "-p", work)
        command = shlex.join(self.launch_argv(role, mode, "serve"))
        shell = ('read -r stat < "/proc/$$/stat" && fields=${stat##*) } && '
                 'read -r -a proc <<< "$fields" && '
                 f'printf "%s %s\\n" "$$" "${{proc[19]}}" > {shlex.quote(work + "/leader.pid")} && '
                 f'exec {command} > {shlex.quote(work + "/" + role + ".log")} 2>&1')
        attempted.add(role)
        self.docker(role, "exec", "-d", self.cfg[role]["CONTAINER"], "setsid", "--wait", "bash", "-c", shell)
        owned[role] = self.discover_owner(role, mode)
        base.write_json(out / f"{role}-identity.json", owned[role])
        print(f"{mode} {role} launched; own host pid {owned[role]['pid']}", flush=True)

    def launch_argv(self, role, mode, action):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()), "bash",
                f"{self.work}/server.sh", role, mode, action]

    def validate_argv(self, role, mode, dest):
        result = self.container(role, *self.launch_argv(role, mode, "parse"), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0, f"{role} server settings parser failed")
        mm = self.cfg[role]["MM"] or "None"
        tiers = ",".join(str(n) for n in base.TIERS)
        expected = dict(role=role, capacity="64" if role == "draft" else "65",
                        widths=tiers, ks=tiers, depth="10", steps="10", cuda_graph_bs="1,2,4",
                        page="1" if role == "draft" else "128",
                        attention_backend="triton" if role == "draft" else "ascend",
                        mm_attention_backend=mm)
        require(set(f"{key} {value}" for key, value in expected.items()) <= set(result.stdout.splitlines()),
                f"{role} resolved settings differ from the fixed matrix")

    def wait_ready(self, role, mode, owned):
        last_progress = None
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            for peer, owner in owned.items():
                self.assert_owner(peer, owner)
            if role == "draft":
                if self.ready_http(role):
                    return
            else:
                text = self.logpart(role, mode, "prefit driver finished state=|CLEAR fit_state")
                if re.search(r"prefit driver finished state=(?!ready\b)\S+", text):
                    raise RuntimeError("Target prefit driver did not finish ready")
                states = self.fit_states(text)
                if any(item.get("state") in ("failed", "disabled", "legacy", "breaker") for item in states.values()):
                    raise RuntimeError("Target entered a terminal non-ready FIT state")
                ready = all(states.get(rank, {}).get("state") == "ready" for rank in self.ranks)
                if "prefit driver finished state=ready" in text and ready and self.ready_http(role):
                    return
            size = self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout.strip()
            if size != last_progress:
                print(f"{mode} {role} startup log {size} bytes", flush=True)
                last_progress = size
            time.sleep(20)
        raise RuntimeError(f"{role} readiness deadline exceeded")

    def fit_file(self, role, mode):
        name = FIT_NAMES["rpd"] if mode == "rpd" else FIT_NAMES["greedy"]
        return f"{self._root(role)}/{name}"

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
        for role in base.ROLES:
            found = self.listed_fits(role)
            (out / f"fits-before-{role}.txt").write_text("".join(f"{path}\n" for path in found))
            require(found == [], f"{role} still has fit files before {mode}")

    def fit_gate(self, mode, out, owned):
        logs = self.fit_logs(mode)
        (out / "fit-gate.txt").write_text(logs["draft"] + logs["target"])
        draft = logs["draft"].splitlines()
        active, rpd = self.fit_file("draft", "greedy"), self.fit_file("draft", "rpd")
        require(sum(line.endswith(f"no fit file at {active}") for line in draft) == 1,
                "Draft did not record the Greedy fit file as absent exactly once")
        require(sum(line.endswith(f"no fit file at {rpd}") for line in draft) == 1,
                "Draft did not record the RPD fit file as absent exactly once")
        writes = [line for line in draft if "wrote fit file" in line]
        require(len(writes) == 1 and writes[0].endswith(f"wrote fit file {active} cells=90"),
                "expected exactly one write of the Greedy fit with 90 H cells")
        require(sum(BIN_LOG in line for line in draft) == 1, "accept-bin log was not emitted once")
        require(sum(ABLATION in line for line in draft) == 1,
                "whole-batch ablation switch line missing or repeated")
        require(not any("group=select" in line or "GROW_WHOLE_BATCH was removed" in line
                        for line in draft),
                "group select is enabled or the removed whole-batch switch was set")
        ack = [line for line in draft if "target verifies with RPD" in line]
        require(not ack and "rpd_flat" not in logs["draft"] + logs["target"], "Greedy block negotiated RPD")
        require(logs["target"].count("[CLEAR] prefit started") == 1
                and re.findall(r"prefit driver finished state=(\w+)", logs["target"]) == ["ready"],
                "expected one successful Target prefit driver")
        states = self.fit_states(logs["target"])
        require(not any(item.get("state") in TERMINAL_BAD for item in states.values()),
                "Target entered a terminal non-ready FIT state")

        name = FIT_NAMES["greedy"]
        local = out / name
        self.copyout("draft", active, local)
        digest = base.sha_bytes(local)
        live = self.container("draft", "sha256sum", active).stdout.split()
        require(live and live[0] == digest, "copied fit bytes differ from the Draft file")
        (out / f"{name}.sha256").write_text(f"{digest}  {name}\n")
        fit = json.loads(local.read_text())
        for rank in self.ranks:
            record = states.get(rank, {})
            require((record.get("state"), record.get("reason"), record.get("run")) ==
                    ("ready", "prefit", fit["run"]) and record.get("session"),
                    f"Target TP{rank} did not report ready/prefit for this generation")
        session = states["0"]["session"]
        require(all(states[rank]["session"] == session for rank in self.ranks),
                "Target ranks disagree on the FIT session")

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
        base.write_json(out / "target-warmup.json", warmup_receipt(warmup, captures["target"], self.ranks))
        report = self.coverage(mode, captures["draft"])
        base.write_json(out / "fit-coverage.json", dict(
            report, session=session, sha256=digest, reused=False, verify_mode="greedy",
            draft_health=200, target_health=200, draft_captures=len(captures["draft"]),
            target_captures=len(captures["target"]), draft_capacity_skip=[4, 65]))
        return session

    def log_sizes(self, mode):
        return {role: int(self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout)
                for role in base.ROLES}

    def client(self, mode, trial, ordinal):
        number, dataset, concurrency = (trial[key] for key in ("trial", "dataset", "concurrency"))
        items = int(trial["items"])
        out = RAW / number
        out.mkdir()
        dest = f"{self.work}/{number}"
        self.container("target", "bash", "-c",
                       'mkdir -p -- "$1" && rm -f -- "$1"/client.* "$1"/client.stdout',
                       "trial-dir", dest)
        before = self.log_sizes(mode)
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}", f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh", number, dataset,
                str(concurrency), str(items), dest]
        print(f"formal {number} {mode} {dataset} concurrency={concurrency} started", flush=True)
        result = self.container("target", "bash", "-c", f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1",
                                capture=False, check=False)
        (out / "exit-code.txt").write_text(f"{result.returncode}\n")
        pull = f"{self.work}/pull-{number}"
        self.host("target", ["rm", "-rf", pull], label=f"clear {number} pull directory")
        self.host("target", ["mkdir", "-p", pull], label=f"{number} pull directory")
        self.docker("target", "cp", f"{self.cfg['target']['CONTAINER']}:{dest}/.", pull)
        local_pull = out.parent / f"pull-{number}"
        self.run(["scp", "-r", *self.ssh, f"{self.remote}:{pull}", str(out.parent)],
                 label="trial artifact copy", capture=False)
        for item in local_pull.iterdir():
            item.rename(out / item.name)
        local_pull.rmdir()
        time.sleep(3)
        base.write_json(out / "log-boundaries.json", {"before": before, "after": self.log_sizes(mode)})
        paths = list(out.glob("client.*.jsonl"))
        require(result.returncode == 0 and len(paths) == 1, f"formal {number} failed or JSONL missing")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
        require(len(rows) == items and all(not row.get("error") for row in rows),
                f"formal {number}: not {items}/{items}")
        require(all(row.get("spec_fallback_ct") == 0 for row in rows), f"formal {number}: fallback or missing counter")
        require(paths[0].with_suffix(".csv").stat().st_size and paths[0].with_suffix(".run.json").stat().st_size,
                f"formal {number}: missing CSV or manifest")
        flush = self.logpart("target", mode, "Cache flushed successfully|POST /flush_cache")
        (out / "target-flush.txt").write_text(flush)
        http_ok = re.findall(r'"POST /flush_cache HTTP/\S+" (\d+)', flush)
        if self.ranks == ("0",):
            rank_ok = len(re.findall(r"Cache flushed successfully", flush)) == ordinal
        else:
            rank_ok = all(len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) == ordinal
                          for rank in self.ranks)
        require(http_ok == ["200"] * ordinal and rank_ok,
                f"formal {number}: flush not confirmed by HTTP 200 and every Target rank")
        print(f"formal {number} complete ({items}/{items}, no fallback, flush confirmed)", flush=True)

    def confirm_fit(self, mode, out):
        name = FIT_NAMES["greedy"]
        local = out / name
        live = self.container("draft", "sha256sum", self.fit_file("draft", "greedy")).stdout.split()
        require(live and live[0] == base.sha_bytes(local), f"{mode} fit file changed after the gate")
        draft = self.fit_logs(mode)["draft"]
        require(draft.count(BIN_LOG) == 1 and draft.count("wrote fit file") == 1,
                "accept-bin log or fit write count changed during the block")
        require(draft.count(ABLATION) == 1 and "group=select" not in draft,
                "whole-batch switch line changed during the block")

    def retire_fit(self, mode):
        saved = RAW / mode / FIT_NAMES["greedy"]
        digest = base.sha_bytes(saved)
        script = (
            'set -euo pipefail; path=$1; digest=$2; required=$3; '
            'if [[ -e $path || -L $path ]]; then got=$(sha256sum -- "$path" | cut -d\" \" -f1); '
            'test "$got" = "$digest"; rm -f -- "$path"; '
            'elif [[ $required == required ]]; then exit 1; fi; '
            '[[ ! -e $path && ! -L $path ]]'
        )
        for role in base.ROLES:
            path = self.fit_file(role, "greedy")
            required = "required" if role == "draft" else "optional"
            result = self.container(role, "bash", "-c", script, "retire-fit", path, digest, required, check=False)
            require(result.returncode == 0, f"{role} fit was not removed after {mode}")

    def block(self, mode):
        self.apply_model(mode)
        self.verify_synced()
        trials = [row for row in META["trials"] if row["model"] == mode]
        require(len(trials) == BLOCK_TRIALS[mode]
                and not any((RAW / trial["trial"]).exists() for trial in trials),
                "bad matrix or existing trial output")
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
        self.retire_fit(mode)
        (out / "block-complete.txt").write_text(
            f"{len(trials)} formal trials completed; owned sessions stopped and the fit file was moved out\n")
        print(f"{mode} cleaned up: ports, devices, and tunnel identities match", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check-file", "setup", "sync", *MODELS, "restore"))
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
            dest = RAW / args.step if args.step in MODELS else SYNC
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"{args.step}-failure.txt").open("x") as stream:
                stream.write(failure + "\n")
        except (OSError, RuntimeError) as exc:
            print(f"could not write failure receipt: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
