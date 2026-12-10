#!/usr/bin/env python3
"""Fixed depth 5 with and without bonus prediction. One Target, a cold Draft per cell."""
import argparse
import csv
import json
import math
import re
import shlex
import subprocess
import sys
import time

from staging import META, RAW, SYNC, StagingDriver, base, require
from supervisor_base import TOOLS, guard_output
from table_metrics import load_jsonl, measure
from warmup_logs import WARMUP_COMPLETE, WARMUP_LOG, startup_error

DRAFT_READY = "Draft scheduler ready width=8 max_depth=8 tau=0.5"
SWITCH = "[CLEAR] ablation switches frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=5"
WIDTHS = "2,4,8,16,32,64"
LOOKAHEAD_FAIL = ("group lookahead fell back", "batch tree expand failed")


def trials():
    return [META["smoke"], *META["trials"]]


class Driver(StagingDriver):
    def __init__(self):
        super().__init__()
        self.model = META["models"][0]
        self.cfg["draft"]["MODEL"] = self.model["draft_model"]
        self.cfg["draft"]["DEVICE"] = "0"
        self.cfg["draft"]["MM"] = self.model["draft_mm"]
        self.cfg["draft"]["TP"] = "1"
        self.cfg["target"]["MODEL"] = self.model["target_model"]
        self.cfg["target"]["DEVICE"] = self.model["target_device"]
        self.cfg["target"]["TP"] = str(self.model["tp"])
        self.cfg["target"]["MM"] = "ascend_attn"
        self.owned = {}
        self.attempted = set()
        self.draft_mode = None
        self.target_mode = None
        self.fit_snapshot = None

    def fit_file(self, role, name="clear_tree_fit.json"):
        return f"{self._root(role)}/{name}"

    def launch_argv(self, role, bonus, lock, action):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()), "bash",
                f"{self.work}/server.sh", role, str(int(bonus)), str(int(lock)), action]

    def validate_argv(self, role, bonus, lock, dest):
        result = self.container(role, *self.launch_argv(role, bonus, lock, "parse"), check=False)
        dest.write_text(result.stdout or "")
        require(result.returncode == 0, f"{role} server settings parser failed")
        mm = self.cfg[role]["MM"] or "None"
        expected = dict(role=role, capacity="64" if role == "draft" else "65",
                        widths=WIDTHS, ks=WIDTHS, depth="8", steps="8",
                        cuda_graph_bs="1,2,4", page="1" if role == "draft" else "128",
                        attention_backend="triton" if role == "draft" else "ascend",
                        mm_attention_backend=mm)
        require(set(f"{key} {value}" for key, value in expected.items()) <= set(result.stdout.splitlines()),
                f"{role} resolved settings differ from the fixed matrix")

    def start(self, role, mode, bonus, lock, out):
        last = None
        for _ in range(12):
            try:
                self.precheck(role, out / f"precheck-{role}.txt")
                break
            except RuntimeError as exc:
                last = exc
                time.sleep(5)
        else:
            raise last
        if role == "draft":
            self.draft_mode = mode
        else:
            self.target_mode = mode
        work = f"{self.work}/{mode}"
        self.container(role, "mkdir", "-p", work)
        command = shlex.join(self.launch_argv(role, bonus, lock, "serve"))
        shell = ('read -r stat < "/proc/$$/stat" && fields=${stat##*) } && '
                 'read -r -a proc <<< "$fields" && '
                 f'printf "%s %s\\n" "$$" "${{proc[19]}}" > {shlex.quote(work + "/leader.pid")} && '
                 f'exec {command} > {shlex.quote(work + "/" + role + ".log")} 2>&1')
        self.attempted.add(role)
        self.docker(role, "exec", "-d", self.cfg[role]["CONTAINER"], "setsid", "--wait", "bash", "-c", shell)
        self.owned[role] = self.discover_owner(role, mode)
        base.write_json(out / f"{role}-identity.json", self.owned[role])
        print(f"{mode} {role} launched; own host pid {self.owned[role]['pid']}", flush=True)

    def log_size(self, role, mode):
        return int(self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout)

    def log_from(self, role, mode, offset):
        script = 'tail -c +$(( $1 + 1 )) -- "$2"'
        return self.container(role, "bash", "-c", script, "log-from", str(offset),
                              f"{self.work}/{mode}/{role}.log").stdout

    def wait_until(self, role, mode, label, ready, seconds):
        last = None
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.assert_owner(role, self.owned[role])
            if ready():
                return
            size = self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout.strip()
            if size != last:
                print(f"{mode} {label} log {size} bytes", flush=True)
                last = size
            time.sleep(20)
        raise RuntimeError(f"{label} readiness deadline exceeded")

    def fit_states(self, text):
        found = {}
        for line in text.splitlines():
            prefix, sep, payload = line.partition("[CLEAR fit_state]")
            if not sep:
                continue
            rank = re.search(r"\bTP(\d+)\]", prefix)
            key = rank.group(1) if rank else "0"
            found[key] = json.JSONDecoder().raw_decode(payload.lstrip())[0]
        return found

    def draft_text(self, mode):
        return self.logpart("draft", mode,
                            "Draft scheduler ready|ablation switches|no fit file|stashed fit file|"
                            "wrote fit file|prefit started|spec_shape_mismatch|lookahead fell back|"
                            "batch tree expand failed")

    def wait_draft(self, mode):
        def ready():
            text = self.draft_text(mode)
            if "spec_shape_mismatch" in text or "prefit started" in text or "wrote fit file" in text:
                raise RuntimeError(f"{mode} draft speculation stopped, prefitted, or wrote a fit")
            if "stashed fit file" in text:
                raise RuntimeError(f"{mode} draft loaded a fit file")
            if any(needle in text for needle in LOOKAHEAD_FAIL):
                raise RuntimeError(f"{mode} lookahead fell back or a batch tree expand failed")
            switches = [line for line in text.splitlines() if "ablation switches" in line]
            if any(SWITCH not in line for line in switches):
                raise RuntimeError(f"{mode} draft ablation switch line differs")
            absent = sum(line.rstrip().endswith("no fit file at " + self.fit_file("draft"))
                         for line in text.splitlines())
            return (self.ready_http("draft") and DRAFT_READY in text and bool(switches)
                    and absent == 1)

        self.wait_until("draft", mode, "draft", ready, 7200)

    def wait_target(self, out, first):
        def ready():
            self.assert_owner("draft", self.owned["draft"])
            text = self.logpart("target", self.target_mode,
                                "CLEAR fit_state|prefit started|wrote fit file|Capturing: bs=|"
                                + WARMUP_LOG + "|spec_shape_mismatch")
            draft = self.draft_text(self.draft_mode)
            if "prefit started" in text or "wrote fit file" in text or "prefit started" in draft:
                raise RuntimeError("launch started a prefit or wrote a fit")
            if "spec_shape_mismatch" in text or "spec_shape_mismatch" in draft:
                raise RuntimeError("spec shape mismatch")
            if any(needle in text or needle in draft for needle in LOOKAHEAD_FAIL):
                raise RuntimeError("lookahead fell back or a batch tree expand failed")
            if startup_error_line(text):
                raise RuntimeError("Target graph startup error")
            states = self.fit_states(text)
            off = all(states.get(rank, {}).get("state") == "failed"
                      and states.get(rank, {}).get("reason") == "auto_prefit_off" for rank in ("0", "1"))
            if not first:
                return off and self.ready_http("target")
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            warmed = len([line for line in text.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            if off and warmed and {1, 2, 4} <= {batch for batch, _ in captures} and self.ready_http("target"):
                receipt = warmup_receipt(text, captures)
                (out / "target-warmup.txt").write_text(text)
                base.write_json(out / "target-warmup.json", receipt)
                base.write_json(out / "target-captures.json", sorted(captures))
                return True
            return False

        self.wait_until("target", self.target_mode, "target", ready, 7200)

    def snapshot_fits(self):
        found = {}
        for role in base.ROLES:
            found[role] = self._fits(role)
        return found

    def assert_fits(self):
        current = self.snapshot_fits()
        require(current == self.fit_snapshot, "fit file bytes or metadata changed")

    def stop_role(self, role, out):
        if role not in self.owned:
            return
        self.stop(role, self.owned[role], out)
        self.owned.pop(role, None)

    def client(self, row):
        number = row["trial"]
        out = RAW / number
        out.mkdir(exist_ok=True)
        dest = f"{self.work}/{number}"
        self.container("target", "bash", "-c",
                       'mkdir -p -- "$1" && rm -f -- "$1"/client.* "$1"/client.stdout',
                       "trial-dir", dest)
        before = self.log_size("target", self.target_mode)
        kind = "smoke" if row["phase"] == "smoke" else "official"
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}",
                f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh",
                number, kind, str(row["concurrency"]), str(row["items"]),
                str(row["max_new_tokens"]), dest]
        print(f"trial {number} {row['label']} concurrency={row['concurrency']} started", flush=True)
        result = self.container("target", "bash", "-c",
                                f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1",
                                capture=False, check=False)
        (out / "exit-code.txt").write_text(f"{result.returncode}\n")
        pull = f"{self.work}/pull-{number}"
        self.host("target", ["rm", "-rf", pull], label=f"clear {number} pull directory")
        self.host("target", ["mkdir", "-p", pull], label=f"{number} pull directory")
        self.docker("target", "cp", f"{self.cfg['target']['CONTAINER']}:{dest}/.", pull)
        local_pull = out.parent / f"pull-{number}"
        if local_pull.exists():
            subprocess.run(["rm", "-rf", str(local_pull)], check=True)
        self.run(["scp", "-r", *self.ssh, f"{self.remote}:{pull}", str(out.parent)],
                 label="trial artifact copy", capture=False)
        for item in local_pull.iterdir():
            item.rename(out / item.name)
        local_pull.rmdir()
        self.copyout("draft", f"{self.work}/{number}/draft.log", out / "draft.log")
        flush = self.log_from("target", self.target_mode, before)
        (out / "target-flush.txt").write_text(flush)
        paths = list(out.glob("client.*.jsonl"))
        require(result.returncode == 0 and len(paths) == 1, f"trial {number} failed or JSONL missing")
        rows = load_jsonl(paths[0])
        require(len(rows) == int(row["items"]) and all(not item.get("error") for item in rows),
                f"trial {number}: not {row['items']}/{row['items']}")
        require(all(item.get("spec_fallback_ct") == 0 for item in rows), f"trial {number}: client fallback")
        accepted = sum(int(item.get("spec_accept_token_num") or 0) for item in rows)
        if row["phase"] == "smoke":
            require(accepted > 0, "smoke accepted no draft tokens")
        http_ok = re.findall(r'"POST /flush_cache(?:\\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        ranks = [len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) for rank in ("0", "1")]
        require(http_ok == ["200"] and ranks == [1, 1], f"trial {number}: flush not confirmed")
        seen_flush = False
        timed_prefill = None
        for line in flush.splitlines():
            if "POST /flush_cache" in line and " 200 " in line:
                seen_flush = True
                continue
            if seen_flush and "Prefill batch" in line:
                timed_prefill = line
                break
        require(timed_prefill is not None and "#cached-token: 0" in timed_prefill,
                f"trial {number}: timed prefill reused cache")
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        counted = measure(out.joinpath("draft.log").read_text(encoding="utf-8", errors="replace"), rows, row)
        metrics.update(trial=number, bonus=row["bonus"], lock_k=row["lock_k"], label=row["label"],
                       phase=row["phase"], concurrency=int(row["concurrency"]),
                       items=int(row["items"]), repeat=row.get("repeat"), **counted)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} complete decode_tok_s={metrics.get('decode_tok_s')} "
              f"output_tok_s={metrics.get('output_tok_s')} measured_rounds={counted['measured_rounds']} "
              f"post_work_ms={counted['post_work_ms']}", flush=True)
        return metrics

    def one_cell(self, row, target_started):
        number = row["trial"]
        out = RAW / number
        out.mkdir(exist_ok=True)
        if "draft" in self.owned:
            self.stop_role("draft", out)
        self.validate_argv("draft", row["bonus"], row["lock_k"], out / "parse-draft.txt")
        self.start("draft", number, row["bonus"], row["lock_k"], out)
        self.wait_draft(number)
        if not target_started:
            self.validate_argv("target", row["bonus"], row["lock_k"], out / "parse-target.txt")
            self.start("target", number, row["bonus"], row["lock_k"], out)
            self.wait_target(out, True)
        else:
            self.assert_owner("target", self.owned["target"])
            self.wait_target(out, False)
        self.assert_fits()
        metrics = self.client(row)
        self.assert_fits()
        self.stop_role("draft", out)
        return metrics

    def restore_fits(self):
        for role in base.ROLES:
            receipt = SYNC / f"prior-fits-{role}.txt"
            if not receipt.is_file():
                continue
            local = SYNC / "prior-fits" / role
            for line in receipt.read_text().splitlines():
                digest, name = line.split(maxsplit=1)
                if digest == "ABSENT":
                    continue
                src = local / name
                require(src.is_file() and base.sha_bytes(src) == digest,
                        f"{role} archived fit changed: {name}")
                remote = f"{self.work}/restore-{role}-{name}"
                if role == "target":
                    self.upload(src)
                    self.docker("target", "cp", f"{self.work}/{src.name}",
                                f"{self.cfg['target']['CONTAINER']}:{remote}")
                else:
                    self.docker("draft", "cp", str(src), f"{self.cfg['draft']['CONTAINER']}:{remote}")
                script = (
                    'set -euo pipefail; dest="$1/$2"; src=$3; want=$4; '
                    'if [[ -e $dest || -L $dest ]]; then echo "fit path occupied"; exit 1; fi; '
                    'cp -a -- "$src" "$dest"; sha=$(sha256sum -- "$dest" | awk \'{print $1}\'); '
                    '[[ $sha == "$want" ]]'
                )
                result = self.container(
                    role, "bash", "-c", script, "restore-fit",
                    self._root(role), name, remote, digest, check=False,
                )
                require(result.returncode == 0, f"could not restore {role} {name}")
            current = self._fits(role)
            for line in receipt.read_text().splitlines():
                digest, name = line.split(maxsplit=1)
                record = current.get(name)
                if digest == "ABSENT":
                    require(record is None, f"{role} {name} reappeared")
                else:
                    require(isinstance(record, dict) and record.get("sha256") == digest,
                            f"{role} restored {name} sha differs")

    def run_all(self):
        self.verify_synced()
        self.fit_snapshot = self.snapshot_fits()
        require(self.fit_snapshot == {"draft": {}, "target": {}}, "a fit file is still in a package")
        base.write_json(SYNC / "fits-at-run.json", self.fit_snapshot)
        results = []
        started = False
        try:
            for row in trials():
                results.append(self.one_cell(row, started))
                started = True
            return results
        finally:
            if self.fit_snapshot is not None:
                self.assert_fits()

    def cleanup(self, out):
        errors = []
        for role in ("target", "draft"):
            try:
                self.stop_role(role, out)
            except Exception as exc:
                errors.append(f"{role} stop: {exc}")
        for role in base.ROLES:
            try:
                self.precheck(role, out / f"postcheck-{role}.txt")
            except Exception as exc:
                errors.append(f"{role} postcheck: {exc}")
        if errors:
            (out / "cleanup-errors.txt").write_text("\n".join(errors) + "\n")
            raise RuntimeError("; ".join(errors))


def csv_metrics(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 1, f"expected one CSV row in {path.name}")
    row = rows[0]

    def value(name):
        text = row[name]
        require(text not in ("", None), f"missing {name}")
        return float(text)

    return {"output_tok_s": value("Output tok/s (wall)"), "decode_tok_s": value("Decode tok/s")}


def startup_error_line(text):
    return any(startup_error(line) for line in text.splitlines())


def warmup_receipt(text, captures):
    lines = text.splitlines()
    error = next((line for line in lines if startup_error(line)), None)
    require(error is None, f"Target graph startup error: {error}")
    completed = [match for line in lines if (match := WARMUP_COMPLETE.match(line))]
    require(len(completed) == 1, "expected one Target verify graph warmup completion")
    from warmup_logs import S_CAP
    geometry = [match for line in lines if (match := S_CAP.search(line))]
    require(len(geometry) == 2 and {match[1] for match in geometry} == {"0", "1"},
            "missing or duplicate per-rank Target S_cap geometry")
    parsed = [(int(match[2]), json.loads(match[3])) for match in geometry]
    cap, buckets = parsed[0]
    require(all(item == (cap, buckets) for item in parsed), "Target ranks disagree on S_cap geometry")
    require(cap == max(base.BUCKETS) and buckets == list(base.BUCKETS),
            "Target S_cap buckets differ from the planned geometry")
    verify_shapes = sorted((batch, ntpb) for batch, ntpb in captures if ntpb > 1)
    expected_tree = len(verify_shapes) * len(buckets)
    baked, tree, elapsed_ms = int(completed[0][1]), int(completed[0][2]), float(completed[0][3])
    require(baked == 0 and tree == expected_tree and math.isfinite(elapsed_ms) and elapsed_ms > 0,
            f"unexpected Target graph warmup: baked={baked}, tree={tree} (expected {expected_tree})")
    return dict(baked=baked, tree=tree, elapsed_ms=elapsed_ms, expected_tree=expected_tree,
                s_cap=cap, buckets=buckets, verify_shapes=verify_shapes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("setup", "sync", "run", "restore"))
    args = parser.parse_args()
    for sig in (base.signal.SIGTERM, base.signal.SIGINT):
        base.signal.signal(sig, base.interrupted)
    driver = None
    try:
        driver = Driver()
        if args.step == "setup":
            driver.setup()
        elif args.step == "sync":
            driver.sync()
            driver.verify_synced()
        elif args.step == "restore":
            driver.restore_shared()
            driver.restore_fits()
        else:
            out = RAW / "00"
            try:
                report = driver.run_all()
                base.write_json(RAW / "run-report.json", report)
                driver.copyout("target", f"{driver.work}/00/target.log", RAW / "target.log")
                with (RAW / "draft.log").open("wb") as handle:
                    for row in trials():
                        handle.write((RAW / row["trial"] / "draft.log").read_bytes())
            finally:
                try:
                    driver.cleanup(out if out.exists() else RAW)
                except Exception as exc:
                    print(f"cleanup: {exc}", file=sys.stderr, flush=True)
                    raise
                try:
                    driver.restore_shared()
                    driver.restore_fits()
                except Exception as exc:
                    print(f"restore: {exc}", file=sys.stderr, flush=True)
                    raise
            for name in ("review.py", "accept.py", "seal.py"):
                result = subprocess.run([sys.executable, "-B", str(TOOLS / name)], check=False)
                require(result.returncode == 0, f"{name} exited {result.returncode}")
            print("smoke and four concurrency-4 cells finished", flush=True)
    except (RuntimeError, OSError, ValueError, KeyError, KeyboardInterrupt, subprocess.SubprocessError) as exc:
        failure = f"ClearTree {args.step}: {exc}"
        print(failure, file=sys.stderr, flush=True)
        try:
            guard_output()
            dest = SYNC
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"{args.step}-failure.txt").open("x") as stream:
                stream.write(failure + "\n")
        except (OSError, RuntimeError) as write_exc:
            print(f"could not write failure receipt: {write_exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
