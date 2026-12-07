#!/usr/bin/env python3
"""Table 12: autoregressive greedy, greedy ClearTree, RPD 0.2, then RPD 0.4."""
import argparse
import csv
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from staging import META, RAW, SYNC, StagingDriver, base, require
from staging_reuse import APPROVED_FIT_SHA
from supervisor_base import TOOLS, guard_output
from warmup_logs import WARMUP_COMPLETE, WARMUP_LOG, startup_error

SWITCH = (
    "[CLEAR] ablation switches frozen=False init=flat "
    "stop=joint group=whole_batch rho=1.0 depth=online"
)
DRAFT_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
ROUNDS = "[CLEAR ledger d_round] "


def trials():
    return list(META["trials"])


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
        self.target_mode = None
        self.draft_mode = None
        self.rpd_sha = None

    def fit_file(self, role, name="clear_tree_fit.json"):
        return f"{self._root(role)}/{name}"

    def launch_argv(self, role, mode, action):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        script = "ar-server.sh" if mode == "ar" else "server.sh"
        command = ["env", *(f"CT_{key}={value}" for key, value in vals.items()),
                   "bash", f"{self.work}/{script}"]
        if mode == "ar":
            return command
        return [*command, role, mode, action]

    def validate_argv(self, role, mode, dest):
        result = self.container(role, *self.launch_argv(role, mode, "parse"), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0, f"{role} {mode} server settings parser failed")
        tiers = ",".join(str(n) for n in base.TIERS)
        expected = dict(role=role, capacity="64" if role == "draft" else "65",
                        widths=tiers, ks=tiers, depth="10", steps="10",
                        cuda_graph_bs="1,2,4", page="1" if role == "draft" else "128",
                        attention_backend="triton" if role == "draft" else "ascend",
                        mm_attention_backend=self.cfg[role]["MM"] or "None")
        require(set(f"{key} {value}" for key, value in expected.items()) <= set(result.stdout.splitlines()),
                f"{role} resolved settings differ from the fixed matrix")

    def start(self, role, mode, out):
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
        command = shlex.join(self.launch_argv(role, mode, "serve"))
        shell = ('read -r stat < "/proc/$$/stat" && fields=${stat##*) } && '
                 'read -r -a proc <<< "$fields" && '
                 f'printf "%s %s\\n" "$$" "${{proc[19]}}" > {shlex.quote(work + "/leader.pid")} && '
                 f'exec {command} > {shlex.quote(work + "/" + role + ".log")} 2>&1')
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

    def captures(self, text):
        found = {(int(batch), int(ntpb))
                 for batch, ntpb in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
        # Autoregressive NPU capture prints the tqdm line and does not print ntpb.
        found.update((int(batch), 0) for batch in re.findall(r"Capturing batches \(bs=(\d+)", text))
        return found

    def require_batches(self, found):
        batches = {batch for batch, _ntpb in found}
        require({1, 2, 4} <= batches, f"capture batches are {sorted(batches)}")

    def wait_ar(self, out):
        def ready():
            text = self.logpart("target", "ar", r"Capturing: bs=|Capturing batches \(bs=")
            found = self.captures(text)
            if self.ready_http("target") and {1, 2, 4} <= {batch for batch, _ in found}:
                base.write_json(out / "target-captures.json", sorted(found))
                return True
            return False

        self.wait_until("target", "ar", "autoregressive", ready, 3600)

    def draft_text(self, mode):
        return self.logpart("draft", mode,
                            "Draft scheduler ready|ablation switches|no fit file|stashed fit file|"
                            "does not match|wrote fit file|prefit started|spec_shape_mismatch|"
                            "target verifies with RPD")

    def wait_draft_reuse(self, mode):
        stashed = f"stashed fit file {self.fit_file('draft')} for the Target header check"

        def ready():
            text = self.draft_text(mode)
            if "spec_shape_mismatch" in text or "prefit started" in text or "wrote fit file" in text:
                raise RuntimeError(f"{mode} draft started a prefit, wrote a fit, or lost speculation")
            switches = [line for line in text.splitlines() if "ablation switches" in line]
            if any(SWITCH not in line for line in switches):
                raise RuntimeError(f"{mode} draft ablation switch line differs")
            return (self.ready_http("draft") and DRAFT_READY in text and switches
                    and stashed in text and "does not match" not in text)

        self.wait_until("draft", mode, "draft", ready, 3600)

    def wait_reuse_target(self, mode, out):
        def ready():
            text = self.logpart("target", mode,
                                "CLEAR fit_state|prefit started|wrote fit file|Capturing: bs=|"
                                + WARMUP_LOG + "|spec_shape_mismatch")
            if "prefit started" in text or "wrote fit file" in text or "spec_shape_mismatch" in text:
                raise RuntimeError(f"{mode} target started a prefit or lost speculation")
            if any(startup_error(line) for line in text.splitlines()):
                raise RuntimeError(f"{mode} target graph startup error")
            states = self.fit_states(text)
            ranks_ready = all(states.get(rank, {}).get("state") == "ready"
                              and states.get(rank, {}).get("reason") == "ready" for rank in ("0", "1"))
            found = self.captures(text)
            warmed = len([line for line in text.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            if ranks_ready and warmed and {1, 2, 4} <= {batch for batch, _ in found} and self.ready_http("target"):
                base.write_json(out / "target-captures.json", sorted(found))
                (out / "target-warmup.txt").write_text(text)
                return True
            return False

        self.wait_until("target", mode, "reuse target", ready, 3600)

    def wait_rpd_prefit(self, out):
        rpd = self.fit_file("draft", "clear_tree_fit.rpd.json")
        greedy = self.fit_file("draft")

        def ready():
            draft = self.draft_text("rpd02")
            target = self.logpart("target", "rpd02",
                                  "prefit started|prefit driver finished state=|CLEAR fit_state|"
                                  "Capturing: bs=|" + WARMUP_LOG + "|spec_shape_mismatch|wrote fit file")
            if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
                raise RuntimeError("spec shape mismatch during RPD prefit")
            if any(startup_error(line) for line in target.splitlines()):
                raise RuntimeError("Target graph startup error during RPD prefit")
            if f"wrote fit file {greedy}" in draft:
                raise RuntimeError("RPD prefit wrote the greedy fit")
            writes = [line for line in draft.splitlines() if f"wrote fit file {rpd}" in line]
            states = self.fit_states(target)
            found = self.captures(target)
            warmed = len([line for line in target.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            done = (draft.count(f"no fit file at {rpd}") >= 1
                    and target.count("[CLEAR] prefit started") == 1
                    and re.findall(r"prefit driver finished state=(\w+)", target) == ["ready"]
                    and len(writes) == 1
                    and all(states.get(rank, {}).get("state") == "ready"
                            and states.get(rank, {}).get("reason") == "prefit" for rank in ("0", "1"))
                    and warmed and {1, 2, 4} <= {batch for batch, _ in found}
                    and self.ready_http("target") and self.ready_http("draft")
                    and "target verifies with RPD (tau=0.2)" in draft)
            if done:
                base.write_json(out / "target-captures.json", sorted(found))
                (out / "target-warmup.txt").write_text(target)
            return done

        self.wait_until("target", "rpd02", "rpd prefit", ready, 7200)

    def digest(self, role, path):
        fields = self.container(role, "sha256sum", path).stdout.split()
        require(fields and re.fullmatch(r"[0-9a-f]{64}", fields[0]), f"invalid digest for {path}")
        return fields[0]

    def assert_greedy_unchanged(self):
        require(self.digest("draft", self.fit_file("draft")) == APPROVED_FIT_SHA,
                "greedy fit file changed")

    def stop_role(self, role, out):
        if role not in self.owned:
            return
        self.stop(role, self.owned[role], out)
        self.owned.pop(role, None)

    def stop_owned(self, out):
        for role in ("target", "draft"):
            self.stop_role(role, out)

    def client(self, row):
        number = row["trial"]
        out = RAW / number
        out.mkdir(exist_ok=False)
        dest = f"{self.work}/{number}"
        self.container("target", "bash", "-c", 'mkdir -p -- "$1"', "trial-dir", dest)
        before = self.log_size("target", self.target_mode)
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}",
                f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh",
                number, row["dataset"], str(row["concurrency"]), str(row["items"]),
                str(row["max_new_tokens"]), dest]
        script = f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1; echo $? > {shlex.quote(dest + '/client.exit')}"
        print(f"trial {number} {row['mode']} {row['dataset']} concurrency={row['concurrency']} started", flush=True)
        self.container("target", "bash", "-lc", f"nohup setsid bash -c {shlex.quote(script)} >/dev/null 2>&1 &")
        deadline = time.monotonic() + 36 * 3600
        last = None
        while time.monotonic() < deadline:
            self.assert_owner("target", self.owned["target"])
            probe = self.container("target", "bash", "-c", 'if [[ -f $1 ]]; then cat "$1"; else echo WAIT; fi',
                                   "client-exit", f"{dest}/client.exit", check=False)
            token = probe.stdout.strip()
            if token != "WAIT":
                code = int(token)
                break
            size = self.container("target", "stat", "-c", "%s", f"{dest}/client.stdout", check=False).stdout.strip()
            if size != last:
                print(f"trial {number} client stdout {size} bytes", flush=True)
                last = size
            time.sleep(30)
        else:
            raise RuntimeError(f"trial {number} client did not finish")
        (out / "exit-code.txt").write_text(f"{code}\n")
        self.pull_trial(number, dest, out)
        if self.draft_mode:
            (out / "draft.log").write_text(self.log_from("draft", self.draft_mode, 0), encoding="utf-8", errors="replace")
        flush = self.log_from("target", self.target_mode, before)
        (out / "target-flush.txt").write_text(flush)
        paths = list(out.glob("client.jsonl")) + list(out.glob("client.*.jsonl"))
        paths = [path for path in paths if path.is_file()]
        require(code == 0 and len(paths) == 1, f"trial {number} failed or JSONL missing")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
        require(len(rows) == int(row["items"]) and all(not item.get("error") for item in rows),
                f"trial {number}: not {row['items']}/{row['items']}")
        if row["mode"] != "ar":
            require(all(not positive_fallback(item) for item in rows), f"trial {number}: client fallback")
        self.require_flush(flush, number)
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        metrics.update(trial=number, mode=row["mode"], dataset=row["dataset"],
                       concurrency=int(row["concurrency"]), items=int(row["items"]),
                       max_new_tokens=int(row["max_new_tokens"]))
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} complete decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']}", flush=True)
        return metrics

    def pull_trial(self, number, dest, out):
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

    def require_flush(self, text, number):
        http_ok = re.findall(r'"POST /flush_cache HTTP/\S+" (\d+)', text)
        require("200" in http_ok, f"trial {number}: flush HTTP 200 missing")
        ranks = {rank: len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", text)) for rank in ("0", "1")}
        unlabeled = len(re.findall(r"Cache flushed successfully", text)) - ranks["0"] - ranks["1"]
        if ranks["0"] and ranks["1"]:
            return
        require(unlabeled >= 1 or ranks["0"] >= 1, f"trial {number}: cache flush not confirmed")

    def run_block(self, mode, rows, out):
        out.mkdir(exist_ok=True)
        results = []
        if mode == "ar":
            self.start("target", "ar", out)
            self.wait_ar(out)
        elif mode == "rpd02":
            self.validate_argv("draft", mode, out / "parse-draft.txt")
            self.validate_argv("target", mode, out / "parse-target.txt")
            self.start("draft", mode, out)
            self.start("target", mode, out)
            self.wait_rpd_prefit(out)
            saved = out / "clear_tree_fit.rpd.json"
            self.copyout("draft", self.fit_file("draft", "clear_tree_fit.rpd.json"), saved)
            digest = base.sha_bytes(saved)
            require(digest == self.digest("draft", self.fit_file("draft", "clear_tree_fit.rpd.json")),
                    "copied RPD fit differs from Draft")
            (out / "clear_tree_fit.rpd.json.sha256").write_text(f"{digest}  clear_tree_fit.rpd.json\n")
            self.rpd_sha = digest
            self.assert_greedy_unchanged()
        else:
            self.validate_argv("draft", mode, out / "parse-draft.txt")
            self.validate_argv("target", mode, out / "parse-target.txt")
            self.start("draft", mode, out)
            self.wait_draft_reuse(mode)
            self.start("target", mode, out)
            self.wait_reuse_target(mode, out)
            self.assert_greedy_unchanged()
            if mode == "rpd04":
                require(self.digest("draft", self.fit_file("draft", "clear_tree_fit.rpd.json")) == self.rpd_sha,
                        "RPD fit changed on the tau=0.4 launch")
        for row in rows:
            if mode != "ar":
                self.assert_greedy_unchanged()
            results.append(self.client(row))
            if mode != "ar":
                self.assert_greedy_unchanged()
        self.copyout("target", f"{self.work}/{mode}/target.log", out / "target.log")
        if mode != "ar":
            self.copyout("draft", f"{self.work}/{mode}/draft.log", out / "draft.log")
        return results

    def run_all(self):
        self.verify_synced()
        self.assert_greedy_unchanged()
        grouped = {}
        for row in trials():
            grouped.setdefault(row["mode"], []).append(row)
        report = []
        for mode in ("ar", "greedy", "rpd02", "rpd04"):
            if mode not in grouped:
                continue
            block = RAW / mode
            try:
                report.extend(self.run_block(mode, grouped[mode], block))
            finally:
                self.stop_owned(block if block.exists() else RAW)
        return report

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


def positive_fallback(item):
    """A repeat-stop closes the stream before finish_reason, so the spec count is absent."""
    count = item.get("spec_fallback_ct")
    if count in (0, 0.0):
        return False
    return not (count is None and item.get("stopped_repeat") is True)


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
        else:
            out = RAW / "cleanup"
            out.mkdir(exist_ok=True)
            try:
                report = driver.run_all()
                base.write_json(RAW / "run-report.json", report)
            finally:
                try:
                    driver.cleanup(out)
                except Exception as exc:
                    print(f"cleanup: {exc}", file=sys.stderr, flush=True)
                    raise
            result = subprocess.run([sys.executable, "-B", str(TOOLS / "score_local.py")], check=False)
            require(result.returncode == 0, f"score_local.py exited {result.returncode}")
            print("four RPD cells finished", flush=True)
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
