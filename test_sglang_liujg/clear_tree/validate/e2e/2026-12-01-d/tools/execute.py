#!/usr/bin/env python3
"""Fixed-depth, locked-K grid on the RSTeller tune slice, then the official 100."""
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
from warmup_logs import S_CAP, WARMUP_COMPLETE, WARMUP_LOG, startup_error

ROUNDS = "[CLEAR ledger d_round] "


def trials():
    return list(META["trials"])


def tune_rows():
    return [row for row in trials() if row["phase"] == "tune"]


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


def choose(rows, key):
    """Highest metric, then smaller depth, then smaller K. Record an equal metric."""
    best = rows[0]
    tied = [best["trial"]]
    for row in rows[1:]:
        if row[key] > best[key]:
            best = row
            tied = [row["trial"]]
        elif row[key] == best[key]:
            tied.append(row["trial"])
            if (row["depth"], row["k"]) < (best["depth"], best["k"]):
                best = row
    return best, len(tied) > 1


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
        self.matched = False
        self.target_depth = 8
        self.target_mode = "target"
        self.draft_mode = None
        self.owned = {}
        self.attempted = set()

    def launch_argv(self, role, depth, lock, action):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()), "bash",
                f"{self.work}/server.sh", role, str(depth), str(lock), action]

    def validate_argv(self, role, depth, lock, dest):
        result = self.container(role, *self.launch_argv(role, depth, lock, "parse"), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0, f"{role} server settings parser failed")
        mm = self.cfg[role]["MM"] or "None"
        tiers = ",".join(str(n) for n in base.TIERS)
        expected = dict(role=role, capacity="64" if role == "draft" else "65",
                        widths=tiers, ks=tiers, depth=str(depth), steps=str(depth),
                        cuda_graph_bs="1,2,4", page="1" if role == "draft" else "128",
                        attention_backend="triton" if role == "draft" else "ascend",
                        mm_attention_backend=mm)
        require(set(f"{key} {value}" for key, value in expected.items()) <= set(result.stdout.splitlines()),
                f"{role} resolved settings differ from the fixed matrix")

    def start(self, role, mode, depth, lock, out):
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
        work = f"{self.work}/{mode}"
        self.container(role, "mkdir", "-p", work)
        command = shlex.join(self.launch_argv(role, depth, lock, "serve"))
        shell = ('read -r stat < "/proc/$$/stat" && fields=${stat##*) } && '
                 'read -r -a proc <<< "$fields" && '
                 f'printf "%s %s\\n" "$$" "${{proc[19]}}" > {shlex.quote(work + "/leader.pid")} && '
                 f'exec {command} > {shlex.quote(work + "/" + role + ".log")} 2>&1')
        self.attempted.add(role)
        self.docker(role, "exec", "-d", self.cfg[role]["CONTAINER"], "setsid", "--wait", "bash", "-c", shell)
        self.owned[role] = self.discover_owner(role, mode)
        base.write_json(out / f"{role}-identity.json", self.owned[role])
        print(f"{mode} {role} launched; own host pid {self.owned[role]['pid']}", flush=True)

    def wait_draft(self, mode, depth, owned_target):
        last = None
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            self.assert_owner("draft", self.owned["draft"])
            if owned_target is not None:
                self.assert_owner("target", owned_target)
            text = self.logpart("draft", mode, "Draft scheduler ready|wrote fit file|prefit started")
            ready = self.ready_http("draft") and f"max_depth={depth} tau=-1" in text
            if "wrote fit file" in text or "prefit started" in text:
                raise RuntimeError("Draft wrote a fit or started prefit")
            if ready:
                return
            size = self.container("draft", "stat", "-c", "%s", f"{self.work}/{mode}/draft.log").stdout.strip()
            if size != last:
                print(f"{mode} draft startup log {size} bytes", flush=True)
                last = size
            time.sleep(20)
        raise RuntimeError("draft readiness deadline exceeded")

    def wait_target(self, mode, out):
        last = None
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            self.assert_owner("target", self.owned["target"])
            if "draft" in self.owned:
                self.assert_owner("draft", self.owned["draft"])
            text = self.logpart(
                "target", mode, "CLEAR fit_state|prefit started|wrote fit file|Capturing: bs=|" + WARMUP_LOG)
            if "prefit started" in text or "wrote fit file" in text:
                raise RuntimeError("Target started prefit or wrote a fit")
            if startup_error_line(text):
                raise RuntimeError("Target graph startup error")
            failed = saw_auto_prefit_off(text)
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            batches = {a for a, _ in captures}
            warmed = len([line for line in text.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            if failed and warmed and {1, 2, 4} <= batches and self.ready_http("target"):
                receipt = warmup_receipt(text, captures)
                (out / "target-warmup.txt").write_text(text)
                base.write_json(out / "target-captures.json", sorted(captures))
                base.write_json(out / "target-warmup.json", receipt)
                return
            size = self.container("target", "stat", "-c", "%s", f"{self.work}/{mode}/target.log").stdout.strip()
            if size != last:
                print(f"{mode} target startup log {size} bytes", flush=True)
                last = size
            time.sleep(20)
        raise RuntimeError("target readiness deadline exceeded")

    def log_size(self, role, mode):
        return int(self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout)

    def log_from(self, role, mode, offset):
        script = 'tail -c +$(( $1 + 1 )) -- "$2"'
        return self.container(role, "bash", "-c", script, "log-from", str(offset),
                              f"{self.work}/{mode}/{role}.log").stdout

    def client(self, row):
        number = row["trial"]
        out = RAW / number
        out.mkdir()
        dest = f"{self.work}/{number}"
        self.container("target", "bash", "-c",
                       'mkdir -p -- "$1" && rm -f -- "$1"/client.* "$1"/client.stdout',
                       "trial-dir", dest)
        before = self.log_size("target", self.target_mode)
        kind = "official" if row["phase"] == "official" else "tune"
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}",
                f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh",
                number, kind, str(row["concurrency"]), str(row["items"]), str(row["max_new_tokens"]), dest]
        print(f"trial {number} depth={row.get('depth')} k={row.get('k')} "
              f"concurrency={row['concurrency']} started", flush=True)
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
        rows = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
        require(len(rows) == int(row["items"]) and all(not item.get("error") for item in rows),
                f"trial {number}: not {row['items']}/{row['items']}")
        require(all(item.get("spec_fallback_ct") == 0 for item in rows), f"trial {number}: fallback")
        http_ok = re.findall(r'"POST /flush_cache HTTP/\S+" (\d+)', flush)
        ranks = [len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) for rank in ("0", "1")]
        require(http_ok == ["200"] and ranks == [1, 1], f"trial {number}: flush not confirmed")
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        rounds, capped = check_rounds(out.joinpath("draft.log").read_text(encoding="utf-8", errors="replace"),
                                      int(row["depth"]), int(row["k"]))
        metrics.update(trial=number, phase=row["phase"], concurrency=int(row["concurrency"]),
                       depth=int(row["depth"]), k=int(row["k"]), items=int(row["items"]),
                       rounds=rounds, row_capped=capped)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} complete decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']} rounds={rounds} row_capped={capped}", flush=True)
        return metrics

    def fit_hashes(self):
        found = {}
        for role in base.ROLES:
            result = self.container(
                role, "bash", "-c",
                'for name in clear_tree_fit.json clear_tree_fit.rpd.json; do '
                'path=$1/$name; if [[ -f $path && ! -L $path ]]; then '
                'sha256sum -- "$path"; else printf "ABSENT  %s\\n" "$name"; fi; done',
                "fit-hash", self._root(role), check=False)
            require(result.returncode == 0, f"{role} fit hash failed")
            found[role] = result.stdout
        return found

    def stop_role(self, role, out):
        if role not in self.owned:
            return
        self.stop(role, self.owned[role], out)
        self.owned.pop(role, None)

    def ensure_target(self, depth, out):
        if "target" in self.owned and self.target_depth == depth:
            return
        if "target" in self.owned:
            self.copyout("target", f"{self.work}/{self.target_mode}/target.log",
                         out / f"target-depth-{self.target_depth}.log")
            self.stop_role("target", out)
        self.target_depth = depth
        self.target_mode = f"target-{depth}"
        self.validate_argv("target", depth, "-", out / f"parse-target-{depth}.txt")
        self.start("target", self.target_mode, depth, "-", out)
        self.wait_target(self.target_mode, out)
        print(f"target depth {depth} ready without prefit", flush=True)

    def run_grid(self):
        self.verify_synced()
        out = RAW / "grid"
        out.mkdir()
        base.write_json(out / "fit-hashes-start.json", self.fit_hashes())
        smoke = next(row for row in trials() if row["phase"] == "smoke")
        self.validate_argv("draft", smoke["depth"] + 1, smoke["k"], out / "parse-draft-smoke.txt")
        self.validate_argv("target", 8, "-", out / "parse-target.txt")
        self.start("draft", smoke["trial"], smoke["depth"] + 1, smoke["k"], out)
        self.wait_draft(smoke["trial"], smoke["depth"] + 1, None)
        self.ensure_target(8, out)
        try:
            smoke_metrics = self.client(dict(smoke, depth=smoke["depth"], k=smoke["k"]))
            require(smoke_metrics["rounds"] > 0, "smoke produced no d_round")
            print("smoke passed with Target depth 8; Target stays up", flush=True)
        except Exception as exc:
            (out / "smoke-fallback.txt").write_text(f"{exc}\n")
            print(f"smoke did not pass ({exc}); restarting Target to match each Draft depth", flush=True)
            self._copy_live_logs(out)
            self.stop_role("draft", out)
            self.stop_role("target", out)
            self.matched = True
        results = []
        for row in tune_rows():
            if "draft" in self.owned:
                self.stop_role("draft", out)
            depth_param = int(row["depth"]) + 1
            self.validate_argv("draft", depth_param, row["k"], out / f"parse-draft-{row['trial']}.txt")
            self.start("draft", row["trial"], depth_param, row["k"], out)
            self.wait_draft(row["trial"], depth_param, self.owned.get("target"))
            if self.matched:
                self.ensure_target(depth_param, out)
            else:
                self.assert_owner("target", self.owned["target"])
            results.append(self.client(row))
        base.write_json(out / "tune-metrics.json", results)
        by_conc = {}
        chosen = {}
        for conc, key in ((1, "decode_tok_s"), (4, "output_tok_s")):
            group = [item for item in results if item["concurrency"] == conc]
            best, tie = choose(group, key)
            best = dict(best, tie=tie, criterion=key)
            by_conc[str(conc)] = best
            chosen[conc] = best
            print(f"selected concurrency {conc}: trial {best['trial']} D={best['depth']} K={best['k']} "
                  f"{key}={best[key]} tie={tie}", flush=True)
        base.write_json(out / "selection.json", by_conc)
        official = []
        for row in trials():
            if row["phase"] != "official":
                continue
            pick = chosen[int(row["concurrency"])]
            live = dict(row, depth=pick["depth"], k=pick["k"])
            if "draft" in self.owned:
                self.stop_role("draft", out)
            depth_param = int(live["depth"]) + 1
            self.validate_argv("draft", depth_param, live["k"], out / f"parse-draft-{row['trial']}.txt")
            self.start("draft", row["trial"], depth_param, live["k"], out)
            self.wait_draft(row["trial"], depth_param, self.owned.get("target"))
            if self.matched:
                self.ensure_target(depth_param, out)
            else:
                self.assert_owner("target", self.owned["target"])
            official.append(self.client(live))
        base.write_json(out / "official-metrics.json", official)
        end = self.fit_hashes()
        base.write_json(out / "fit-hashes-end.json", end)
        require(end == json.loads((out / "fit-hashes-start.json").read_text()),
                "fit file hash changed during the run")
        final_target = RAW / "grid" / "target-final.log"
        self.copyout("target", f"{self.work}/{self.target_mode}/target.log", final_target)
        with (RAW / "target.log").open("wb") as handle:
            for path in sorted((RAW / "grid").glob("target-depth-*.log")):
                handle.write(path.read_bytes())
            handle.write(final_target.read_bytes())
        draft_logs = [RAW / row["trial"] / "draft.log" for row in trials()]
        with (RAW / "draft.log").open("wb") as handle:
            for path in draft_logs:
                if path.is_file():
                    handle.write(path.read_bytes())
        return {"tune": results, "official": official, "selection": by_conc, "matched_target": self.matched}

    def _copy_live_logs(self, out):
        if self.draft_mode and "draft" in self.owned:
            dest = out / f"draft-{self.draft_mode}.log"
            if not dest.exists():
                self.copyout("draft", f"{self.work}/{self.draft_mode}/draft.log", dest)
        if "target" in self.owned:
            dest = out / f"target-depth-{self.target_depth}.log"
            if not dest.exists():
                self.copyout("target", f"{self.work}/{self.target_mode}/target.log", dest)

    def cleanup(self, out):
        errors = []
        try:
            self._copy_live_logs(out)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            errors.append(f"log copy: {exc}")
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


def saw_auto_prefit_off(text):
    seen = set()
    for line in text.splitlines():
        prefix, sep, payload = line.partition("[CLEAR fit_state]")
        rank = re.search(r"\bTP(\d+)\]", prefix)
        if not sep or not rank:
            continue
        record = json.JSONDecoder().raw_decode(payload.lstrip())[0]
        if record.get("state") == "failed" and record.get("reason") == "auto_prefit_off":
            seen.add(rank.group(1))
    return {"0", "1"} <= seen


def startup_error_line(text):
    return any(startup_error(line) for line in text.splitlines())


def warmup_receipt(text, captures):
    lines = text.splitlines()
    error = next((line for line in lines if startup_error(line)), None)
    require(error is None, f"Target graph startup error: {error}")
    completed = [match for line in lines if (match := WARMUP_COMPLETE.match(line))]
    geometry = [match for line in lines if (match := S_CAP.search(line))]
    require(len(completed) == 1, "expected one Target verify graph warmup completion")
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


def check_rounds(text, depth, k):
    count = 0
    capped = []
    if "wrote fit file" in text or "prefit started" in text:
        raise RuntimeError("fit file was written during the trial")
    for line in text.splitlines():
        if ROUNDS not in line:
            continue
        record = json.loads(line.split(ROUNDS, 1)[1])
        if record.get("excluded"):
            continue
        require(not record.get("prefit"), "formal round is marked prefit")
        count += 1
        require(record.get("k") == k and record.get("k_mode") == "locked",
                f"round {record.get('rpc_seq')} k={record.get('k')} mode={record.get('k_mode')}")
        batch = int(record.get("b") or 0)
        expect_w = 8 if batch == 1 else 4
        require(record.get("w") == expect_w, f"round {record.get('rpc_seq')} width {record.get('w')}")
        rows = record.get("e_rid") if isinstance(record.get("e_rid"), dict) else {}
        if rows:
            for rid, item in rows.items():
                cap = item.get("depth_cap")
                got = item.get("depth")
                if cap is None:
                    require(record.get("tree_depth") == depth,
                            f"round {record.get('rpc_seq')} tree_depth {record.get('tree_depth')}")
                    continue
                require(got is not None and int(got) == int(cap),
                        f"round {record.get('rpc_seq')} rid {rid} stopped before its cap")
                if int(cap) != int(depth):
                    capped.append(int(record.get("rpc_seq")))
            continue
        require(record.get("tree_depth") == depth,
                f"round {record.get('rpc_seq')} tree_depth {record.get('tree_depth')}")
    require(count > 0, "no d_round records")
    return count, sorted(set(capped))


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
            out = RAW / "grid"
            report = None
            try:
                report = driver.run_grid()
                base.write_json(RAW / "run-report.json", report)
            finally:
                try:
                    driver.cleanup(out if out.exists() else RAW)
                except Exception as exc:
                    print(f"cleanup: {exc}", file=sys.stderr, flush=True)
                    raise
                try:
                    driver.restore_shared()
                except Exception as exc:
                    print(f"restore: {exc}", file=sys.stderr, flush=True)
                    raise
            for name in ("review.py", "accept.py", "seal.py"):
                result = subprocess.run([sys.executable, "-B", str(TOOLS / name)], check=False)
                require(result.returncode == 0, f"{name} exited {result.returncode}")
            print("grid and official trials finished; fit hashes unchanged", flush=True)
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
