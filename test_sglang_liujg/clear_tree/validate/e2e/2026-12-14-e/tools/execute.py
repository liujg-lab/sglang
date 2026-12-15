#!/usr/bin/env python3
"""Reuse the 2026-12-11-a greedy fit and compare online gamma with width child-scored paired gain."""
import argparse
import csv
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from staging import META, RAW, SYNC, StagingDriver, base, require
from supervisor_base import REPO, TOOLS, guard_output
from table_metrics import (
    TRACE_ROUNDS, W_CPG_LINE, W_PGC_LINE, carries_top1, carries_wcpg, carries_wpgc,
    classify, committed_indexes, committed_wcpg, depth_cap_stats, formal_ids,
    fresh_width, kv_buckets, load_jsonl, opening_widths, load_pairs, load_rounds,
    samples_advanced, seed_only_uncommitted, trace_cutoff, width_kv_bucket,
)
from warmup_logs import WARMUP_COMPLETE, WARMUP_LOG, startup_error

WIDTHS = (2, 4, 8, 16)
KS = "2,4,8,16,32,64"
DRAFT_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
SWITCH_TAIL = "stop=joint group=whole_batch rho=1.0 depth=online"
EXPECTED_NTPB = "[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]"
ALLOWED_W = {2, 4, 8, 16}
# Root is full. Bulky logs live here and are linked back into raw/.
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-14-e")
APPROVED_FIT = (
    Path(__file__).resolve().parents[2]
    / "2026-12-11-a" / "raw" / "00" / "clear_tree_fit.json"
)
EXPECTED_FIT_SHA = "26373abbd5b8c1b4dc843d696805d431b806b294c513eacfbd174025d3b99a62"


def spill_path(dest):
    target = SPILL / dest.relative_to(RAW)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def link_spill(dest, target):
    dest.symlink_to(target)


def init_arg(value):
    return "none" if value is None else str(int(value))


def switch_line(group, init_w=None):
    frozen = "False" if group == "prefit" else "True"
    return f"[CLEAR] ablation switches frozen={frozen} init=flat {SWITCH_TAIL}"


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
        self.attempted = set()
        self.draft_mode = None
        self.target_mode = None

    def fit_file(self, role, name="clear_tree_fit.json"):
        return f"{self._root(role)}/{name}"

    def launch_argv(self, role, mode, group, init, action):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()), "bash",
                f"{self.work}/server.sh", role, mode, group, init, action]

    def validate_argv(self, role, mode, group, init, dest):
        result = self.container(role, *self.launch_argv(role, mode, group, init, "parse"), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0, f"{role} server settings parser failed")
        mm = self.cfg[role]["MM"] or "None"
        expected = dict(role=role, capacity="16" if role == "draft" else "65",
                        widths="2,4,8,16", ks=KS, depth="10", steps="10",
                        cuda_graph_bs="1,2,4", page="1" if role == "draft" else "128",
                        attention_backend="triton" if role == "draft" else "ascend",
                        mm_attention_backend=mm)
        require(set(f"{key} {value}" for key, value in expected.items()) <= set(result.stdout.splitlines()),
                f"{role} resolved settings differ from the fixed matrix")

    def start(self, role, mode, group, init, out):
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
        command = shlex.join(self.launch_argv(
            role, "prefit" if mode == "00" else "reuse", group, init, "serve"))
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
                            "Draft scheduler ready|ablation switches|top1 EMA p_init=|"
                            "width-wise paired gain calibration|"
                            "width-wise child-scored paired gain|no fit file|stashed fit file|"
                            "does not match|wrote fit file|prefit started|need_prefit|spec_shape_mismatch|"
                            "installed |ntpb_options=")

    def wait_draft(self, mode, group, init_w, prefit):
        expected = switch_line(group, init_w)

        def ready():
            text = self.draft_text(mode)
            if "spec_shape_mismatch" in text or "prefit started" in text or "need_prefit" in text:
                raise RuntimeError(f"{mode} draft speculation stopped or a fit refill was requested")
            switches = [line for line in text.splitlines() if "ablation switches" in line]
            if any(expected not in line for line in switches):
                raise RuntimeError(f"{mode} draft ablation switch line differs")
            http = self.ready_http("draft")
            options = re.findall(r"ntpb_options=(\[[^\]]*\])", text)
            if options and any(item != EXPECTED_NTPB for item in options):
                raise RuntimeError(f"{mode} draft ntpb_options is not {EXPECTED_NTPB}: {options}")
            inits = [line for line in text.splitlines() if "top1 EMA p_init=" in line]
            if inits:
                raise RuntimeError(f"{mode} draft logged a top1 EMA init")
            paired = [line for line in text.splitlines() if W_PGC_LINE in line]
            if paired:
                raise RuntimeError(f"{mode} draft logged width paired gain")
            calibrations = [line for line in text.splitlines() if W_CPG_LINE in line]
            if group == "wcpg":
                if len(calibrations) > 1:
                    raise RuntimeError(f"{mode} width child-scored paired gain line is {calibrations}")
                init_ok = len(calibrations) == 1
            elif calibrations:
                raise RuntimeError(f"{mode} default draft logged width child-scored paired gain")
            else:
                init_ok = True
            if prefit:
                greedy = self.fit_file("draft")
                absent = sum(line.endswith(f"no fit file at {greedy}") for line in text.splitlines())
                return http and init_ok and DRAFT_READY in text and switches and absent == 1 and "wrote fit file" not in text
            stashed = f"stashed fit file {self.fit_file('draft')} for the Target header check"
            return (http and init_ok and DRAFT_READY in text and switches and stashed in text
                    and options and all(item == EXPECTED_NTPB for item in options)
                    and "wrote fit file" not in text and "does not match" not in text)

        self.wait_until("draft", mode, "draft", ready, 3600)

    def wait_prefit(self, out):
        greedy = self.fit_file("draft")

        def ready():
            self.assert_owner("draft", self.owned["draft"])
            draft = self.draft_text("00")
            target = self.logpart("target", "00",
                                  "prefit started|prefit driver finished state=|CLEAR fit_state|"
                                  "Capturing: bs=|" + WARMUP_LOG + "|spec_shape_mismatch")
            if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
                raise RuntimeError("spec shape mismatch during prefit")
            if startup_error_line(target):
                raise RuntimeError("Target graph startup error during prefit")
            writes = [line for line in draft.splitlines() if "wrote fit file" in line]
            states = self.fit_states(target)
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", target)}
            warmed = len([line for line in target.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            written = len(writes) == 1 and re.search(
                rf"wrote fit file {re.escape(greedy)} cells=\d+\s*$", writes[0]) is not None
            done = (target.count("[CLEAR] prefit started") == 1
                    and re.findall(r"prefit driver finished state=(\w+)", target) == ["ready"]
                    and written
                    and all(states.get(rank, {}).get("state") == "ready"
                            and states.get(rank, {}).get("reason") == "prefit" for rank in ("0", "1"))
                    and warmed and {1, 2, 4} <= {batch for batch, _ in captures}
                    and self.ready_http("target") and self.ready_http("draft"))
            if done:
                receipt = warmup_receipt(target, captures)
                (out / "target-warmup.txt").write_text(target)
                base.write_json(out / "target-warmup.json", receipt)
                base.write_json(out / "target-captures.json", sorted(captures))
            return done

        self.wait_until("target", "00", "prefit", ready, 7200)

    def wait_reuse_target(self, out, first):
        def ready():
            self.assert_owner("draft", self.owned["draft"])
            text = self.logpart("target", self.target_mode,
                                "CLEAR fit_state|prefit started|wrote fit file|Capturing: bs=|"
                                + WARMUP_LOG + "|spec_shape_mismatch")
            draft = self.draft_text(self.draft_mode)
            if "prefit started" in text or "wrote fit file" in text or "prefit started" in draft:
                raise RuntimeError("reuse launch started a prefit or wrote a fit")
            if "spec_shape_mismatch" in text or "spec_shape_mismatch" in draft:
                raise RuntimeError("spec shape mismatch on the reuse launch")
            if startup_error_line(text):
                raise RuntimeError("Target graph startup error")
            states = self.fit_states(text)
            ranks_ready = all(states.get(rank, {}).get("state") == "ready"
                              and states.get(rank, {}).get("reason") == "ready" for rank in ("0", "1"))
            if not first:
                return ranks_ready and self.ready_http("target")
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            warmed = len([line for line in text.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            if ranks_ready and warmed and {1, 2, 4} <= {batch for batch, _ in captures} and self.ready_http("target"):
                receipt = warmup_receipt(text, captures)
                (out / "target-warmup.txt").write_text(text)
                base.write_json(out / "target-warmup.json", receipt)
                base.write_json(out / "target-captures.json", sorted(captures))
                return True
            return False

        self.wait_until("target", self.target_mode, "reuse target", ready, 3600)

    def save_fit(self, out):
        dest = out / "clear_tree_fit.json"
        self.copyout("draft", self.fit_file("draft"), dest)
        live = self.container("draft", "sha256sum", self.fit_file("draft")).stdout.split()
        require(live and live[0] == base.sha_bytes(dest), "copied prefit bytes differ from the Draft file")
        payload = json.loads(dest.read_text())
        header = payload["header"]
        require(int(header["max_depth"]) == 10, "prefit max_depth is not 10")
        require([int(item) for item in header["widths"]] == list(WIDTHS), "prefit widths are not 2 4 8 16")
        require("verify_mode" not in (header.get("target") or {}), "prefit is not greedy")
        draft_text = self.logpart("draft", "00", "Capturing: bs=")
        captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", draft_text)}
        (out / "draft-captures.txt").write_text(draft_text)
        base.write_json(out / "draft-captures.json", sorted(captures))
        require_layer_cells(payload, captures)
        (out / "clear_tree_fit.json.sha256").write_text(f"{live[0]}  clear_tree_fit.json\n")
        rpd = self.container("draft", "bash", "-c",
                             'if [[ -f $1 ]]; then echo PRESENT; else echo ABSENT; fi',
                             "rpd-fit", self.fit_file("draft", "clear_tree_fit.rpd.json"))
        require(rpd.stdout.strip() == "ABSENT", "prefit wrote an RPD fit file")
        return live[0]

    def assert_fit_unchanged(self, digest):
        live = self.container("draft", "sha256sum", self.fit_file("draft")).stdout.split()
        require(live and live[0] == digest, "greedy fit file changed after it was installed")

    def stop_role(self, role, out):
        if role not in self.owned:
            return
        self.stop(role, self.owned[role], out)
        self.owned.pop(role, None)

    def client(self, row):
        number = row["trial"]
        out = RAW / number
        out.mkdir()
        dest = f"{self.work}/{number}"
        self.container("target", "bash", "-c",
                       'mkdir -p -- "$1" && rm -f -- "$1"/client.* "$1"/client.stdout',
                       "trial-dir", dest)
        draft_before = self.log_size("draft", self.draft_mode)
        target_before = self.log_size("target", self.target_mode)
        base.write_json(out / "log-offsets.json",
                        {"draft": draft_before, "target": target_before})
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}",
                f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh",
                number, str(row["concurrency"]), dest, row["dataset"]]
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
        draft_log = spill_path(out / "draft.log")
        self.copyout("draft", f"{self.work}/{number}/draft.log", draft_log)
        link_spill(out / "draft.log", draft_log)
        draft_slice = self.log_from("draft", self.draft_mode, draft_before)
        flush = self.log_from("target", self.target_mode, target_before)
        slice_path = spill_path(out / "draft-slice.log")
        slice_path.write_text(draft_slice)
        link_spill(out / "draft-slice.log", slice_path)
        flush_path = spill_path(out / "target-flush.txt")
        flush_path.write_text(flush)
        link_spill(out / "target-flush.txt", flush_path)
        paths = [path for path in out.glob("client.*.jsonl") if ".rescored." not in path.name]
        require(result.returncode == 0 and len(paths) == 1, f"trial {number} failed or JSONL missing")
        rows = load_jsonl(paths[0])
        require(len(rows) == int(row["items"]) and all(not item.get("error") for item in rows),
                f"trial {number}: not {row['items']}/{row['items']}")
        require(all(item.get("spec_fallback_ct") == 0 for item in rows), f"trial {number}: client fallback")
        accuracy = rescore_gsm8k(paths[0]) if row["dataset"] == "gsm8k" else None
        http_ok = re.findall(r'"POST /flush_cache(?:\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        ranks = [len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) for rank in ("0", "1")]
        require(http_ok == ["200"] and ranks == [1, 1], f"trial {number}: flush not confirmed")
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        counted = check_rounds(draft_slice, draft_log.read_text(encoding="utf-8", errors="replace"), rows, row)
        metrics.update(trial=number, group=row["group"], init_w=row["init_w"], label=row["label"],
                       scenario=row["scenario"], dataset=row["dataset"], accuracy=accuracy,
                       concurrency=int(row["concurrency"]), items=int(row["items"]), **counted)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} complete decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']} measured_rounds={counted['measured_rounds']} "
              f"k_mode={counted['k_mode']}", flush=True)
        return metrics

    def prefit(self):
        out = RAW / "00"
        out.mkdir()
        self.validate_argv("draft", "prefit", "prefit", "none", out / "parse-draft.txt")
        self.validate_argv("target", "prefit", "prefit", "none", out / "parse-target.txt")
        self.start("draft", "00", "prefit", "none", out)
        self.wait_draft("00", "prefit", None, True)
        self.start("target", "00", "prefit", "none", out)
        self.wait_prefit(out)
        digest = self.save_fit(out)
        for role in ("draft", "target"):
            target = spill_path(out / f"{role}.log")
            self.copyout(role, f"{self.work}/00/{role}.log", target)
            link_spill(out / f"{role}.log", target)
        print(f"prefit wrote one greedy fit {digest}", flush=True)
        return digest

    def ablation(self, digest):
        out = RAW / "reuse"
        out.mkdir()
        results = []
        first = True
        self.validate_argv("target", "reuse", "default", "none", out / "parse-target.txt")
        for row in trials():
            if "draft" in self.owned:
                self.stop_role("draft", out)
            init = init_arg(row["init_w"])
            self.validate_argv("draft", "reuse", row["group"], init, out / f"parse-draft-{row['trial']}.txt")
            self.start("draft", row["trial"], row["group"], init, out)
            self.wait_draft(row["trial"], row["group"], row["init_w"], False)
            if first:
                self.start("target", "reuse", "default", "none", out)
                self.wait_reuse_target(out, True)
                first = False
            else:
                self.assert_owner("target", self.owned["target"])
                self.wait_reuse_target(out, False)
            self.assert_fit_unchanged(digest)
            results.append(self.client(row))
            self.assert_fit_unchanged(digest)
        target_log = spill_path(RAW / "target.log")
        self.copyout("target", f"{self.work}/reuse/target.log", target_log)
        link_spill(RAW / "target.log", target_log)
        combined = spill_path(RAW / "draft.log")
        with combined.open("wb") as handle:
            for row in trials():
                handle.write((RAW / row["trial"] / "draft.log").read_bytes())
        link_spill(RAW / "draft.log", combined)
        return results

    def install_approved_fit(self):
        require(APPROVED_FIT.is_file(), "the 2026-12-11-a greedy fit is missing")
        require(base.sha_bytes(APPROVED_FIT) == EXPECTED_FIT_SHA,
                "the 2026-12-11-a greedy fit hash differs")
        out = RAW / "00"
        out.mkdir()
        dest = out / "clear_tree_fit.json"
        dest.write_bytes(APPROVED_FIT.read_bytes())
        require(base.sha_bytes(dest) == EXPECTED_FIT_SHA, "local approved fit copy differs")
        (out / "clear_tree_fit.json.sha256").write_text(
            f"{EXPECTED_FIT_SHA}  clear_tree_fit.json\n")
        remote = self.fit_file("draft")
        self.docker("draft", "cp", str(dest), f"{self.cfg['draft']['CONTAINER']}:{remote}")
        live = self.container("draft", "sha256sum", remote).stdout.split()
        require(live and live[0] == EXPECTED_FIT_SHA,
                "installed greedy fit differs from the approved file")
        print(f"installed approved greedy fit {EXPECTED_FIT_SHA}", flush=True)
        return EXPECTED_FIT_SHA

    def check_eagle_info(self):
        rel = "python/sglang/srt/speculative/eagle_info.py"
        local = base.sha_bytes(REPO / rel)
        remote = self.container(
            "target", "sha256sum", f"{self.cfg['target']['ROOT']}/{rel}"
        ).stdout.split()
        require(remote, "NPU eagle_info.py hash is missing")
        base.write_json(SYNC / "eagle-info.json", {"workspace": local, "npu": remote[0]})
        require(local == remote[0], "NPU eagle_info.py differs from the workspace")

    def run_all(self):
        self.check_eagle_info()
        self.verify_synced()
        digest = self.install_approved_fit()
        self.verify_synced()
        try:
            return self.ablation(digest)
        finally:
            self.assert_fit_unchanged(digest)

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


def rescore_gsm8k(source):
    """Grade one GSM8K JSONL locally. Accuracy is recorded, not a throughput gate."""
    script = TOOLS / "eval_spectre_gsm8k_serving.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--rescore-jsonl", str(source)],
        check=False, text=True, capture_output=True,
    )
    dest = source.with_name(f"{source.stem}.rescored{source.suffix}")
    log = source.parent / "rescore.txt"
    log.write_text(result.stdout + result.stderr)
    require(result.returncode == 0 and dest.is_file(), f"{source.parent.name} rescore failed")
    graded = load_jsonl(dest)
    kept = source.parent / "rescored.jsonl"
    dest.replace(kept)
    ok = [row for row in graded if not row.get("error")]
    correct = sum(1 for row in ok if row.get("answer_status") == "correct")
    accuracy = (correct / len(ok)) if ok else None
    return {
        "scored": len(ok),
        "correct": correct,
        "accuracy": accuracy,
        "invalid": sum(1 for row in ok if row.get("answer_status") == "invalid"),
        "truncated": sum(1 for row in ok if isinstance(row.get("finish_reason"), dict)
                         and row["finish_reason"].get("type") == "length"),
    }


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


def require_layer_cells(fit, captures):
    layers = {}
    for row in fit.get("layers") or []:
        if row.get("path") != "graph":
            continue
        layers[(int(row["w"]), int(row["g"]))] = int(row.get("n") or 0)
    missing = []
    for batch in (1, 2, 4):
        for width in WIDTHS:
            if (batch, width) not in captures:
                missing.append(f"batch {batch} width {width} was not captured")
            elif layers.get((width, batch), 0) < 1:
                missing.append(f"batch {batch} width {width} has no layer samples")
    require(not missing, "prefit layer cells incomplete: " + "; ".join(missing))


PIN_LINE = "[CLEAR] continuation gain ratio pinned at 1.0"


def flat_width(batch):
    return 8 if int(batch) == 1 else 4


def check_rounds(text, full_text, clients, row):
    if "wrote fit file" in text or "prefit started" in text or "need_prefit" in text:
        raise RuntimeError("fit file was written or a refill was requested during the trial")
    if "spec_shape_mismatch" in text or "spec_shape_mismatch" in full_text:
        raise RuntimeError("spec shape mismatch during the trial")
    if "[OPT] group lookahead fell back" in text or "[OPT] batch tree expand failed" in text:
        raise RuntimeError("lookahead fallback or batch tree expand failed")
    pins = full_text.count(PIN_LINE)
    require(pins == 0, "draft logged a pinned gain ratio")
    pinit = len(re.findall(r"top1 EMA p_init=", full_text))
    require(pinit == 0, "draft logged a top1 EMA init")
    paired = full_text.count(W_PGC_LINE)
    require(paired == 0, f"width paired gain line logged {paired} times")
    calibrations = full_text.count(W_CPG_LINE)
    if row["group"] == "wcpg":
        require(calibrations == 1, f"width child-scored paired gain line logged {calibrations} times")
    else:
        require(row["group"] == "default", f"unknown group {row['group']}")
        require(calibrations == 0, "default draft logged width child-scored paired gain")
    ids = formal_ids(clients)
    require(len(ids) == len(clients), "formal response ids are missing or duplicated")
    classes = {"formal": [], "mixed": [], "unmatched": []}
    ordered = []
    for record in load_rounds(text):
        ordered.append(record)
        kind = classify(record, ids)
        classes[kind].append(record)
        reasons = record.get("exclude_reason") or []
        if kind != "unmatched" and isinstance(reasons, list) and "target_fallback" in reasons:
            raise RuntimeError(f"target fallback in round {record.get('rpc_seq')}")
    owned = [record for record in classes["formal"] if not record.get("excluded") and record.get("prefit") is None]
    require(owned, "no formal d_round after dropping warmup and excluded rounds")
    indexes, _seen = committed_indexes(ordered)
    buckets = kv_buckets()
    null_kv = mismatch_kv = quiet = 0
    gains = []
    wcpg_g = []
    wcpg_by = {}
    solve_failed = 0
    windowed = []
    for record in owned:
        seq = record.get("rpc_seq")
        estimator = record.get("policy_estimator")
        if row["group"] == "wcpg" and estimator in ("w_cpg", "mixed"):
            require(record.get("gain_ratio") is None, f"round {seq} still has a gain_ratio")
            require(not carries_top1(record) and not carries_wpgc(record),
                    f"round {seq} carries top1 EMA or w_pgc")
            if estimator == "w_cpg":
                if seed_only_uncommitted(record):
                    pass
                else:
                    batch = record.get("b")
                    require(type(batch) is int and batch >= 1, f"round {seq} batch is not a positive integer")
                    width = flat_width(batch)
                    expect_pairs = indexes.get(id(record), TRACE_ROUNDS) < TRACE_ROUNDS
                    parsed, reason = committed_wcpg(record, width, expect_pairs)
                    require(parsed is not None, f"round {seq} w_cpg {reason}")
                    samples, gamma, failed, _before = parsed
                    if failed:
                        solve_failed += 1
                    wcpg_by.setdefault(width, []).append(samples)
                    wcpg_g.append(gamma)
            else:
                require(not carries_wcpg(record), f"round {seq} mixed round carries w_cpg")
        elif row["group"] == "wcpg":
            require(estimator == "none", f"round {seq} policy_estimator {estimator} is outside the W-CPG run")
            ratio = record.get("gain_ratio")
            require(type(ratio) in (int, float) and math.isfinite(float(ratio)),
                    f"round {seq} has no finite gain_ratio")
            require(not carries_top1(record) and not carries_wpgc(record) and not carries_wcpg(record),
                    f"round {seq} non-w_cpg round carries learning data")
        else:
            require(estimator in ("gamma", "none"), f"round {seq} policy_estimator {estimator}")
            require(not carries_top1(record) and not carries_wpgc(record) and not carries_wcpg(record),
                    f"round {seq} recorded paired gain or top1 EMA")
            ratio = record.get("gain_ratio")
            require(type(ratio) in (int, float) and math.isfinite(float(ratio)),
                    f"round {seq} has no finite gain_ratio")
            if estimator == "gamma":
                gains.append(float(ratio))
        require("width_kv" in record, f"round {record.get('rpc_seq')} has no width_kv field")
        kv = record.get("width_kv")
        if kv is None:
            null_kv += 1
        else:
            max_ell = record.get("max_ell")
            recomputed = width_kv_bucket(max_ell, buckets) if type(max_ell) is int and type(kv) is int else None
            if kv != recomputed:
                mismatch_kv += 1
        if record.get("w_kind") is None:
            quiet += 1
            continue
        if record.get("w") is None or record.get("b") is None:
            raise RuntimeError(f"round {record.get('rpc_seq')} has a partial null width record")
        require(type(record.get("b")) is int and record["b"] >= 1,
                f"round {record.get('rpc_seq')} batch is not a positive integer")
        require(record.get("w") in ALLOWED_W, f"round {record.get('rpc_seq')} width {record.get('w')}")
        windowed.append(record)
    require(windowed, "no formal rounds grew a window")
    traces = sum(1 for record in load_rounds(full_text) if "top1_ema_trace" in record)
    require(traces == 0, f"draft recorded {traces} EMA traces")
    if row["group"] == "wcpg":
        opened = opening_widths(ordered)
        require(opened, "no committed width in the trial slice")
        for width, before in opened.items():
            require(fresh_width(before), f"width {width} did not start at gamma 1")
        require(samples_advanced(wcpg_by),
                "width child-scored paired gain samples did not advance within a width")
        traced, plain, trace_errs = trace_cutoff(ordered)
        require(not trace_errs, "; ".join(trace_errs))
    else:
        traced = plain = 0
        require(any(ratio < 1.0 for ratio in gains), "default formal rounds never went below gain 1")
    modes = {}
    for record in windowed:
        mode = record.get("k_mode")
        modes[str(mode)] = modes.get(str(mode), 0) + 1
        expect = flat_width(record["b"])
        require(record.get("w_kind") == "ordinary", f"round {record.get('rpc_seq')} w_kind {record.get('w_kind')}")
        require(record.get("w") == expect,
                f"round {record.get('rpc_seq')} width {record.get('w')} for b={record.get('b')}")
        rows = record.get("e_rid") if isinstance(record.get("e_rid"), dict) else {}
        for item in rows.values():
            if not isinstance(item, dict):
                continue
            cap = item.get("depth_cap")
            got = item.get("depth")
            if cap is not None and got is not None:
                require(int(got) <= int(cap), f"round {record.get('rpc_seq')} depth {got} exceeds {cap}")
    value = modes.get("value", 0)
    require(value > len(windowed) - value, f"k_mode is not mostly value: {modes}")
    kinds = sorted({str(record.get("w_kind")) for record in windowed})
    pairs = load_pairs(text)
    require(not pairs, "frozen run recorded d_wpair")
    return {"measured_rounds": len(owned), "windowed_rounds": len(windowed),
            "quiet_rounds": quiet, "width_kv_null": null_kv, "width_kv_mismatch": mismatch_kv,
            "mixed_rounds": len(classes["mixed"]), "formal_rounds": len(classes["formal"]),
            "k_mode": modes, "w_kind": kinds, "wpair_rows": len(pairs),
            "gain_min": None if not gains else min(gains),
            "gain_max": None if not gains else max(gains),
            "pin_count": pins, "pinit_count": pinit, "trace_count": traces,
            "wcpg_line_count": calibrations,
            "wpgc_line_count": paired,
            "wcpg_solve_failed": solve_failed,
            "wcpg_traced_commits": traced,
            "wcpg_plain_commits": plain,
            "wcpg_gamma_first": None if not wcpg_g else wcpg_g[0],
            "wcpg_gamma_last": None if not wcpg_g else wcpg_g[-1],
            "wcpg_n_by_width": {
                str(width): {"first": rows[0], "last": rows[-1]}
                for width, rows in sorted(wcpg_by.items())
            },
            **depth_cap_stats(owned)}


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
            driver.check_eagle_info()
            driver.sync()
            driver.verify_synced()
        elif args.step == "restore":
            driver.restore_shared()
        else:
            out = RAW / "reuse"
            try:
                report = driver.run_all()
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
            for name in ("table_metrics.py", "accept.py", "seal.py"):
                result = subprocess.run([sys.executable, "-B", str(TOOLS / name)], check=False)
                require(result.returncode == 0, f"{name} exited {result.returncode}")
            print("one width child-scored paired gain trial finished", flush=True)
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
