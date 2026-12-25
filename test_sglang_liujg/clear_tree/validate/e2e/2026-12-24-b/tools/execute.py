#!/usr/bin/env python3
"""Interleave the main-table ClearTree and OPT-Tree servers and run the repeat cells."""
import argparse
import csv
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from staging import META, RAW, SYNC, StagingDriver, base, require
from supervisor_base import REPO, TOOLS, guard_output
from table_metrics import W_CPG_LINE, W_PGC_LINE, load_jsonl
from trial_accept import (
    EXPECTED_NTPB, KS_TEXT, WIDTHS, WIDTH_TEXT, CellFault, check_cell, switch_line,
)
from warmup_logs import S_CAP, WARMUP_COMPLETE, WARMUP_LOG, startup_error

KS = "2,4,8,16,32,64"
OPT = META["opt_tree"]
CLEAR_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
OPT_READY = (f"[OPT] Draft scheduler ready width={OPT['width']} max_depth={OPT['max_depth']} "
             f"tau={OPT['draft_tau']}")
ALGORITHM = {"main": "CLEAR_TREE_REMOTE", "opt": "OPT_TREE_REMOTE"}
# Five planned starts per segment (C, OO, CC, OO, C) plus three spares.
MAX_TARGET_STARTS = 8
# Every fresh NPU Target captures batch 1/2/4, which takes more than ten minutes.
START_SECONDS = 3600
FATAL = re.compile(r"Target verify graph warmup skipped|Scheduler hit an exception|"
                   r"Traceback [(]most recent call last[)]|[Cc]apture (cuda|npu) graph failed")
# Root is full. Bulky logs live here and are linked back into raw/.
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-24-b")


def spill_path(dest):
    target = SPILL / dest.relative_to(RAW)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def link_spill(dest, target):
    if dest.is_symlink():
        dest.unlink()
    dest.symlink_to(target)


def fresh_name(root, name):
    """name, or name-2, name-3 ... so that a resumed run keeps earlier evidence."""
    number, candidate = 1, name
    while (root / candidate).exists():
        number += 1
        candidate = f"{name}-{number}"
    return candidate


def set_aside(path):
    """Keep an interrupted cell and its spilled logs under a new name."""
    kept = path.with_name(fresh_name(path.parent, f"{path.name}-interrupted"))
    path.rename(kept)
    spilled = SPILL / path.relative_to(RAW)
    if spilled.exists():
        moved = SPILL / kept.relative_to(RAW)
        spilled.rename(moved)
        for link in [item for item in kept.iterdir() if item.is_symlink()]:
            link_spill(link, moved / Path(os.readlink(link)).name)


class Driver(StagingDriver):
    def __init__(self):
        super().__init__()
        self.owned = {}
        self.draft_mode = None
        self.target_mode = None
        self.target_group = None
        self.target_starts = 0
        self.consecutive_b = 0
        self.fit_saved = None
        self.apply_model(META["models"][0])

    def apply_model(self, model):
        self.model = model
        self.segment = model["id"]
        self.ranks = tuple(str(rank) for rank in range(int(model["tp"])))
        self.fit_saved = None
        self.target_starts = 0
        self.consecutive_b = 0
        self.cfg["draft"].update(MODEL=model["draft_model"], DEVICE="0",
                                 MM=model.get("draft_mm") or "", TP="1")
        self.cfg["target"].update(MODEL=model["target_model"], DEVICE=model["target_device"],
                                  MM="ascend_attn", TP=str(model["tp"]))
        (RAW / self.segment).mkdir(parents=True, exist_ok=True)

    def trials(self):
        return [row for row in META["trials"] if row["segment"] == self.segment]

    def cell(self, name):
        path = RAW / self.segment / str(name)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def mode_of(self, name):
        return f"{self.segment}/{name}"

    def fit_file(self, role):
        return f"{self._root(role)}/clear_tree_fit.json"

    # ---- launch ----

    def launch_argv(self, role, group, action):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT", "TP", "MM")}
        vals.update(self.shared, PARSER_DIR=self.work)
        script = "server.sh"
        if group == "opt":
            script = "server-opt.sh"
            vals.update(OPT_WIDTH=OPT["width"], OPT_TAU=OPT[f"{role}_tau"])
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()),
                "bash", f"{self.work}/{script}", role, action]

    def validate_argv(self, role, group, dest):
        result = self.container(role, *self.launch_argv(role, group, "parse"), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0, f"{role} {group} server settings parser failed")
        draft = role == "draft"
        expected = dict(role=role, depth="10", steps="10", cuda_graph_bs="1,2,4", page="1" if draft else "128",
                        attention_backend="triton" if draft else "ascend",
                        mm_attention_backend=self.cfg[role]["MM"] or "None")
        if group == "opt":
            width = int(OPT["width"])
            expected.update(width=width, tau=OPT[f"{role}_tau"], topk=width, verify="greedy",
                            draft_tokens=width if draft else width + 1, max_running="4",
                            device="cuda" if draft else "npu", tp=self.cfg[role]["TP"],
                            mem="0.6" if draft else "0.8")
        else:
            expected.update(capacity="64" if draft else "65", widths=KS, ks=KS)
        missing = {f"{key} {value}" for key, value in expected.items()} - set(result.stdout.splitlines())
        require(not missing, f"{role} {group} resolved settings differ from the main table: {sorted(missing)}")

    def start(self, role, group, mode, out):
        for attempt in range(24):
            try:
                self.precheck(role, out / f"precheck-{role}.txt")
                break
            except RuntimeError:
                if attempt == 23:
                    raise
                time.sleep(5)
        if role == "draft":
            self.draft_mode = mode
        else:
            self.target_mode = mode
        work = f"{self.work}/{mode}"
        self.container(role, "mkdir", "-p", work)
        command = shlex.join(self.launch_argv(role, group, "serve"))
        shell = ('read -r stat < "/proc/$$/stat" && fields=${stat##*) } && '
                 'read -r -a proc <<< "$fields" && '
                 f'printf "%s %s\\n" "$$" "${{proc[19]}}" > {shlex.quote(work + "/leader.pid")} && '
                 f'exec {command} > {shlex.quote(work + "/" + role + ".log")} 2>&1')
        self.docker(role, "exec", "-d", self.cfg[role]["CONTAINER"], "setsid", "--wait", "bash", "-c", shell)
        self.owned[role] = self.discover_owner(role, mode)
        base.write_json(out / f"{role}-identity.json", self.owned[role])
        print(f"{mode} {group} {role} launched; own host pid {self.owned[role]['pid']}", flush=True)

    def log_size(self, role, mode):
        return int(self.container(role, "stat", "-c", "%s", f"{self.work}/{mode}/{role}.log").stdout)

    def log_from(self, role, mode, offset):
        script = 'tail -c +$(( $1 + 1 )) -- "$2"'
        return self.container(role, "bash", "-c", script, "log-from", str(offset),
                              f"{self.work}/{mode}/{role}.log").stdout

    def wait_until(self, role, mode, ready, seconds):
        last = None
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.assert_owner(role, self.owned[role])
            if ready():
                return
            size = self.log_size(role, mode)
            if size != last:
                print(f"{mode} {role} log {size} bytes", flush=True)
                last = size
            time.sleep(20)
        raise RuntimeError(f"{mode} {role} readiness deadline exceeded")

    # ---- readiness ----

    def draft_text(self, mode):
        return self.logpart("draft", mode,
                            "Draft scheduler ready|ablation switches|top1 EMA p_init=|"
                            "width-wise paired gain calibration|"
                            "width-wise child-scored paired gain|no fit file|stashed fit file|"
                            "does not match|wrote fit file|prefit started|need_prefit|spec_shape_mismatch|"
                            "smart rule |installed |ntpb_options=|server_args=")

    def clear_draft_ready(self, mode):
        text = self.draft_text(mode)
        lines = text.splitlines()
        if "prefit started" in text or "need_prefit" in text or "wrote fit file" in text:
            raise RuntimeError(f"{mode} draft requested or wrote a fit")
        if "spec_shape_mismatch" in text:
            raise CellFault("B", f"{mode} spec_shape_mismatch")
        switches = [line for line in lines if "ablation switches" in line]
        if any(switch_line("main") not in line for line in switches):
            raise CellFault("B", f"{mode} draft ablation switch line differs")
        if "server_args=" in text and (WIDTH_TEXT not in text or KS_TEXT not in text):
            raise CellFault("B", f"{mode} draft width or K candidates differ")
        options = re.findall(r"ntpb_options=(\[[^\]]*\])", text)
        if any(item != EXPECTED_NTPB for item in options):
            raise CellFault("B", f"{mode} draft ntpb_options is not {EXPECTED_NTPB}")
        if "top1 EMA p_init=" in text or W_PGC_LINE in text or "[CLEAR] smart rule budget=" in text:
            raise CellFault("B", f"{mode} draft logged a switch this run does not set")
        calibrations = text.count(W_CPG_LINE)
        if calibrations > 1:
            raise CellFault("B", f"{mode} width child-scored paired gain line repeated")
        stashed = f"stashed fit file {self.fit_file('draft')} for the Target header check"
        return bool(calibrations == 1 and switches and options and CLEAR_READY in text and stashed in text
                    and "does not match" not in text and self.ready_http("draft"))

    def opt_draft_ready(self, mode):
        text = self.draft_text(mode)
        if "spec_shape_mismatch" in text:
            raise CellFault("B", f"{mode} spec_shape_mismatch")
        ready = [line for line in text.splitlines() if "Draft scheduler ready" in line]
        if any(OPT_READY not in line for line in ready):
            raise CellFault("B", f"{mode} OPT-Tree draft ready line differs")
        return bool(ready) and self.ready_http("draft")

    def wait_draft(self, group, mode, out):
        ready = self.opt_draft_ready if group == "opt" else self.clear_draft_ready
        try:
            self.wait_until("draft", mode, lambda: ready(mode), START_SECONDS)
        except RuntimeError as exc:
            if "deadline" in str(exc) or "no longer the live" in str(exc):
                raise CellFault("B", f"{mode} draft did not become ready: {exc}") from exc
            raise
        if group == "opt":
            # ClearTree's Draft is checked through its log lines, as in the main-table runs.
            self.check_server_info("draft", group, out)

    def check_server_info(self, role, group, out):
        """Read the running server's settings instead of trusting the launch line."""
        url = f"http://{self.shared['HTTP_ADDR']}:{self.cfg[role]['HTTP_PORT']}/server_info"
        result = self.container(role, "curl", "-s", "--max-time", "30", url, check=False)
        require(result.returncode == 0, f"{role} server_info is unavailable")
        info = json.loads(result.stdout)
        base.write_json(out / f"{role}-server-info.json", info)
        draft = role == "draft"
        expected = dict(speculative_algorithm=ALGORITHM[group], model_path=self.cfg[role]["MODEL"],
                        tp_size=int(self.cfg[role]["TP"]), page_size=1 if draft else 128,
                        max_running_requests=4, speculative_num_steps=10,
                        attention_backend="triton" if draft else "ascend",
                        mem_fraction_static=0.6 if draft else 0.8)
        if group == "opt":
            width = int(OPT["width"])
            expected.update(opt_tree_role=role, opt_tree_width=width, opt_tree_tau=OPT[f"{role}_tau"],
                            opt_tree_max_depth=OPT["max_depth"], speculative_eagle_topk=width,
                            speculative_num_draft_tokens=width if draft else width + 1)
        else:
            expected.update(clear_tree_role=role, speculative_num_draft_tokens=65)
        wrong = {key: info.get(key) for key, value in expected.items() if info.get(key) != value}
        require(not wrong, f"{role} {group} server_info differs: {wrong}")

    def fit_states(self, text):
        found = {}
        for line in text.splitlines():
            prefix, sep, payload = line.partition("[CLEAR fit_state]")
            if not sep:
                continue
            rank = re.search(r"\bTP(\d+)\]", prefix)
            found[rank.group(1) if rank else "0"] = json.JSONDecoder().raw_decode(payload.lstrip())[0]
        return found

    def wait_target(self, group, mode, out):
        def ready():
            self.assert_owner("draft", self.owned["draft"])
            text = self.logpart("target", mode, "CLEAR fit_state|prefit started|wrote fit file|Capturing: bs=|"
                                                "Scheduler hit an exception|Traceback |"
                                                + WARMUP_LOG + "|spec_shape_mismatch")
            lines = [line for line in text.splitlines() if "server_args=ServerArgs(" not in line]
            if any("spec_shape_mismatch" in line for line in lines):
                raise RuntimeError("spec shape mismatch while the Target started")
            fatal = next((line for line in lines if FATAL.search(line)), None)
            if fatal is None and group == "main":
                fatal = next((line for line in lines if startup_error(line)), None)
            if fatal is not None:
                raise RuntimeError(f"Target startup error: {fatal[:200]}")
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            completed = [match for line in lines if (match := WARMUP_COMPLETE.match(line))]
            if group == "main":
                if "prefit started" in text or "wrote fit file" in text:
                    raise RuntimeError("Target started a prefit or wrote a fit")
                states = self.fit_states(text)
                if not all(states.get(rank, {}).get("state") == "ready"
                           and states.get(rank, {}).get("reason") == "ready" for rank in self.ranks):
                    return False
            if len(completed) != 1 or not {1, 2, 4} <= {batch for batch, _ in captures}:
                return False
            if not self.ready_http("target"):
                return False
            if group == "main":
                receipt = clear_warmup_receipt(lines, completed[0], captures, self.ranks)
            else:
                receipt = dict(baked=int(completed[0][1]), tree=int(completed[0][2]),
                               elapsed_ms=float(completed[0][3]))
                require((receipt["baked"], receipt["tree"]) == (0, OPT["warmup_tree"]),
                        f"unexpected OPT-Tree Target graph warmup: {receipt}")
            (out / "target-warmup.txt").write_text(text)
            base.write_json(out / "target-warmup.json", receipt)
            base.write_json(out / "target-captures.json", sorted(captures))
            return True

        self.wait_until("target", mode, ready, START_SECONDS)
        self.check_server_info("target", group, out)

    # ---- fit ----

    def install_fit(self):
        """Place the main-table fit on Draft. OPT-Tree does not read it, so it stays for the whole segment."""
        source, expect = Path(self.model["fit_source"]), self.model["fit_sha256"]
        require(source.is_file() and base.sha_bytes(source) == expect, f"{self.segment} fit source is missing or changed")
        payload = json.loads(source.read_text())
        header = payload["header"]
        require([int(item) for item in header["widths"]] == list(WIDTHS)
                and [int(item) for item in header["ks"]] == list(WIDTHS)
                and int(header["max_depth"]) == 10
                and "verify_mode" not in (header.get("target") or {})
                and payload.get("plan", {}).get("fingerprint") == self.model["fit_fingerprint"],
                f"{self.segment} fit header differs from the main table")
        local = self.cell("00") / "clear_tree_fit.json"
        local.write_bytes(source.read_bytes())
        staged = f"{self.work}/reused-{self.segment}-clear_tree_fit.json"
        self.docker("draft", "cp", str(local), f"{self.cfg['draft']['CONTAINER']}:{staged}")
        script = ('set -euo pipefail; [[ ! -e $2 && ! -L $2 ]]; cp -a -- "$1" "$2"; '
                  'sha=$(sha256sum -- "$2" | awk \'{print $1}\'); [[ $sha == "$3" ]]')
        result = self.container("draft", "bash", "-c", script, "place-fit", staged,
                                self.fit_file("draft"), expect, check=False)
        require(result.returncode == 0, f"could not install the {self.segment} fit on Draft")
        self.fit_saved = local
        print(f"{self.segment} installed greedy fit {expect}", flush=True)

    def assert_fit_unchanged(self):
        require(self._digest("draft", self.fit_file("draft")) == self.model["fit_sha256"],
                "greedy fit file changed after it was installed")

    def archive_fits(self, label):
        self.archive_prior_fits(fresh_name(SYNC / "prior-fits", label))

    # ---- stop ----

    def stop_role(self, role, out):
        if role in self.owned:
            self.stop(role, self.owned[role], out)
            self.owned.pop(role, None)

    def stop_draft(self):
        if "draft" in self.owned:
            self.stop_role("draft", RAW / self.draft_mode)

    def stop_target(self):
        if "target" not in self.owned:
            return
        out = RAW / self.target_mode
        self.stop_role("target", out)
        log = spill_path(out / "target.log")
        self.copyout("target", f"{self.work}/{self.target_mode}/target.log", log)
        link_spill(out / "target.log", log)
        self.target_group = None

    def target_alive(self):
        if "target" not in self.owned:
            return False
        try:
            self.assert_owner("target", self.owned["target"])
        except RuntimeError:
            return False
        return self.ready_http("target")

    # ---- one cell ----

    def run_cell(self, row, name):
        """One cold Draft and one client pass. The Target restarts only when the method changes."""
        group = row["group"]
        out = self.cell(name)
        mode = self.mode_of(name)
        self.stop_draft()
        if self.target_group != group or not self.target_alive():
            self.stop_target()
        self.validate_argv("draft", group, out / "parse-draft.txt")
        self.start("draft", group, mode, out)
        self.wait_draft(group, mode, out)
        if "target" not in self.owned:
            if self.target_starts >= MAX_TARGET_STARTS:
                raise RuntimeError(f"Target already started {MAX_TARGET_STARTS} times in this segment")
            self.target_starts += 1
            label = fresh_name(RAW / self.segment, f"target-{self.target_starts}")
            target_out = self.cell(label)
            self.validate_argv("target", group, target_out / "parse-target.txt")
            self.start("target", group, self.mode_of(label), target_out)
            self.target_group = group
            self.wait_target(group, self.mode_of(label), target_out)
        self.assert_fit_unchanged()
        metrics = self.client(row, name)
        self.assert_fit_unchanged()
        return metrics

    def client(self, row, name):
        out = self.cell(name)
        dest = f"{self.work}/{self.mode_of(name)}"
        self.container("target", "bash", "-c", 'mkdir -p -- "$1" && rm -f -- "$1"/client.*', "trial-dir", dest)
        target_before = self.log_size("target", self.target_mode)
        base.write_json(out / "log-offsets.json",
                        {"draft": self.log_size("draft", self.draft_mode), "target": target_before})
        args = ["env", f"CT_HTTP_ADDR={self.shared['HTTP_ADDR']}",
                f"CT_HTTP_PORT={self.cfg['target']['HTTP_PORT']}",
                f"CT_CLIENT_DIR={self.work}/client", "bash", f"{self.work}/run-client.sh",
                name, str(row["concurrency"]), dest, row["dataset"], str(row["items"])]
        print(f"trial {name} {row['label']} started", flush=True)
        result = self.container("target", "bash", "-c",
                                f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1",
                                capture=False, check=False)
        (out / "exit-code.txt").write_text(f"{result.returncode}\n")
        self.pull_client(name, dest, out)
        draft_log = spill_path(out / "draft.log")
        self.copyout("draft", f"{self.work}/{self.draft_mode}/draft.log", draft_log)
        link_spill(out / "draft.log", draft_log)
        flush = self.log_from("target", self.target_mode, target_before)
        flush_path = spill_path(out / "target-flush.txt")
        flush_path.write_text(flush)
        link_spill(out / "target-flush.txt", flush_path)
        paths = list(out.glob("client.*.jsonl"))
        if result.returncode != 0 or len(paths) != 1:
            raise CellFault("B", f"trial {name} failed or JSONL missing")
        rows = load_jsonl(paths[0])
        if len(rows) != int(row["items"]) or any(item.get("error") for item in rows):
            raise CellFault("B", f"trial {name}: not {row['items']}/{row['items']}")
        if any(item.get("spec_fallback_ct") != 0 for item in rows):
            raise CellFault("B", f"trial {name}: client fallback")
        http_ok = re.findall(r'"POST /flush_cache(?:\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        rank_ok = all(len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) == 1
                      for rank in self.ranks)
        if http_ok != ["200"] or not rank_ok:
            raise CellFault("B", f"trial {name}: flush not confirmed")
        text = draft_log.read_text(encoding="utf-8", errors="replace")
        if "spec_shape_mismatch" in text or "spec_shape_mismatch" in flush:
            raise CellFault("B", f"trial {name}: spec_shape_mismatch")
        if row["group"] == "opt":
            counted = check_opt_cell(rows)
        else:
            counted = check_cell(text, rows, dict(row, trial=name), draft_log, paths[0],
                                 out / "check_wcpg_widths.json")
        metrics = dict(csv_metrics(paths[0].with_suffix(".csv")), trial=name, segment=self.segment,
                       group=row["group"], config=row["config"], dataset=row["dataset"],
                       concurrency=int(row["concurrency"]), items=int(row["items"]),
                       output_tokens=sum(int(item["completion_tokens"]) for item in rows),
                       target_start=self.target_starts, **counted)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {name} {metrics['verdict']} decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']} mal={metrics['mal']}", flush=True)
        return metrics

    def pull_client(self, name, dest, out):
        pull = f"{self.work}/pull-{self.segment}-{name}"
        self.host("target", ["rm", "-rf", pull], label=f"clear {name} pull directory")
        self.host("target", ["mkdir", "-p", pull], label=f"{name} pull directory")
        self.docker("target", "cp", f"{self.cfg['target']['CONTAINER']}:{dest}/.", pull)
        self.run(["scp", "-r", *self.ssh, f"{self.remote}:{pull}", str(out.parent)],
                 label="trial artifact copy", capture=False)
        local = out.parent / Path(pull).name
        for item in local.iterdir():
            spilled = spill_path(out / item.name)
            # Workspace raw/ and the spill disk are different filesystems.
            shutil.move(str(item), str(spilled))
            link_spill(out / item.name, spilled)
        local.rmdir()

    # ---- segment ----

    def finished(self, name):
        path = RAW / self.segment / name / "metrics.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def voided(self, name):
        return (RAW / self.segment / name / "void.json").is_file()

    def slot(self, row):
        """Run one position. A voided cell is rerun once at once, so the order is kept."""
        for name in (row["trial"], f"{row['trial']}r"):
            if (kept := self.finished(name)) is not None:
                print(f"trial {name} already finished, skipping", flush=True)
                return kept
            if self.voided(name):
                continue
            path = RAW / self.segment / name
            if path.exists():
                # An interrupted attempt. Keep it aside and start the cell again.
                set_aside(path)
            try:
                metrics = self.run_cell(row, name)
            except CellFault as exc:
                self.void(row, name, str(exc))
                self.consecutive_b += 1
                if self.consecutive_b >= 3:
                    raise RuntimeError("three consecutive voided cells") from exc
                continue
            self.consecutive_b = 0
            return metrics
        return None

    def void(self, row, name, message):
        dest = self.cell(name)
        base.write_json(dest / "void.json", dict(trial=name, segment=self.segment, config=row["config"],
                                                 verdict=f"作废：{message}", tier="B"))
        print(f"{self.segment} trial {name} void: {message}", flush=True)
        try:
            log = spill_path(dest / "draft.log")
            self.copyout("draft", f"{self.work}/{self.mode_of(name)}/draft.log", log)
            link_spill(dest / "draft.log", log)
        except (RuntimeError, OSError) as exc:
            print(f"trial {name} draft log was not copied: {exc}", flush=True)

    def segment_done(self):
        return all(self.finished(row["trial"]) or self.finished(f"{row['trial']}r")
                   or self.voided(f"{row['trial']}r") for row in self.trials())

    def run_segment(self):
        require((SYNC / "sync-complete.txt").is_file(), "run the sync step first")
        # An interrupted run may have left the installed fit behind, so move fits before the check.
        self.archive_fits(self.segment)
        self.verify_synced()
        self.install_fit()
        try:
            for row in self.trials():
                self.slot(row)
        finally:
            self.stop_draft()
            self.stop_target()
            self.archive_fits(f"{self.segment}-closed")

    def run_all(self):
        self.check_eagle_info()
        complete = True
        for model in META["models"]:
            self.apply_model(model)
            if self.segment_done():
                continue
            try:
                self.run_segment()
            except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                name = fresh_name(RAW / self.segment, "segment-stop.txt")
                (RAW / self.segment / name).write_text(f"{type(exc).__name__}: {exc}\n")
                print(f"segment {self.segment} stopped: {exc}", flush=True)
                if self.owned:
                    # Never start another model while one of our servers may still be up.
                    raise
            complete = self.segment_done() and complete
        return complete

    def check_eagle_info(self):
        rel = "python/sglang/srt/speculative/eagle_info.py"
        remote = self._digest("target", f"{self.cfg['target']['ROOT']}/{rel}")
        require(base.sha_bytes(REPO / rel) == remote, "NPU eagle_info.py differs from the workspace")

    def cleanup(self):
        errors = []
        for role in ("draft", "target"):
            try:
                self.stop_role(role, SYNC)
            except (RuntimeError, OSError) as exc:
                errors.append(f"{role} stop: {exc}")
        for role in base.ROLES:
            try:
                self.precheck(role, SYNC / f"postcheck-{role}.txt")
            except (RuntimeError, OSError) as exc:
                errors.append(f"{role} postcheck: {exc}")
        require(not errors, "; ".join(errors))


def check_opt_cell(rows):
    accepted = [item.get("spec_accept_token_num") for item in rows]
    if any(value is None for value in accepted) or sum(accepted) <= 0:
        raise CellFault("B", "OPT-Tree accepted no draft tokens or did not report them")
    return {"verdict": "通过", "tier": "pass", "reasons": []}


def csv_metrics(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 1, f"expected one CSV row in {path.name}")
    names = {"decode_tok_s": "Decode tok/s", "output_tok_s": "Output tok/s (wall)",
             "mal": "Accept Length (weighted)", "accepted_per_verify": "Accepted Draft per Verify"}
    require(all(rows[0].get(name) for name in names.values()), f"missing metrics in {path.name}")
    return {key: float(rows[0][name]) for key, name in names.items()}


def clear_warmup_receipt(lines, complete, captures, ranks):
    geometry = [match for line in lines if (match := S_CAP.search(line))]
    require(len(geometry) == len(ranks) and {match[1] for match in geometry} == set(ranks),
            "missing or duplicate per-rank Target S_cap geometry")
    parsed = [(int(match[2]), json.loads(match[3])) for match in geometry]
    cap, buckets = parsed[0]
    require(all(item == (cap, buckets) for item in parsed), "Target ranks disagree on S_cap geometry")
    require(cap == max(base.BUCKETS) and buckets == list(base.BUCKETS),
            "Target S_cap buckets differ from the planned FIT geometry")
    shapes = sorted((batch, ntpb) for batch, ntpb in captures if ntpb > 1)
    baked, tree, elapsed_ms = int(complete[1]), int(complete[2]), float(complete[3])
    require(baked == 0 and tree == len(shapes) * len(buckets) and math.isfinite(elapsed_ms) and elapsed_ms > 0,
            f"unexpected Target graph warmup: baked={baked}, tree={tree}, shapes={len(shapes)}")
    return dict(baked=baked, tree=tree, elapsed_ms=elapsed_ms, s_cap=cap, buckets=buckets, verify_shapes=shapes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("setup", "sync", "run", "restore"))
    args = parser.parse_args()
    for sig in (base.signal.SIGTERM, base.signal.SIGINT):
        base.signal.signal(sig, base.interrupted)
    try:
        guard_output()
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
            try:
                complete = driver.run_all()
            finally:
                driver.cleanup()
            subprocess.run([sys.executable, "-B", str(TOOLS / "compare.py")], check=True)
            require(complete, "not every cell finished; run again to resume, or restore to end the session")
            driver.restore_shared()
            subprocess.run([sys.executable, "-B", str(TOOLS / "seal.py")], check=True)
            print("ClearTree and OPT-Tree repeats finished", flush=True)
    except (RuntimeError, OSError, ValueError, KeyError, KeyboardInterrupt, subprocess.SubprocessError) as exc:
        print(f"{args.step}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
