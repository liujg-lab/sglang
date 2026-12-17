#!/usr/bin/env python3
"""Reuse one greedy fit per model pair, then run the SMART and mismatch cells."""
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

from select_cells import (
    TABLE4, by_base, c1_base, c1_slots, c4_base, c4_slots, expand_c1, expand_c4,
    geo_choice, grid_cells, pick, retest_pool, round2,
)
from staging import META, RAW, SYNC, StagingDriver, base, require
from supervisor_base import REPO, TOOLS, guard_output
from table_metrics import W_CPG_LINE, W_PGC_LINE, load_jsonl
from trial_accept import (
    EXPECTED_NTPB, KS_TEXT, WIDTHS, WIDTH_TEXT, CellFault, check_cell, switch_line,
)
from warmup_logs import S_CAP, WARMUP_COMPLETE, WARMUP_LOG, startup_error

KS = "2,4,8,16,32,64"
DRAFT_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
# Root is full. Bulky logs live here and are linked back into raw/.
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-17-b")


def spill_path(dest):
    target = SPILL / dest.relative_to(RAW)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def link_spill(dest, target):
    dest.symlink_to(target)


def init_arg(value):
    return "none" if value is None else str(int(value))


class Driver(StagingDriver):
    def __init__(self):
        super().__init__()
        self.owned = {}
        self.attempted = set()
        self.draft_mode = None
        self.target_mode = None
        self.fit_saved = None
        self.segment = None
        self.ranks = ("0",)
        self.apply_model(META["models"][0])

    def apply_model(self, model):
        self.model = model
        self.segment = model["id"]
        self.ranks = tuple(str(rank) for rank in range(int(model["tp"])))
        self.fit_saved = None
        self.cfg["draft"]["MODEL"] = model["draft_model"]
        self.cfg["draft"]["DEVICE"] = "0"
        self.cfg["draft"]["MM"] = model.get("draft_mm") or ""
        self.cfg["draft"]["TP"] = "1"
        self.cfg["target"]["MODEL"] = model["target_model"]
        self.cfg["target"]["DEVICE"] = model["target_device"]
        self.cfg["target"]["TP"] = str(model["tp"])
        self.cfg["target"]["MM"] = "ascend_attn"
        (RAW / self.segment).mkdir(parents=True, exist_ok=True)

    def trials(self):
        return [row for row in META["trials"] if row["segment"] == self.segment]

    def cell(self, number):
        path = RAW / self.segment / str(number)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def mode_of(self, number):
        return f"{self.segment}/{number}"

    def fit_file(self, role, name="clear_tree_fit.json"):
        return f"{self._root(role)}/{name}"

    def launch_argv(self, role, mode, group, init, action, lock_k=None, rho=None, budget=None, depth=None):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        extras = []
        if depth is not None:
            extras.append(f"CT_FIXED_DEPTH={int(depth)}")
        if lock_k is not None:
            extras.append(f"CT_LOCK_K={int(lock_k)}")
        if budget is not None:
            extras.append(f"CT_SMART_BUDGET={int(budget)}")
        if rho is not None and float(rho) != 1.0:
            extras.append(f"CT_PRICE_SCALE={rho}")
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()), *extras, "bash",
                f"{self.work}/server.sh", role, mode, group, init, action]

    def validate_argv(self, role, mode, group, init, dest, lock_k=None, rho=None, budget=None, depth=None):
        result = self.container(
            role, *self.launch_argv(role, mode, group, init, "parse", lock_k, rho, budget, depth), check=False)
        dest.write_text(result.stdout)
        require(result.returncode == 0, f"{role} server settings parser failed")
        mm = self.cfg[role]["MM"] or "None"
        expected = dict(role=role, capacity="64" if role == "draft" else "65",
                        widths="2,4,8,16,32,64", ks=KS, depth="10", steps="10",
                        cuda_graph_bs="1,2,4", page="1" if role == "draft" else "128",
                        attention_backend="triton" if role == "draft" else "ascend",
                        mm_attention_backend=mm)
        require(set(f"{key} {value}" for key, value in expected.items()) <= set(result.stdout.splitlines()),
                f"{role} resolved settings differ from the fixed matrix")

    def start(self, role, mode, group, init, out, lock_k=None, rho=None, budget=None, depth=None):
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
        server_mode = "prefit" if mode == "00" or str(mode).endswith("/00") else "reuse"
        command = shlex.join(self.launch_argv(
            role, server_mode, group, init, "serve", lock_k, rho, budget, depth))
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
                            "smart rule |installed |ntpb_options=|server_args=")

    def wait_draft(self, mode, group, rho, prefit, budget=None, depth=None):
        expected = switch_line(group, 1.0 if rho is None else rho, depth)

        def ready():
            text = self.draft_text(mode)
            if "prefit started" in text or "need_prefit" in text:
                raise RuntimeError(f"{mode} draft requested a fit refill")
            if "spec_shape_mismatch" in text:
                raise CellFault("B", f"{mode} spec_shape_mismatch")
            switches = [line for line in text.splitlines() if "ablation switches" in line]
            if any(expected not in line for line in switches):
                raise CellFault("B", f"{mode} draft ablation switch line differs")
            if WIDTH_TEXT not in text or KS_TEXT not in text:
                if "server_args=" in text:
                    raise CellFault("B", f"{mode} draft width candidates differ")
            http = self.ready_http("draft")
            options = re.findall(r"ntpb_options=(\[[^\]]*\])", text)
            # SMART turns bonus prediction off, so its draft graphs are the six
            # layer widths plus the 1-token decode. Bonus-on groups keep both.
            expected_ntpb = ("[64, 32, 16, 8, 4, 2, 1]"
                             if group in ("smart", "prefit") else EXPECTED_NTPB)
            if options and any(item != expected_ntpb for item in options):
                raise CellFault("B", f"{mode} draft ntpb_options is not {expected_ntpb}")
            if any("top1 EMA p_init=" in line for line in text.splitlines()):
                raise CellFault("B", f"{mode} draft logged a top1 EMA init")
            if any(W_PGC_LINE in line for line in text.splitlines()):
                raise CellFault("B", f"{mode} draft logged width paired gain")
            calibrations = [line for line in text.splitlines() if W_CPG_LINE in line]
            if group in ("online", "group", "main"):
                if len(calibrations) > 1:
                    raise CellFault("B", f"{mode} width child-scored paired gain line repeated")
                init_ok = len(calibrations) == 1
            elif calibrations:
                raise CellFault("B", f"{mode} draft logged width child-scored paired gain")
            else:
                init_ok = True
            rule_hits = [line for line in text.splitlines() if "[CLEAR] smart rule budget=" in line]
            if group == "smart":
                rule = (f"[CLEAR] smart rule budget={int(budget)} alpha=0.8 "
                        "costs=prefit_greedy q=excluded")
                if rule_hits and (len(rule_hits) != 1 or rule not in rule_hits[0]):
                    raise CellFault("B", f"{mode} SMART rule line differs")
                rule_ok = len(rule_hits) == 1 and rule in rule_hits[0]
            elif rule_hits:
                raise CellFault("B", f"{mode} draft logged a SMART rule")
            else:
                rule_ok = True
            if prefit:
                greedy = self.fit_file("draft")
                absent = sum(line.endswith(f"no fit file at {greedy}") for line in text.splitlines())
                return http and init_ok and rule_ok and DRAFT_READY in text and switches and absent == 1 and "wrote fit file" not in text
            stashed = f"stashed fit file {self.fit_file('draft')} for the Target header check"
            return (http and init_ok and rule_ok and DRAFT_READY in text and switches and stashed in text
                    and WIDTH_TEXT in text and KS_TEXT in text
                    and options and all(item == expected_ntpb for item in options)
                    and "wrote fit file" not in text and "does not match" not in text)

        try:
            self.wait_until("draft", mode, "draft", ready, 3600)
        except RuntimeError as exc:
            if "deadline" in str(exc):
                raise CellFault("B", f"{mode} draft readiness deadline exceeded") from exc
            raise

    def wait_prefit(self, out):
        greedy = self.fit_file("draft")

        def ready():
            self.assert_owner("draft", self.owned["draft"])
            draft = self.draft_text(self.draft_mode)
            target = self.logpart("target", self.target_mode,
                                  "prefit started|prefit driver finished state=|CLEAR fit_state|"
                                  "Capturing: bs=|" + WARMUP_LOG + "|spec_shape_mismatch")
            if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
                raise RuntimeError("spec shape mismatch during prefit")
            if self._startup_error(target):
                raise RuntimeError("Target graph startup error during prefit")
            writes = [line for line in draft.splitlines() if "wrote fit file" in line]
            states = self.fit_states(target)
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", target)}
            warmed = self._warmed(target)
            written = len(writes) == 1 and re.search(
                rf"wrote fit file {re.escape(greedy)} cells=\d+\s*$", writes[0]) is not None
            done = (target.count("[CLEAR] prefit started") == 1
                    and re.findall(r"prefit driver finished state=(\w+)", target) == ["ready"]
                    and written
                    and all(states.get(rank, {}).get("state") == "ready"
                            and states.get(rank, {}).get("reason") == "prefit" for rank in self.ranks)
                    and warmed and {1, 2, 4} <= {batch for batch, _ in captures}
                    and self.ready_http("target") and self.ready_http("draft"))
            if done:
                receipt = warmup_receipt(target, captures, self.ranks)
                (out / "target-warmup.txt").write_text(target)
                base.write_json(out / "target-warmup.json", receipt)
                base.write_json(out / "target-captures.json", sorted(captures))
            return done

        self.wait_until("target", self.target_mode, "prefit", ready, 7200)

    def wait_reuse_target(self, out, first, seconds=3600):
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
            if self._startup_error(text):
                raise RuntimeError("Target graph startup error")
            states = self.fit_states(text)
            ranks_ready = all(states.get(rank, {}).get("state") == "ready"
                              and states.get(rank, {}).get("reason") == "ready" for rank in self.ranks)
            if not first:
                return ranks_ready and self.ready_http("target")
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            warmed = self._warmed(text)
            if ranks_ready and warmed and {1, 2, 4} <= {batch for batch, _ in captures} and self.ready_http("target"):
                receipt = warmup_receipt(text, captures, self.ranks)
                (out / "target-warmup.txt").write_text(text)
                base.write_json(out / "target-warmup.json", receipt)
                base.write_json(out / "target-captures.json", sorted(captures))
                base.write_json(out / "reuse-ready.json", {
                    "states": states,
                    "prefit_started": "prefit started" in text or "prefit started" in draft,
                    "wrote_fit_file": "wrote fit file" in text,
                    "need_prefit": "need_prefit" in draft,
                })
                return True
            return False

        self.wait_until("target", self.target_mode, "reuse target", ready, seconds)

    def save_fit(self, out):
        dest = out / "clear_tree_fit.json"
        self.copyout("draft", self.fit_file("draft"), dest)
        live = self.container("draft", "sha256sum", self.fit_file("draft")).stdout.split()
        require(live and live[0] == base.sha_bytes(dest), "copied prefit bytes differ from the Draft file")
        payload = json.loads(dest.read_text())
        header = payload["header"]
        require(int(header["max_depth"]) == 10, "prefit max_depth is not 10")
        require([int(item) for item in header["widths"]] == list(WIDTHS), "prefit widths are not 2 4 8 16 32 64")
        require([int(item) for item in header["ks"]] == list(WIDTHS), "prefit ks are not 2 4 8 16 32 64")
        require("verify_mode" not in (header.get("target") or {}), "prefit is not greedy")
        draft_text = self.logpart("draft", self.draft_mode, "Capturing: bs=")
        captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", draft_text)}
        (out / "draft-captures.txt").write_text(draft_text)
        base.write_json(out / "draft-captures.json", sorted(captures))
        require_layer_cells(payload, captures)
        (out / "clear_tree_fit.json.sha256").write_text(f"{live[0]}  clear_tree_fit.json\n")
        self.fit_saved = dest
        base.write_json(out / "fit-header.json", {
            "widths": [int(item) for item in header["widths"]],
            "ks": [int(item) for item in header["ks"]],
            "max_depth": int(header["max_depth"]),
            "fingerprint": payload["plan"].get("fingerprint"),
            "sha256": live[0],
        })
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
        out = self.cell(number)
        dest = f"{self.work}/{self.mode_of(number)}"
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
                number, str(row["concurrency"]), dest, row["dataset"], str(row["items"])]
        print(f"trial {number} {row['label']} concurrency={row['concurrency']} started", flush=True)
        result = self.container("target", "bash", "-c",
                                f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1",
                                capture=False, check=False)
        (out / "exit-code.txt").write_text(f"{result.returncode}\n")
        pull = f"{self.work}/pull-{self.segment}-{number}"
        self.host("target", ["rm", "-rf", pull], label=f"clear {self.segment} {number} pull directory")
        self.host("target", ["mkdir", "-p", pull], label=f"{self.segment} {number} pull directory")
        self.docker("target", "cp", f"{self.cfg['target']['CONTAINER']}:{dest}/.", pull)
        local_pull = out.parent / f"pull-{self.segment}-{number}"
        if local_pull.exists():
            subprocess.run(["rm", "-rf", str(local_pull)], check=True)
        self.run(["scp", "-r", *self.ssh, f"{self.remote}:{pull}", str(out.parent)],
                 label="trial artifact copy", capture=False)
        for item in local_pull.iterdir():
            item.rename(out / item.name)
        local_pull.rmdir()
        draft_log = spill_path(out / "draft.log")
        self.copyout("draft", f"{self.work}/{self.mode_of(number)}/draft.log", draft_log)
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
        if result.returncode != 0 or len(paths) != 1:
            raise CellFault("B", f"trial {number} failed or JSONL missing")
        rows = load_jsonl(paths[0])
        if len(rows) != int(row["items"]) or any(item.get("error") for item in rows):
            raise CellFault("B", f"trial {number}: not {row['items']}/{row['items']}")
        if any(item.get("spec_fallback_ct") != 0 for item in rows):
            raise CellFault("B", f"trial {number}: client fallback")
        output_tokens = sum(
            int(item["completion_tokens"]) for item in rows
            if type(item.get("completion_tokens")) is int)
        accuracy = rescore_gsm8k(paths[0]) if row["dataset"] == "gsm8k" else None
        source_decode = {}
        stdout_path = out / "client.stdout"
        if stdout_path.is_file():
            for match in re.finditer(
                r"dataset=(\w+)\s+items=\d+/\d+\s+toks=\d+\s+decode_tok/s=([0-9]+(?:\.[0-9]+)?)",
                stdout_path.read_text(encoding="utf-8", errors="replace"),
            ):
                source_decode[match.group(1)] = float(match.group(2))
        http_ok = re.findall(r'"POST /flush_cache(?:\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        if self.ranks == ("0",):
            rank_ok = len(re.findall(r"Cache flushed successfully", flush)) == 1
        else:
            rank_ok = all(
                len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) == 1
                for rank in self.ranks)
        if http_ok != ["200"] or not rank_ok:
            raise CellFault("B", f"trial {number}: flush not confirmed")
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        full = draft_log.read_text(encoding="utf-8", errors="replace")
        counted = check_cell(full, rows, row, draft_log, paths[0], out / "check_wcpg_widths.json")
        metrics.update(trial=number, segment=self.segment, group=row["group"], config=row["config"],
                       rho=row["rho"], block=row["block"], label=row["label"], scenario=row["scenario"],
                       dataset=row["dataset"], accuracy=accuracy, output_tokens=output_tokens,
                       concurrency=int(row["concurrency"]), items=int(row["items"]),
                       fixed_depth=row.get("fixed_depth"), lock_k=row.get("lock_k"),
                       compare_depth=row.get("compare_depth"), source_decode=source_decode,
                       **counted)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} {metrics['verdict']} decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']} measured_rounds={counted['measured_rounds']}",
              flush=True)
        return metrics

    def install_fit(self):
        source = Path(self.model["fit_source"])
        expect = self.model["fit_sha256"]
        require(source.is_file(), f"{self.segment} fit source is missing")
        require(base.sha_bytes(source) == expect, f"{self.segment} fit source sha differs")
        payload = json.loads(source.read_text())
        header = payload["header"]
        require([int(item) for item in header["widths"]] == list(WIDTHS), f"{self.segment} fit widths differ")
        require([int(item) for item in header["ks"]] == list(WIDTHS), f"{self.segment} fit ks differ")
        require(int(header["max_depth"]) == 10, f"{self.segment} fit max_depth is not 10")
        require("verify_mode" not in (header.get("target") or {}), f"{self.segment} fit is not greedy")
        require(payload.get("plan", {}).get("fingerprint") == self.model["fit_fingerprint"],
                f"{self.segment} fit fingerprint differs")
        out = self.cell("00")
        local = out / "clear_tree_fit.json"
        local.write_bytes(source.read_bytes())
        require(base.sha_bytes(local) == expect, f"{self.segment} fit copy sha differs")
        require(base.sha_bytes(source) == expect, f"{self.segment} fit source changed while copying")
        (out / "clear_tree_fit.json.sha256").write_text(f"{expect}  clear_tree_fit.json\n")
        base.write_json(out / "fit-header.json", {
            "widths": [int(item) for item in header["widths"]],
            "ks": [int(item) for item in header["ks"]],
            "max_depth": int(header["max_depth"]),
            "fingerprint": payload["plan"].get("fingerprint"),
            "sha256": expect,
            "source": str(source),
        })
        staged = f"{self.work}/reused-{self.segment}-clear_tree_fit.json"
        self.docker("draft", "cp", str(local), f"{self.cfg['draft']['CONTAINER']}:{staged}")
        require(self._digest("draft", staged) == expect, f"{self.segment} staged fit sha differs")
        script = (
            "set -euo pipefail; src=$1; staged=$2; approved=$3; current=$src/clear_tree_fit.json; "
            "if [[ -e $current || -L $current ]]; then echo 'fit still present after archive'; exit 1; fi; "
            "cp -a -- \"$staged\" \"$current\"; "
            "sha=$(sha256sum -- \"$current\" | awk '{print $1}'); [[ $sha == \"$approved\" ]]"
        )
        result = self.container(
            "draft", "bash", "-c", script, "place-reused-fit",
            self._root("draft"), staged, expect, check=False,
        )
        require(result.returncode == 0, f"could not install the {self.segment} fit on Draft")
        require(base.sha_bytes(source) == expect, f"{self.segment} fit source changed after install")
        self.fit_saved = local
        self.active_kind = "reused"
        self.active_digest = expect
        print(f"{self.segment} installed greedy fit {expect}", flush=True)
        return expect

    def prefit_smart(self):
        out = self.cell("00")
        mode = self.mode_of("00")
        self.validate_argv("draft", "prefit", "prefit", "none", out / "parse-draft.txt")
        self.validate_argv("target", "prefit", "prefit", "none", out / "parse-target.txt")
        self.start("draft", mode, "prefit", "none", out)
        self.wait_draft(mode, "prefit", None, True)
        self.start("target", mode, "prefit", "none", out)
        self.wait_prefit(out)
        digest = self.save_fit(out)
        header = json.loads((out / "clear_tree_fit.json").read_text())["header"]
        require(header.get("draft", {}).get("bonus") is False,
                f"{self.segment} SMART prefit kept bonus on")
        self.smart_digest = digest
        self.active_kind = "smart"
        self.active_digest = digest
        print(f"{self.segment} SMART prefit wrote one bonus-off fit {digest}", flush=True)
        return digest

    def _reuse_smart_fit(self):
        path = self.cell("00") / "clear_tree_fit.json"
        if not path.is_file():
            return None
        header = json.loads(path.read_text())["header"]
        if header.get("draft", {}).get("bonus") is not False or int(header.get("max_depth", -1)) != 10:
            return None
        digest = base.sha_bytes(path)
        self.smart_digest = digest
        self.fit_saved = path
        self.active_kind = "smart"
        self.active_digest = digest
        print(f"{self.segment} reusing SMART prefit {digest}", flush=True)
        return digest

    def _place_fit(self, kind):
        if kind == "smart":
            local = self.cell("00") / "clear_tree_fit.json"
            expect = self.smart_digest
        else:
            local = Path(self.model["fit_source"])
            expect = self.model["fit_sha256"]
        require(local.is_file() and base.sha_bytes(local) == expect,
                f"{self.segment} {kind} fit is missing or changed")
        staged = f"{self.work}/place-{kind}-{self.segment}.json"
        self.docker("draft", "cp", str(local), f"{self.cfg['draft']['CONTAINER']}:{staged}")
        script = (
            "set -euo pipefail; src=$1; dest=$2/clear_tree_fit.json; approved=$3; "
            "cp -a -- \"$src\" \"$dest\"; "
            "sha=$(sha256sum -- \"$dest\" | awk '{print $1}'); [[ $sha == \"$approved\" ]]"
        )
        result = self.container(
            "draft", "bash", "-c", script, "place-fit", staged, self._root("draft"), expect,
            check=False,
        )
        require(result.returncode == 0, f"could not place the {self.segment} {kind} fit")
        self.active_digest = expect
        print(f"{self.segment} placed {kind} fit {expect}", flush=True)

    def _ensure_fit(self, row, out):
        kind = "smart" if row["group"] == "smart" else "reused"
        if getattr(self, "active_kind", None) != kind:
            # The plan fingerprint ignores measured cells, so a live Target keeps
            # the first file. Restart it when SMART and the reused file trade places.
            if "target" in self.owned:
                self.stop_role("target", out)
            self._place_fit(kind)
            self.active_kind = kind
        return self.active_digest

    def _void(self, row, message):
        number = row["trial"]
        dest = self.cell(number)
        record = {
            "trial": number, "segment": self.segment, "verdict": f"作废：{message}", "tier": "B",
            "config": row["config"], "dataset": row["dataset"], "rho": row["rho"],
            "block": row["block"], "concurrency": int(row["concurrency"]),
            "group": row["group"], "label": row["label"],
        }
        base.write_json(dest / "void.json", record)
        print(f"{self.segment} trial {number} void: {message}", flush=True)
        return record

    def _target_alive(self):
        if "target" not in self.owned:
            return False
        try:
            self.assert_owner("target", self.owned["target"])
        except Exception:
            return False
        return self.ready_http("target")

    def _start_target(self, out, first, seconds):
        name = "reuse" if first else f"reuse-{self.target_starts}"
        mode = self.mode_of(name)
        self.start("target", mode, "online", "none", out)
        self.wait_reuse_target(out, True, seconds)

    def _already_passed(self, row):
        trial = row["trial"]
        path = self.cell(trial) / "metrics.json"
        if not path.is_file():
            return None
        metrics = json.loads(path.read_text())
        verdict = str(metrics.get("verdict", ""))
        if metrics.get("decode_tok_s") is None or verdict.startswith(("作废", "C：")):
            return None
        if metrics.get("fixed_depth") != row.get("fixed_depth") or metrics.get("lock_k") != row.get("lock_k"):
            return None
        print(f"trial {trial} already passed, skipping", flush=True)
        return metrics

    def _adopt_live_target(self, out):
        path = out / "target-identity.json"
        if not path.is_file():
            return
        owner = json.loads(path.read_text())
        try:
            self.assert_owner("target", owner)
            ready = self.ready_http("target")
        except Exception as exc:
            print(f"live target not adopted: {exc}", flush=True)
            return
        if not ready:
            print("live target not adopted: HTTP is not ready", flush=True)
            return
        self.owned["target"] = owner
        self.target_mode = self.mode_of("reuse")
        self.target_starts = 1
        print(f"adopting live target pid {owner['pid']}", flush=True)

    def _one_cell(self, row, digest, out):
        kept = self._already_passed(row)
        if kept is not None:
            return kept
        if "draft" in self.owned:
            self.stop_role("draft", out)
        rho = row["rho"]
        lock = row["lock_k"]
        depth = row.get("fixed_depth")
        number = row["trial"]
        mode = self.mode_of(number)
        budget = row.get("budget")
        digest = self._ensure_fit(row, out)
        self.validate_argv(
            "draft", "reuse", row["group"], "none", out / f"parse-draft-{number}.txt", lock, rho, budget, depth)
        self.start("draft", mode, row["group"], "none", out, lock, rho, budget, depth)
        self.wait_draft(mode, row["group"], rho, False, budget, depth)
        if not self._target_alive():
            if self.target_starts >= 3:
                raise RuntimeError("Target already started three times")
            if "target" in self.owned:
                try:
                    self.stop_role("target", out)
                except Exception:
                    self.owned.pop("target", None)
            self.target_starts += 1
            # Every fresh Target captures batch 1/2/4. On NPU that takes longer than 10 minutes.
            seconds = 3600
            try:
                self._start_target(out, self.target_starts == 1, seconds)
            except RuntimeError as exc:
                raise RuntimeError(f"Target start {self.target_starts} did not become ready: {exc}") from exc
        self.assert_fit_unchanged(digest)
        metrics = self.client(row)
        if self.target_starts > 1:
            metrics["target_start"] = self.target_starts
            base.write_json(self.cell(number) / "metrics.json", metrics)
        self.assert_fit_unchanged(digest)
        return metrics

    def _run_block(self, rows, digest, out):
        results = []
        voids = []
        for row in rows:
            started = time.monotonic()
            try:
                metrics = self._one_cell(row, digest, out)
            except CellFault as exc:
                self.void_seconds += time.monotonic() - started
                self.consecutive_b += 1
                self._salvage_draft(row["trial"])
                record = self._void(row, str(exc))
                results.append(record)
                voids.append(row)
                if "draft" in self.owned:
                    try:
                        self.stop_role("draft", out)
                    except Exception:
                        self.owned.pop("draft", None)
                if self.consecutive_b >= 3:
                    raise RuntimeError("three consecutive B cells") from exc
                continue
            self.consecutive_b = 0
            results.append(metrics)
            if metrics.get("tier") == "C":
                print(f"trial {row['trial']} kept with {metrics['verdict']}", flush=True)
        return results, voids

    def official(self, digest):
        out = RAW / self.segment
        stop_note = out / "segment-stop.txt"
        if stop_note.is_file():
            stop_note.unlink()
        self.target_starts = 0
        self.consecutive_b = 0
        self.void_seconds = 0
        self._adopt_live_target(out)
        self.validate_argv("target", "reuse", "online", "none", out / "parse-target.txt")
        by_trial = {row["trial"]: row for row in self.trials()}
        results = []
        started = time.monotonic()
        void_mark = self.void_seconds
        kept, part = self._sweep(by_trial, [trial for trial, _d, _k in c1_base()], digest, out)
        results.extend(part)
        choice1, spec1 = self._choose_c1(by_trial, kept, digest, out, results)
        choice1["seconds"] = time.monotonic() - started - (self.void_seconds - void_mark)
        started = time.monotonic()
        void_mark = self.void_seconds
        kept, part = self._sweep(by_trial, [trial for trial, _d, _k in c4_base()], digest, out)
        results.extend(part)
        choice4, spec4 = self._choose_c4(by_trial, kept, digest, out, results)
        choice4["seconds"] = time.monotonic() - started - (self.void_seconds - void_mark)
        selection = {"1": choice1, "4": choice4}
        base.write_json(RAW / "selection.json", selection)
        print(f"selected c1={choice1['d'], choice1['k']} c4={choice4['d'], choice4['k']}", flush=True)
        self._fill_compare(by_trial, {1: (choice1["d"], choice1["k"]), 4: (choice4["d"], choice4["k"])})
        groups = [
            ["40", "41", "42", "43"], ["44", "45", "46", "47"],
            ["48", "49", "50", "51"], ["52", "53", "54", "55"],
            ["56", "57", "58", "59"], ["60", "61", "62", "63"],
            ["64", "65", "66", "67"], ["68", "69", "70", "71"],
        ]
        if (choice4["d"], choice4["k"]) != TABLE4[4]:
            groups.extend([["72", "73", "74", "75"], ["76", "77", "78", "79"], ["80", "81", "82", "83"]])
        else:
            self._skip_range(by_trial, range(72, 84), "concurrency 4 selected the table 4 pair")
        if (choice1["d"], choice1["k"]) != TABLE4[1]:
            groups.extend([["84", "85", "86", "87"], ["88", "89", "90", "91"], ["92", "93", "94", "95"]])
        else:
            self._skip_range(by_trial, range(84, 96), "concurrency 1 selected the table 4 pair")
        for numbers in groups:
            _kept, part = self._sweep(by_trial, numbers, digest, out)
            results.extend(part)
        self._collect_logs(out, [row["trial"] for row in by_trial.values()])
        base.write_json(out / "grid-specs.json", {"c1": spec1, "c4": spec4})
        return results

    def _sweep(self, by_trial, numbers, digest, out):
        rows = [by_trial[number] for number in numbers]
        part, voids = self._run_block(rows, digest, out)
        part.extend(self._rerun(voids, digest, out))
        return by_base(part), part

    def _arm(self, row, depth, budget, repeat=None):
        row["fixed_depth"] = int(depth)
        row["lock_k"] = int(budget)
        row["label"] = f"F D={depth} K={budget}" + ("" if repeat is None else f" r{repeat}")

    def _skip(self, row, reason):
        record = {
            "trial": row["trial"], "segment": self.segment, "verdict": "不需要", "tier": "skip",
            "reason": reason, "config": row["config"], "dataset": row["dataset"],
            "concurrency": int(row["concurrency"]), "group": row["group"], "label": row["label"],
        }
        base.write_json(self.cell(row["trial"]) / "metrics.json", record)
        print(f"trial {row['trial']} skipped: {reason}", flush=True)

    def _skip_range(self, by_trial, numbers, reason):
        for number in numbers:
            self._skip(by_trial[f"{number:02d}"], reason)

    def _choose_c1(self, by_trial, kept, digest, out, results):
        specs = list(c1_base())
        cells = grid_cells(kept, specs)
        require(cells, "concurrency 1 grid produced no usable cell")
        star = pick(cells)
        trigger = {"d": star["d"], "k": star["k"], "rate": star["rate"]}
        note = "落在深度上限 9" if star["d"] == 9 else ""
        slots = c1_slots(expand_c1(star["d"], star["k"]))
        for number in ("11", "12"):
            if number not in slots:
                self._skip(by_trial[number], "expansion rule did not fire")
        for number, (kind, depth, budget) in slots.items():
            self._arm(by_trial[number], depth, budget)
            print(f"c1 expansion {number} {kind} ({depth}, {budget})", flush=True)
        if slots:
            added, part = self._sweep(by_trial, list(slots), digest, out)
            kept.update(added)
            results.extend(part)
            specs.extend((number, depth, budget) for number, (_kind, depth, budget) in slots.items())
            cells = grid_cells(kept, specs)
            star = pick(cells)
        pool = retest_pool(cells, star)
        used = set()
        for index, cell in enumerate(pool):
            number = f"{13 + index:02d}"
            used.add(number)
            self._arm(by_trial[number], cell["d"], cell["k"])
        for number in ("13", "14", "15"):
            if number not in used:
                self._skip(by_trial[number], "no cell within 1% of the best")
        if pool:
            added, part = self._sweep(by_trial, [f"{13 + index:02d}" for index in range(len(pool))], digest, out)
            kept.update(added)
            results.extend(part)
            specs.extend((f"{13 + index:02d}", cell["d"], cell["k"]) for index, cell in enumerate(pool))
            cells = grid_cells(kept, specs)
        chosen = pick(cells)
        record = self._choice_record(chosen, cells, note, trigger)
        return record, specs

    def _choose_c4(self, by_trial, kept, digest, out, results):
        specs = list(c4_base())
        cells = grid_cells(kept, specs)
        require(cells, "concurrency 4 grid produced no usable cell")
        star = pick(cells)
        trigger = {"d": star["d"], "k": star["k"], "rate": star["rate"]}
        note = "落在深度上限 9" if star["d"] == 9 else ""
        slots = c4_slots(expand_c4(star["d"], star["k"]))
        for number in ("36", "37", "38", "39"):
            if number not in slots:
                self._skip(by_trial[number], "expansion rule did not fire")
        ordered = [number for number in ("36", "37", "38", "39") if number in slots]
        for number in ordered:
            kind, depth, budget, repeat = slots[number]
            self._arm(by_trial[number], depth, budget, repeat)
            print(f"c4 expansion {number} {kind} ({depth}, {budget}) repeat {repeat}", flush=True)
        if ordered:
            added, part = self._sweep(by_trial, ordered, digest, out)
            kept.update(added)
            results.extend(part)
            specs.extend(
                (number, slots[number][1], slots[number][2]) for number in ordered
            )
            cells = grid_cells(kept, specs)
        chosen = pick(cells)
        return self._choice_record(chosen, cells, note, trigger), specs

    def _choice_record(self, chosen, cells, note, provisional):
        if chosen["d"] == 9:
            note = note or "落在深度上限 9"
        alt = geo_choice(cells)
        return {
            "d": chosen["d"],
            "k": chosen["k"],
            "rate": chosen["rate"],
            "rounded": round2(chosen["rate"]),
            "runs": chosen["runs"],
            "trials": chosen["trials"],
            "depth_cap_note": note,
            "provisional": provisional,
            "cells": cells,
            "geo": alt,
        }

    def _fill_compare(self, by_trial, chosen):
        for row in by_trial.values():
            if row["block"] not in ("B1", "B2"):
                continue
            depth, budget = chosen[int(row["concurrency"])]
            if row["group"] == "fixed":
                self._arm(row, depth, budget)
            else:
                row["compare_depth"] = depth
                row["label"] = f"O compare D={depth}"

    def _rerun(self, voids, digest, out):
        results = []
        for row in voids:
            clone = dict(row)
            clone["trial"] = f"{row['trial']}r"
            started = time.monotonic()
            try:
                metrics = self._one_cell(clone, digest, out)
            except CellFault as exc:
                self.void_seconds += time.monotonic() - started
                self.consecutive_b += 1
                self._salvage_draft(clone["trial"])
                results.append(self._void(clone, str(exc)))
                if "draft" in self.owned:
                    try:
                        self.stop_role("draft", out)
                    except Exception:
                        self.owned.pop("draft", None)
                if self.consecutive_b >= 3:
                    raise RuntimeError("three consecutive B cells") from exc
                continue
            self.consecutive_b = 0
            results.append(metrics)
        return results

    def _salvage_draft(self, number):
        try:
            dest = self.cell(number)
            target = spill_path(dest / "draft.log")
            self.copyout("draft", f"{self.work}/{self.mode_of(number)}/draft.log", target)
            link = dest / "draft.log"
            if not link.exists():
                link_spill(link, target)
        except Exception as exc:
            print(f"trial {number} draft log was not copied: {exc}", flush=True)

    def _collect_logs(self, out, numbers):
        if self.target_mode:
            target_log = spill_path(out / "target.log")
            self.copyout("target", f"{self.work}/{self.target_mode}/target.log", target_log)
            link = out / "target.log"
            if not link.exists():
                link_spill(link, target_log)
        combined = spill_path(out / "draft.log")
        with combined.open("wb") as handle:
            for number in numbers:
                for name in (number, f"{number}r"):
                    path = out / name / "draft.log"
                    if path.is_file():
                        handle.write(path.read_bytes())
        link = out / "draft.log"
        if not link.exists():
            link_spill(link, combined)

    def retire_fit(self):
        saved = RAW / self.segment / "00" / "clear_tree_fit.json"
        dest = RAW / self.segment / "clear_tree_fit.json"
        if saved.is_file():
            dest.write_bytes(saved.read_bytes())
            digest = base.sha_bytes(dest)
            (RAW / self.segment / "clear_tree_fit.json.sha256").write_text(
                f"{digest}  clear_tree_fit.json\n")
        self.fit_saved = None
        self.archive_prior_fits(f"{self.segment}-closed")

    def check_eagle_info(self):
        rel = "python/sglang/srt/speculative/eagle_info.py"
        local = base.sha_bytes(REPO / rel)
        remote = self.container(
            "target", "sha256sum", f"{self.cfg['target']['ROOT']}/{rel}"
        ).stdout.split()
        require(remote, "NPU eagle_info.py hash is missing")
        base.write_json(SYNC / "eagle-info.json", {"workspace": local, "npu": remote[0]})
        require(local == remote[0], "NPU eagle_info.py differs from the workspace")

    def _stop_owned(self):
        for role in ("target", "draft"):
            try:
                self.stop_role(role, self.cell("00"))
            except Exception:
                self.owned.pop(role, None)

    def run_all(self):
        tree = subprocess.check_output(
            ["git", "rev-parse", "HEAD:python"], cwd=REPO, text=True).strip()
        require(tree == "4da8131b5e1d31142999144e16086df1d7e14ae8",
                f"python tree is {tree}")
        self.check_eagle_info()
        self.verify_synced()
        self.apply_model(META["models"][0])
        report = []
        self._retire_error = None
        try:
            self.archive_prior_fits(self.segment)
            self.verify_synced()
            digest = self.install_fit()
            report.extend(self.official(digest))
        except Exception as exc:
            note = RAW / self.segment / "segment-stop.txt"
            note.write_text(f"{type(exc).__name__}: {exc}\n")
            print(f"segment {self.segment} stopped: {exc}", flush=True)
            report.append({"segment": self.segment, "stopped": str(exc)})
        finally:
            self._stop_owned()
            try:
                self.retire_fit()
            except Exception as exc:
                self._retire_error = exc
                print(f"segment {self.segment} fit retire: {exc}", flush=True)
        return report

    def _warmed(self, text):
        pattern = UNTAGGED_COMPLETE if self.ranks == ("0",) else WARMUP_COMPLETE
        return len([line for line in text.splitlines() if pattern.match(line)]) == 1

    def _startup_error(self, text):
        for line in text.splitlines():
            if self.ranks == ("0",) and UNTAGGED_COMPLETE.match(line):
                continue
            if startup_error(line):
                return True
        return False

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


UNTAGGED_COMPLETE = re.compile(
    r"^(?:\[[^\]]*\] )?\[SR CudaGraph\] Target verify graph warmup complete\. "
    r"baked=(\d+) tree=(\d+) elapsed_ms=(\d+(?:\.\d+)?)$")
UNTAGGED_CAP = re.compile(r"tree slot-gather graph buffers:.*\bs_cap=(\d+) buckets=(\[[^\]]*\])")


def warmup_receipt(text, captures, ranks):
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
    verify_shapes = sorted((batch, ntpb) for batch, ntpb in captures if ntpb > 1)
    expected_tree = len(verify_shapes) * len(buckets)
    baked, tree, elapsed_ms = int(complete[1]), int(complete[2]), float(complete[3])
    require(baked == 0 and tree == expected_tree and math.isfinite(elapsed_ms) and elapsed_ms > 0,
            f"unexpected Target graph warmup: baked={baked}, tree={tree} (expected {expected_tree}), elapsed_ms={elapsed_ms}")
    return dict(baked=baked, tree=tree, elapsed_ms=elapsed_ms, expected_tree=expected_tree,
                s_cap=cap, buckets=buckets, verify_shapes=verify_shapes)


def require_layer_cells(fit, captures):
    layers = {}
    for row in fit.get("layers") or []:
        if row.get("path") != "graph":
            continue
        layers[(int(row["w"]), int(row["g"]))] = int(row.get("n") or 0)
    missing = []
    skipped = []
    for batch in (1, 2, 4):
        for width in WIDTHS:
            if (batch, width) not in captures:
                skipped.append(f"batch {batch} width {width}")
            elif layers.get((width, batch), 0) < 1:
                missing.append(f"batch {batch} width {width} has no layer samples")
    print("prefit skipped uncaptured cells: " + (", ".join(skipped) if skipped else "none"), flush=True)
    require(not missing, "prefit layer cells incomplete: " + "; ".join(missing))



def accept_segments():
    script = REPO / ".cursor/skills/clear-tree-e2e-validation/scripts/accept_logs.py"
    chunks = []
    for segment in ("vl", "q3", "q25"):
        root = RAW / segment
        if not root.is_dir():
            continue
        result = subprocess.run(
            [sys.executable, "-B", str(script), "--raw", str(root)],
            check=False, text=True, capture_output=True,
        )
        text = result.stdout + result.stderr
        (root / "accept-logs.txt").write_text(text)
        chunks.append(f"===== {segment} exit={result.returncode} =====\n{text}")
    if chunks:
        (RAW / "accept-logs.txt").write_text("".join(chunks))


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
            out = RAW
            try:
                report = driver.run_all()
                base.write_json(RAW / "run-report.json", report)
            finally:
                try:
                    driver.cleanup(out)
                except Exception as exc:
                    print(f"cleanup: {exc}", file=sys.stderr, flush=True)
                    raise
                try:
                    driver.restore_shared()
                except Exception as exc:
                    print(f"restore: {exc}", file=sys.stderr, flush=True)
                    raise
            subprocess.run([sys.executable, "-B", str(TOOLS / "table_metrics.py")], check=False)
            accept_segments()
            subprocess.run([sys.executable, "-B", str(TOOLS / "seal.py")], check=False)
            print("ClearTree W-CPG matrix finished", flush=True)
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
        if args.step == "run":
            subprocess.run([sys.executable, "-B", str(TOOLS / "table_metrics.py")], check=False)
            accept_segments()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
