#!/usr/bin/env python3
"""Table 12 W-CPG rerun: reuse the greedy fit, then prefit RPD once."""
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
from table_metrics import W_CPG_LINE, W_PGC_LINE, load_jsonl
from trial_accept import (
    EXPECTED_NTPB, KS_TEXT, WIDTHS, WIDTH_TEXT, CellFault, check_cell, switch_line,
)
from warmup_logs import WARMUP_COMPLETE, WARMUP_LOG, startup_error

KS = "2,4,8,16,32,64"
DRAFT_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
# Root is full. Bulky logs live here and are linked back into raw/.
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-16-b")
GREEDY_SHA = "6bfa7bd0f3ea59b9871cf7451562ce606d89b46b2e2e5d268bed12c7cb468a84"
GREEDY_SRC = REPO / (
    "test_sglang_liujg/clear_tree/validate/e2e/2026-12-15-a/raw/sync/prior-fits/q3/draft/clear_tree_fit.json"
)


def spill_path(dest):
    target = SPILL / dest.relative_to(RAW)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def link_spill(dest, target):
    dest.symlink_to(target)


def init_arg(value):
    return "none" if value is None else str(int(value))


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
        self.verify = "greedy"
        self.greedy_digest = None
        self.rpd_digest = None

    def fit_file(self, role, name="clear_tree_fit.json"):
        return f"{self._root(role)}/{name}"

    def launch_argv(self, role, mode, group, init, action, lock_k=None, rho=None):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        extras = []
        if lock_k is not None:
            extras.append(f"CT_LOCK_K={int(lock_k)}")
        if rho is not None and float(rho) != 1.0:
            extras.append(f"CT_PRICE_SCALE={rho}")
        extras.append(f"CT_VERIFY={self.verify}")
        return ["env", *(f"CT_{key}={value}" for key, value in vals.items()), *extras, "bash",
                f"{self.work}/server.sh", role, mode, group, init, action]

    def validate_argv(self, role, mode, group, init, dest, lock_k=None, rho=None):
        result = self.container(
            role, *self.launch_argv(role, mode, group, init, "parse", lock_k, rho), check=False)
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

    def start(self, role, mode, group, init, out, lock_k=None, rho=None):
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
            role, "prefit" if mode == "00" else "reuse", group, init, "serve", lock_k, rho))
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
                            "installed |ntpb_options=|server_args=|target verifies with RPD|target verify changed")

    def wait_draft(self, mode, group, rho, prefit):
        expected = switch_line(group, 1.0 if rho is None else rho)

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
            if options and any(item != EXPECTED_NTPB for item in options):
                raise CellFault("B", f"{mode} draft ntpb_options is not {EXPECTED_NTPB}")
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
            if any("target verify changed" in line for line in text.splitlines()):
                raise CellFault("B", f"{mode} target verify changed")
            if prefit:
                missing = self.fit_file("draft", "clear_tree_fit.rpd.json")
                kept = f"stashed fit file {self.fit_file('draft')} for the Target header check"
                absent = sum(line.endswith(f"no fit file at {missing}") for line in text.splitlines())
                return (http and init_ok and DRAFT_READY in text and switches and absent == 1
                        and kept in text and "wrote fit file" not in text)
            active = "clear_tree_fit.rpd.json" if self.verify.startswith("rpd") else "clear_tree_fit.json"
            stashed = f"stashed fit file {self.fit_file('draft', active)} for the Target header check"
            return (http and init_ok and DRAFT_READY in text and switches and stashed in text
                    and WIDTH_TEXT in text and KS_TEXT in text
                    and options and all(item == EXPECTED_NTPB for item in options)
                    and "wrote fit file" not in text and "does not match" not in text)

        try:
            self.wait_until("draft", mode, "draft", ready, 3600)
        except RuntimeError as exc:
            if "deadline" in str(exc):
                raise CellFault("B", f"{mode} draft readiness deadline exceeded") from exc
            raise

    def wait_prefit(self, out):
        rpd = self.fit_file("draft", "clear_tree_fit.rpd.json")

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
                rf"wrote fit file {re.escape(rpd)} cells=\d+\s*$", writes[0]) is not None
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
            if startup_error_line(text):
                raise RuntimeError("Target graph startup error")
            states = self.fit_states(text)
            ranks_ready = all(states.get(rank, {}).get("state") == "ready"
                              and states.get(rank, {}).get("reason") == "ready" for rank in ("0", "1"))
            if not first:
                return ranks_ready and self.ready_http("target") and self.verify_ack_ready(draft)
            captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            warmed = len([line for line in text.splitlines() if WARMUP_COMPLETE.match(line)]) == 1
            if ranks_ready and warmed and {1, 2, 4} <= {batch for batch, _ in captures} and self.ready_http("target"):
                if not self.verify_ack_ready(draft):
                    return False
                receipt = warmup_receipt(text, captures)
                (out / "target-warmup.txt").write_text(text)
                base.write_json(out / "target-warmup.json", receipt)
                base.write_json(out / "target-captures.json", sorted(captures))
                return True
            return False

        self.wait_until("target", self.target_mode, "reuse target", ready, seconds)

    def save_fit(self, out):
        name = "clear_tree_fit.rpd.json"
        dest = out / name
        self.copyout("draft", self.fit_file("draft", name), dest)
        live = self.container("draft", "sha256sum", self.fit_file("draft", name)).stdout.split()
        require(live and live[0] == base.sha_bytes(dest), "copied RPD prefit bytes differ from the Draft file")
        payload = json.loads(dest.read_text())
        header = payload["header"]
        require(int(header["max_depth"]) == 10, "prefit max_depth is not 10")
        require([int(item) for item in header["widths"]] == list(WIDTHS), "prefit widths are not 2 4 8 16 32 64")
        require([int(item) for item in header["ks"]] == list(WIDTHS), "prefit ks are not 2 4 8 16 32 64")
        require((header.get("target") or {}).get("verify_mode") == "rpd", "prefit is not an RPD fit")
        draft_text = self.logpart("draft", "00", "Capturing: bs=")
        captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", draft_text)}
        (out / "draft-captures.txt").write_text(draft_text)
        base.write_json(out / "draft-captures.json", sorted(captures))
        require_layer_cells(payload, captures)
        (out / f"{name}.sha256").write_text(f"{live[0]}  {name}\n")
        base.write_json(out / "fit-header.json", {
            "widths": [int(item) for item in header["widths"]],
            "ks": [int(item) for item in header["ks"]],
            "max_depth": int(header["max_depth"]),
            "verify_mode": "rpd",
            "fingerprint": payload["plan"].get("fingerprint"),
            "sha256": live[0],
        })
        self.assert_fit_unchanged(self.greedy_digest)
        return live[0]

    def assert_fit_unchanged(self, digest):
        live = self.container("draft", "sha256sum", self.fit_file("draft")).stdout.split()
        require(live and live[0] == digest, "greedy fit file changed after it was installed")

    def fit_presence(self, name):
        result = self.container(
            "draft", "bash", "-c",
            'if [[ -f $1 ]]; then sha256sum -- "$1"; else echo ABSENT; fi',
            "fit-presence", self.fit_file("draft", name))
        text = result.stdout.strip()
        if text == "ABSENT":
            return None
        return text.split()[0]

    def verify_ack_ready(self, text):
        ack = [line for line in text.splitlines() if "target verifies with RPD" in line]
        if any("target verify changed" in line for line in text.splitlines()):
            raise CellFault("B", "target verify changed")
        if self.verify == "greedy":
            if ack:
                raise CellFault("B", "greedy cell logged an RPD acknowledgement")
            return True
        if len(ack) > 1:
            raise CellFault("B", "RPD acknowledgement repeated")
        if not ack:
            return False
        tau = "0.2" if self.verify == "rpd02" else "0.4"
        path = self.fit_file("draft", "clear_tree_fit.rpd.json")
        expect = f"target verifies with RPD (tau={tau}); W/K run online on fit file {path}"
        if expect not in ack[0]:
            raise CellFault("B", f"RPD acknowledgement is not tau={tau}")
        return True

    def assert_active_fits(self):
        require(self.fit_presence("clear_tree_fit.json") == self.greedy_digest,
                "greedy fit hash changed")
        rpd = self.fit_presence("clear_tree_fit.rpd.json")
        if self.verify == "greedy":
            require(rpd is None, "RPD fit appeared during the greedy segment")
        else:
            require(rpd == self.rpd_digest, "RPD fit hash changed")

    def install_greedy_fit(self):
        require(GREEDY_SRC.is_file(), "reused greedy fit is missing")
        digest = base.sha_bytes(GREEDY_SRC)
        require(digest == GREEDY_SHA, "reused greedy fit hash differs from 2026-12-14-f")
        payload = json.loads(GREEDY_SRC.read_text())
        header = payload["header"]
        require("verify_mode" not in (header.get("target") or {}), "reused fit is not greedy")
        require([int(item) for item in header["widths"]] == list(WIDTHS), "reused widths differ")
        require([int(item) for item in header["ks"]] == list(WIDTHS), "reused ks differ")
        require(int(header["max_depth"]) == 10, "reused max_depth is not 10")
        reused = SYNC / "reused-fit"
        reused.mkdir(parents=True, exist_ok=True)
        (reused / "clear_tree_fit.json").write_bytes(GREEDY_SRC.read_bytes())
        package = REPO / "python/sglang/srt/speculative/clear_tree_remote/clear_tree_fit.json"
        package.write_bytes(GREEDY_SRC.read_bytes())
        require(self.fit_presence("clear_tree_fit.json") == digest, "Draft did not see the greedy fit")
        require(self.fit_presence("clear_tree_fit.rpd.json") is None, "RPD fit is already in the package")
        require(self._fits("target") == {}, "NPU package still has a fit file")
        self.greedy_digest = digest
        print(f"installed greedy fit {digest}", flush=True)
        return digest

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
                number, row["dataset"], str(row["concurrency"]), str(row["items"]),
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
        if result.returncode != 0 or len(paths) != 1:
            raise CellFault("B", f"trial {number} failed or JSONL missing")
        rows = load_jsonl(paths[0])
        if len(rows) != int(row["items"]) or any(item.get("error") for item in rows):
            raise CellFault("B", f"trial {number}: not {row['items']}/{row['items']}")
        if any(positive_fallback(item) for item in rows):
            raise CellFault("B", f"trial {number}: client fallback")
        accuracy = None
        http_ok = re.findall(r'"POST /flush_cache(?:\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        ranks = [len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) for rank in ("0", "1")]
        if http_ok != ["200"] or ranks != [1, 1]:
            raise CellFault("B", f"trial {number}: flush not confirmed")
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        full = draft_log.read_text(encoding="utf-8", errors="replace")
        if not self.verify_ack_ready(full):
            raise CellFault("B", f"trial {number}: RPD acknowledgement missing")
        counted = check_cell(full, rows, row, draft_log, paths[0], out / "check_wcpg_widths.json")
        metrics.update(trial=number, group=row["group"], config=row["config"], rho=row["rho"],
                       block=row["block"], label=row["label"], scenario=row["scenario"],
                       dataset=row["dataset"], accuracy=accuracy,
                       concurrency=int(row["concurrency"]), items=int(row["items"]), **counted)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} {metrics['verdict']} decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']} measured_rounds={counted['measured_rounds']}",
              flush=True)
        return metrics

    def prefit(self):
        self.verify = "rpd02"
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

    def _void(self, row, message):
        number = row["trial"]
        dest = RAW / number
        dest.mkdir(exist_ok=True)
        record = {
            "trial": number, "verdict": f"作废：{message}", "tier": "B",
            "config": row["config"], "dataset": row["dataset"], "rho": row["rho"],
            "block": row["block"], "concurrency": int(row["concurrency"]),
            "group": row["group"], "label": row["label"],
        }
        base.write_json(dest / "void.json", record)
        print(f"trial {number} void: {message}", flush=True)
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
        mode = "reuse" if first else f"reuse-{self.target_starts}"
        self.validate_argv(
            "target", "reuse", "main", "none", out / f"parse-target-{self.verify}-{self.target_starts}.txt")
        self.start("target", mode, "main", "none", out)
        self.wait_reuse_target(out, True, seconds)

    def _one_cell(self, row, digest, out):
        if "draft" in self.owned:
            self.stop_role("draft", out)
        self.verify = row["verify"]
        rho = row["rho"]
        lock = row["lock_k"]
        number = row["trial"]
        self.validate_argv(
            "draft", "reuse", row["group"], "none", out / f"parse-draft-{number}.txt", lock, rho)
        self.start("draft", number, row["group"], "none", out, lock, rho)
        self.wait_draft(number, row["group"], rho, False)
        if not self._target_alive():
            if self.target_starts >= 3:
                raise RuntimeError("Target already started three times")
            if "target" in self.owned:
                try:
                    self.stop_role("target", out)
                except Exception:
                    self.owned.pop("target", None)
            self.target_starts += 1
            seconds = 3600 if self.target_starts == 1 else 600
            try:
                self._start_target(out, self.target_starts == 1, seconds)
            except RuntimeError as exc:
                raise RuntimeError(f"Target start {self.target_starts} did not become ready: {exc}") from exc
        self.assert_active_fits()
        metrics = self.client(row)
        if self.target_starts > 1:
            metrics["target_start"] = self.target_starts
            base.write_json(RAW / number / "metrics.json", metrics)
        self.assert_active_fits()
        return metrics

    def _run_block(self, rows, digest, out):
        results = []
        voids = []
        for row in rows:
            try:
                metrics = self._one_cell(row, digest, out)
            except CellFault as exc:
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

    def ablation(self, digest):
        out = RAW / "reuse"
        out.mkdir()
        self.target_starts = 0
        self.consecutive_b = 0
        self.validate_argv("target", "reuse", "online", "none", out / "parse-target.txt")
        official = trials()
        early = [row for row in official if int(row["trial"]) <= 20]
        late = [row for row in official if int(row["trial"]) > 20]
        results, early_voids = self._run_block(early, digest, out)
        results.extend(self._rerun(early_voids, digest, out))
        _late, late_voids = self._run_block(late, digest, out)
        results.extend(_late)
        results.extend(self._rerun(late_voids, digest, out))
        self._collect_logs(out, [row["trial"] for row in official])
        return results

    def _rerun(self, voids, digest, out):
        results = []
        for row in voids:
            clone = dict(row)
            clone["trial"] = f"{row['trial']}r"
            try:
                metrics = self._one_cell(clone, digest, out)
            except CellFault as exc:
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
            dest = RAW / number
            dest.mkdir(exist_ok=True)
            target = spill_path(dest / "draft.log")
            self.copyout("draft", f"{self.work}/{number}/draft.log", target)
            link = dest / "draft.log"
            if not link.exists():
                link_spill(link, target)
        except Exception as exc:
            print(f"trial {number} draft log was not copied: {exc}", flush=True)

    def _collect_logs(self, out, numbers):
        if self.target_mode:
            target_log = spill_path(RAW / "target.log")
            self.copyout("target", f"{self.work}/{self.target_mode}/target.log", target_log)
            link_spill(RAW / "target.log", target_log)
        combined = spill_path(RAW / "draft.log")
        with combined.open("wb") as handle:
            for number in numbers:
                path = RAW / number / "draft.log"
                if path.is_file():
                    handle.write(path.read_bytes())
                rerun = RAW / f"{number}r" / "draft.log"
                if rerun.is_file():
                    handle.write(rerun.read_bytes())
        link_spill(RAW / "draft.log", combined)

    def check_eagle_info(self):
        rel = "python/sglang/srt/speculative/eagle_info.py"
        local = base.sha_bytes(REPO / rel)
        remote = self.container(
            "target", "sha256sum", f"{self.cfg['target']['ROOT']}/{rel}"
        ).stdout.split()
        require(remote, "NPU eagle_info.py hash is missing")
        base.write_json(SYNC / "eagle-info.json", {"workspace": local, "npu": remote[0]})
        require(local == remote[0], "NPU eagle_info.py differs from the workspace")

    def stop_pair(self, out):
        for role in ("draft", "target"):
            if role not in self.owned:
                continue
            try:
                self.stop_role(role, out)
            except Exception:
                self.owned.pop(role, None)

    def save_target_log(self, name):
        if not self.target_mode or "target" not in self.owned:
            return
        dest = spill_path(RAW / "reuse" / name)
        self.copyout("target", f"{self.work}/{self.target_mode}/target.log", dest)
        link = RAW / "reuse" / name
        if not link.exists():
            link_spill(link, dest)

    def segment(self, numbers, out):
        self.target_starts = 0
        self.consecutive_b = 0
        rows = [row for row in trials() if row["trial"] in numbers]
        results, voids = self._run_block(rows, self.greedy_digest, out)
        results.extend(self._rerun(voids, self.greedy_digest, out))
        self.save_target_log(f"target-{rows[0]['verify']}.log")
        self.stop_pair(out)
        return results

    def retire_fits(self):
        dest = RAW / "fits"
        dest.mkdir(exist_ok=True)
        for name in ("clear_tree_fit.json", "clear_tree_fit.rpd.json"):
            remote = self.fit_file("draft", name)
            present = self.fit_presence(name)
            if present is None:
                continue
            copied = dest / name
            self.copyout("draft", remote, copied)
            require(base.sha_bytes(copied) == present, f"retired {name} hash differs")
            self.container("draft", "rm", "-f", remote)
            require(self.fit_presence(name) is None, f"{name} is still in the Draft package")

    def run_all(self):
        self.check_eagle_info()
        self.verify_synced()
        self.install_greedy_fit()
        out = RAW / "reuse"
        out.mkdir()
        results = []
        try:
            results.extend(self.segment(("01", "02"), out))
            try:
                self.rpd_digest = self.prefit()
                print(f"RPD prefit wrote {self.rpd_digest}", flush=True)
            except Exception as exc:
                failed = RAW / "00"
                failed.mkdir(exist_ok=True)
                (failed / "prefit-failed.txt").write_text(f"{exc}\n")
                print(f"RPD prefit failed; greedy cells kept: {exc}", flush=True)
                raise
            finally:
                self.stop_pair(RAW / "00")
            results.extend(self.segment(("03", "04"), out))
            results.extend(self.segment(("05", "06"), out))
            return results
        finally:
            self._collect_logs(out, ["01", "02", "03", "04", "05", "06"])

    def cleanup(self, out):
        errors = []
        for role in ("target", "draft"):
            try:
                self.stop_role(role, out)
            except Exception as exc:
                errors.append(f"{role} stop: {exc}")
        try:
            self.retire_fits()
        except Exception as exc:
            errors.append(f"retire fits: {exc}")
        for role in base.ROLES:
            try:
                self.precheck(role, out / f"postcheck-{role}.txt")
            except Exception as exc:
                errors.append(f"{role} postcheck: {exc}")
        if errors:
            (out / "cleanup-errors.txt").write_text("\n".join(errors) + "\n")
            raise RuntimeError("; ".join(errors))


def positive_fallback(item):
    value = item.get("spec_fallback_ct")
    if value in (None, ""):
        return False
    try:
        return int(value) > 0
    except (TypeError, ValueError):
        return True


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
    skipped = []
    for batch in (1, 2, 4):
        for width in WIDTHS:
            if (batch, width) not in captures:
                skipped.append(f"batch {batch} width {width}")
            elif layers.get((width, batch), 0) < 1:
                missing.append(f"batch {batch} width {width} has no layer samples")
    print("prefit skipped uncaptured cells: " + (", ".join(skipped) if skipped else "none"), flush=True)
    require(not missing, "prefit layer cells incomplete: " + "; ".join(missing))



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
            accept = subprocess.run(
                [sys.executable, "-B", str(TOOLS / "accept_logs.py"), "--raw", str(RAW)],
                check=False, text=True, capture_output=True)
            (RAW / "accept-logs.txt").write_text(accept.stdout + accept.stderr)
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
            subprocess.run([sys.executable, "-B", str(TOOLS / "seal.py")], check=False)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
