#!/usr/bin/env python3
"""Reuse the 2026-12-14-f greedy fit. A delay proxy adds the RTT for online width selection."""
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
from staging_reuse import APPROVED_FIT_SHA
from supervisor_base import REPO, TOOLS, guard_output
from table_metrics import W_CPG_LINE, W_PGC_LINE, load_jsonl
from trial_accept import (
    EXPECTED_NTPB, KS_TEXT, WIDTHS, WIDTH_TEXT, CellFault, check_cell, switch_line,
)
from warmup_logs import WARMUP_COMPLETE, WARMUP_LOG, startup_error

KS = "2,4,8,16,32,64"
DRAFT_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
DRAFT_RPC_PORT = "30119"
# Root is full. Bulky logs live here and are linked back into raw/.
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-18-a")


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
        self.proxy = None
        self.proxy_log = None
        self.proxy_delta = None

    def fit_file(self, role, name="clear_tree_fit.json"):
        return f"{self._root(role)}/{name}"

    def launch_argv(self, role, mode, group, init, action, lock_k=None, rho=None):
        vals = {key: self.cfg[role][key] for key in ("ROOT", "MODEL", "DEVICE", "HTTP_PORT")}
        vals.update(self.shared, PARSER=f"{self.work}/parse_argv.py",
                    TP=self.cfg[role]["TP"], MM=self.cfg[role]["MM"])
        if role == "draft":
            vals["RPC_PORT"] = DRAFT_RPC_PORT
        extras = []
        if lock_k is not None:
            extras.append(f"CT_LOCK_K={int(lock_k)}")
        if rho is not None and float(rho) != 1.0:
            extras.append(f"CT_PRICE_SCALE={rho}")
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
                            "installed |ntpb_options=|server_args=")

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
            if prefit:
                greedy = self.fit_file("draft")
                absent = sum(line.endswith(f"no fit file at {greedy}") for line in text.splitlines())
                return http and init_ok and DRAFT_READY in text and switches and absent == 1 and "wrote fit file" not in text
            stashed = f"stashed fit file {self.fit_file('draft')} for the Target header check"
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
        draft_text = self.logpart("draft", "00", "Capturing: bs=")
        captures = {(int(a), int(n)) for a, n in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", draft_text)}
        (out / "draft-captures.txt").write_text(draft_text)
        base.write_json(out / "draft-captures.json", sorted(captures))
        require_layer_cells(payload, captures)
        (out / "clear_tree_fit.json.sha256").write_text(f"{live[0]}  clear_tree_fit.json\n")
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
                number, str(row["concurrency"]), dest, row["dataset"], str(row["items"])]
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
        if any(item.get("spec_fallback_ct") != 0 for item in rows):
            raise CellFault("B", f"trial {number}: client fallback")
        accuracy = rescore_gsm8k(paths[0]) if row["dataset"] == "gsm8k" else None
        http_ok = re.findall(r'"POST /flush_cache(?:\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        ranks = [len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) for rank in ("0", "1")]
        if http_ok != ["200"] or ranks != [1, 1]:
            raise CellFault("B", f"trial {number}: flush not confirmed")
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        full = draft_log.read_text(encoding="utf-8", errors="replace")
        counted = check_cell(full, rows, row, draft_log, paths[0], out / "check_wcpg_widths.json")
        metrics.update(trial=number, group=row["group"], config=row["config"], rho=row["rho"],
                       block=row["block"], label=row["label"], scenario=row["scenario"],
                       dataset=row["dataset"], accuracy=accuracy,
                       delta_ms=int(row["delta_ms"]), direction=row["direction"],
                       repeat=int(row["repeat"]),
                       concurrency=int(row["concurrency"]), items=int(row["items"]), **counted)
        base.write_json(out / "metrics.json", metrics)
        print(f"trial {number} {metrics['verdict']} decode_tok_s={metrics['decode_tok_s']} "
              f"output_tok_s={metrics['output_tok_s']} measured_rounds={counted['measured_rounds']}",
              flush=True)
        return metrics

    def prefit(self):
        raise RuntimeError("this run reuses the 14-f greedy fit and does not prefit")

    def proxy_connection_count(self):
        if self.proxy_log is None or not self.proxy_log.is_file():
            return 0
        return self.proxy_log.read_text(encoding="utf-8", errors="replace").count("[proxy] connection")

    def assert_proxy_port_free(self):
        result = subprocess.run(
            ["ss", "-H", "-ltn", "sport = :30019"],
            capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError("could not inspect port 30019")
        if result.stdout.strip():
            raise RuntimeError("port 30019 is already listening; refusing to adopt it")

    def start_proxy(self, delta):
        directory = RAW / "proxy"
        directory.mkdir(exist_ok=True)
        self.proxy_log = directory / f"delta-{int(delta)}.log"
        command = [sys.executable, "-B", str(TOOLS / "delay_proxy.py"),
                   "--listen-host", "127.0.0.1", "--listen-port", "30019",
                   "--upstream-host", "127.0.0.1", "--upstream-port", DRAFT_RPC_PORT,
                   "--rtt-ms", str(int(delta))]
        offset = self.proxy_log.stat().st_size if self.proxy_log.exists() else 0
        handle = self.proxy_log.open("ab")
        self.proxy = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        handle.close()
        self.proxy_delta = int(delta)
        needle = f"+{float(int(delta)):.1f} ms RTT"
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if self.proxy.poll() is not None:
                    raise CellFault("B", f"delay proxy exited {self.proxy.returncode}")
                text = self.proxy_log.read_text(encoding="utf-8", errors="replace")[offset:]
                if needle in text:
                    break
                time.sleep(0.2)
            else:
                raise CellFault("B", "delay proxy did not print its listen line")
        except Exception:
            self.stop_proxy()
            raise
        print(f"delay proxy pid {self.proxy.pid} delta={int(delta)}", flush=True)

    def probe_proxy(self):
        self.assert_proxy_port_free()
        for delta in (0, 20):
            self.start_proxy(delta)
            self.stop_proxy()
            self.assert_proxy_port_free()
        print("delay proxy listen lines for +0.0 and +20.0 ms RTT passed", flush=True)

    def stop_proxy(self):
        if self.proxy is None:
            return
        if self.proxy.poll() is None:
            self.proxy.terminate()
            try:
                self.proxy.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proxy.kill()
                self.proxy.wait(timeout=10)
        self.proxy = None

    def ensure_proxy(self, delta):
        if self.proxy is not None and self.proxy_delta == int(delta) and self.proxy.poll() is None:
            return
        self.stop_proxy()
        self.start_proxy(delta)

    def wait_proxy_growth(self, before):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proxy is None or self.proxy.poll() is not None:
                raise CellFault("B", "delay proxy exited while waiting for a connection")
            if self.proxy_connection_count() > before:
                return
            time.sleep(5)
        raise CellFault("B", "delay proxy accepted no new connection")

    def _void(self, row, message):
        number = row["trial"]
        dest = RAW / number
        dest.mkdir(exist_ok=True)
        record = {
            "trial": number, "verdict": f"作废：{message}", "tier": "B",
            "config": row["config"], "dataset": row["dataset"], "rho": row["rho"],
            "block": row["block"], "concurrency": int(row["concurrency"]),
            "group": row["group"], "label": row["label"],
            "delta_ms": int(row["delta_ms"]), "direction": row["direction"],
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
        self.start("target", mode, "online", "none", out)
        self.wait_reuse_target(out, True, seconds)

    def _one_cell(self, row, digest, out):
        before = self.proxy_connection_count()
        if "draft" in self.owned:
            self.stop_role("draft", out)
        restart = (self.proxy is None or self.proxy.poll() is not None
                   or self.proxy_delta != int(row["delta_ms"]))
        self.ensure_proxy(row["delta_ms"])
        if restart:
            before = self.proxy_connection_count()
        rho = row["rho"]
        lock = row["lock_k"]
        number = row["trial"]
        try:
            self.validate_argv(
                "draft", "reuse", row["group"], "none", out / f"parse-draft-{number}.txt", lock, rho)
            self.start("draft", number, row["group"], "none", out, lock, rho)
            self.wait_draft(number, row["group"], rho, False)
        except CellFault:
            raise
        except RuntimeError as exc:
            raise CellFault("B", f"draft start: {exc}") from exc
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
        self.wait_proxy_growth(before)
        self.assert_fit_unchanged(digest)
        metrics = self.client(row)
        if self.target_starts > 1:
            metrics["target_start"] = self.target_starts
            base.write_json(RAW / number / "metrics.json", metrics)
        self.assert_fit_unchanged(digest)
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
        self.probe_proxy()
        out = RAW / "reuse"
        out.mkdir()
        self.target_starts = 0
        self.consecutive_b = 0
        self.validate_argv("target", "reuse", "online", "none", out / "parse-target.txt")
        official = trials()
        results = []
        for start in range(0, len(official), 4):
            block = official[start:start + 4]
            block_results, voids = self._run_block(block, digest, out)
            results.extend(block_results)
            results.extend(self._rerun(voids, digest, out))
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
        digest = APPROVED_FIT_SHA
        self.assert_fit_unchanged(digest)
        try:
            return self.ablation(digest)
        finally:
            self.assert_fit_unchanged(digest)

    def _retire_fits(self):
        script = (
            "set -euo pipefail; shopt -s nullglob; src=$1; dest=$2; mkdir -p -- \"$dest\"; "
            "for path in \"$src\"/clear_tree_fit*.json \"$src\"/clear_tree_fit*.json.tmp; do "
            "mv -- \"$path\" \"$dest/\"; done; "
            "left=$(find \"$src\" -maxdepth 1 \\( -name 'clear_tree_fit*.json' -o -name 'clear_tree_fit*.json.tmp' \\) -print -quit); "
            "test -z \"$left\""
        )
        for role in base.ROLES:
            remote = f"{self.work}/retired-fits-{role}"
            result = self.container(
                role, "bash", "-c", script, "retire-fits", self._root(role), remote, check=False)
            require(result.returncode == 0, f"{role} fit files are still in the package")

    def cleanup(self, out):
        errors = []
        for role in ("target", "draft"):
            try:
                self.stop_role(role, out)
            except Exception as exc:
                errors.append(f"{role} stop: {exc}")
        try:
            self.stop_proxy()
        except Exception as exc:
            errors.append(f"proxy stop: {exc}")
        try:
            self._retire_fits()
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
            subprocess.run([sys.executable, "-B", str(TOOLS / "table_metrics.py")], check=False)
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
            subprocess.run([sys.executable, "-B", str(TOOLS / "table_metrics.py")], check=False)
            subprocess.run([sys.executable, "-B", str(TOOLS / "seal.py")], check=False)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
