#!/usr/bin/env python3
"""2026-12-16-a CUDA W-CPG driver for the table 14 rerun.

Steps: recheck, preflight, freeze, sync, run. No credentials are stored here.
"""
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from table_metrics import W_CPG_LINE, W_PGC_LINE, classify, formal_ids, load_rounds
from trial_accept import (
    WIDTH_TEXT,
    KS_TEXT,
    WIDTHS,
    CellFault,
    check_cell,
    switch_line,
)

RUN = Path(__file__).resolve().parents[1]
TOOLS = RUN / "tools"
RAW = RUN / "raw"
SYNC = RAW / "sync"
REPO = RUN.parents[4]
PKG = REPO / "python/sglang/srt/speculative/clear_tree_remote"
SPILL = Path("/home_18T/liujg/tmp/ct-2026-12-16-a")
REMOTE = "ljg@172.22.14.162"
REMOTE_ROOT = "/home/ljg/workspace/sglang"
REMOTE_PKG = REMOTE_ROOT + "/python/sglang/srt/speculative/clear_tree_remote"
LOCAL_ROOT = "/home/liujg/workspace/sglang"
CONTAINER = "liujg_sglang"
CONTROL = "/tmp/ct-2026-12-16-a-cm"
PRIOR = SYNC / "prior-fits"
META = json.loads((RUN / "meta.json").read_text())
TEXT_LOCAL = "/home_18T/liujg/alpaca_and_MT_bench_and_humaneval"
GSM_LOCAL = "/home_18T/liujg/grade-school-math-master"
DRAFT_READY = "Draft scheduler ready width=8 max_depth=10 tau=0.5"
FREEZE = SYNC / "execution-script-hashes.txt"
SIGNAL_MEMBER = r'''
import errno, os, signal, sys
pid, sid, stamp, uid = map(int, sys.argv[1:])
fd = None
try:
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(pid)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EPERM):
                raise
    path = f"/proc/{pid}"
    with open(path + "/stat") as handle:
        fields = handle.read().rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        sys.exit(4)
    if (int(fields[3]), int(fields[19]), os.stat(path).st_uid) != (sid, stamp, uid):
        sys.exit(5)
    if fd is not None:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    else:
        os.kill(pid, signal.SIGTERM)
except (FileNotFoundError, ProcessLookupError):
    sys.exit(4)
finally:
    if fd is not None:
        os.close(fd)
'''


class Stop(RuntimeError):
    """A-tier: the rest of the matrix does not start."""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ssh_env():
    env = os.environ.copy()
    require(env.get("CT_SSH_PASS"), "CT_SSH_PASS is not set")
    env["SSH_ASKPASS"] = str(TOOLS / "askpass.sh")
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env.setdefault("DISPLAY", ":0")
    return env


def run(argv, *, label, check=True, capture=True, env=None):
    result = subprocess.run(
        [str(item) for item in argv],
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        env=env,
    )
    if check and result.returncode != 0:
        detail = ""
        if capture:
            detail = (result.stderr or result.stdout or "")[-400:]
        raise RuntimeError(f"{label} exited {result.returncode} {detail}")
    return result


def remote(argv, **kwargs):
    encoded = base64.b64encode(shlex.join(str(item) for item in argv).encode()).decode()
    command = [
        "ssh", "-n",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=15",
        "-o", "PreferredAuthentications=password",
        "-o", "PubkeyAuthentication=no",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "ControlMaster=auto",
        "-o", "ControlPersist=600",
        "-o", f"ControlPath={CONTROL}",
        REMOTE,
        f"printf %s {encoded} | base64 -d | bash",
    ]
    return run(command, env=ssh_env(), **kwargs)


def local_docker(*args, **kwargs):
    return run(["docker", *args], **kwargs)


def container(role, *argv, **kwargs):
    kwargs.setdefault("label", f"{role} container")
    if role == "draft":
        return local_docker("exec", CONTAINER, *argv, **kwargs)
    return remote(["docker", "exec", CONTAINER, *argv], **kwargs)


def host(role, argv, **kwargs):
    if role == "draft":
        return run(argv, **kwargs)
    return remote(argv, **kwargs)


class Driver:
    def __init__(self):
        self.owned = {}
        self.attempted = set()
        self.draft_mode = None
        self.target_mode = None
        self.fit_digest = None
        self.target_restarts = 0
        self.consecutive_b = 0
        self.target_launch = 0
        self.draft_work = str(SPILL)
        self.target_work = "/tmp/ct-2026-12-16-a"
        self.rpc_addr = None

    def notes(self):
        path = SYNC / "notes.json"
        if path.is_file():
            return json.loads(path.read_text())
        return {}

    def save_notes(self, **updates):
        data = self.notes()
        data.update(updates)
        write_json(SYNC / "notes.json", data)

    def precheck(self, role, dest):
        script = TOOLS / "precheck.sh" if role == "draft" else f"{self.target_work}/precheck.sh"
        result = host(role, ["bash", script, role], label=f"{role} precheck", check=False)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(result.stdout or "")
        require(result.returncode == 0, f"{role} precheck failed: {dest}")
        require(result.stdout.rstrip().endswith(f"{role}_ports_and_service_precheck OK"),
                f"{role} precheck did not finish clean")

    def tunnel_snapshot(self):
        script = r'''
import json, os
from pathlib import Path
rows = []
for line in Path("/proc").iterdir():
    if not line.name.isdigit():
        continue
    try:
        cmd = Path(f"/proc/{line.name}/cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
        if "ssh -N" not in cmd or "awk" in cmd:
            continue
        stat = Path(f"/proc/{line.name}/stat").read_text().rsplit(")", 1)[1].split()
        status = Path(f"/proc/{line.name}/status").read_text()
        uid = next(item.split()[1] for item in status.splitlines() if item.startswith("Uid:"))
        rows.append(dict(pid=int(line.name), start_ticks=stat[19], uid=uid, cmd=cmd.strip()))
    except (FileNotFoundError, ProcessLookupError, IndexError, StopIteration):
        continue
boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
print(json.dumps(dict(boot_id=boot, tunnels=rows), sort_keys=True))
'''
        local = run([sys.executable, "-B", "-c", script], label="local tunnels")
        remote_rows = remote(["python3", "-B", "-c", script], label="remote tunnels", check=False)
        require(remote_rows.returncode == 0,
                "could not read tunnels on 162: " + (remote_rows.stderr or remote_rows.stdout or "")[-300:])
        payload = {
            "local": json.loads(local.stdout),
            "remote": json.loads(remote_rows.stdout),
        }
        return payload

    def identity(self, role, pid):
        script = str(TOOLS / "process_identity.py") if role == "draft" else f"{self.target_work}/process_identity.py"
        result = host(role, [sys.executable if role == "draft" else "python3", "-B", script, str(pid)],
                      label=f"{role} identity", check=False)
        if result.returncode == 0:
            return dict(line.split(maxsplit=1) for line in result.stdout.splitlines())
        present = host(role, ["test", "-d", f"/proc/{pid}"], label=f"{role} pid", check=False)
        require(present.returncode == 1, f"{role} process identity could not be read")
        return None

    def log_from(self, role, mode, offset):
        work = self.draft_work if role == "draft" else self.target_work
        path = f"{work}/{mode}/{role}.log"
        script = f"tail -c +{int(offset) + 1} -- {shlex.quote(path)}"
        result = container(role, "bash", "-lc", script, check=False)
        return result.stdout or ""

    def live_members(self, role):
        if role == "draft":
            result = local_docker("top", CONTAINER, "-eo", "pid,sid,stat", label="draft process list")
        else:
            result = remote(["docker", "top", CONTAINER, "-eo", "pid,sid,stat"], label="target process list")
        rows = result.stdout.splitlines()
        require(rows and rows[0].split()[:3] == ["PID", "SID", "STAT"], f"{role} unexpected process listing")
        found = []
        for line in rows[1:]:
            pid, sid, state = line.split()[:3]
            if not state.startswith("Z"):
                found.append((int(pid), int(sid)))
        return found

    def discover_owner(self, role, mode):
        work = self.draft_work if role == "draft" else self.target_work
        for _ in range(30):
            result = container(role, "cat", f"{work}/{mode}/leader.pid", check=False)
            parts = (result.stdout or "").split()
            if result.returncode == 0 and len(parts) == 2 and all(item.isdigit() for item in parts):
                inner, start_ticks = parts
                found = []
                for pid, sid in self.live_members(role):
                    if pid != sid:
                        continue
                    state = self.identity(role, pid)
                    if (state and state.get("container_nspid") == inner and state.get("state") != "Z"
                            and state.get("start_ticks") == start_ticks):
                        found.append(state)
                require(len(found) <= 1, f"{role} launcher identity is ambiguous")
                if found:
                    return found[0]
            time.sleep(1)
        raise RuntimeError(f"cannot establish {role} launcher identity")

    def launch_env(self, role, mode, group):
        if role == "draft":
            values = dict(ROOT=LOCAL_ROOT, MODEL=META["draft_model"], DEVICE="0", TP="1",
                          HTTP_PORT="30001")
        else:
            values = dict(ROOT=REMOTE_ROOT, MODEL=META["target_model"], DEVICE="0,1", TP="2",
                          HTTP_PORT="30000")
        values.update(RPC_ADDR=self.rpc_addr, RPC_PORT=str(META["rpc_port"]),
                      PARSER=f"{self.target_work if role == 'target' else str(TOOLS)}/parse_argv.py")
        return ["env", *(f"CT_{key}={value}" for key, value in values.items()),
                "bash", f"{self.target_work if role == 'target' else str(TOOLS)}/server.sh",
                role, mode, group, "parse"]

    def validate_argv(self, role, mode, group, dest):
        argv = self.launch_env(role, mode, group)
        result = container(role, *argv, check=False)
        dest.write_text((result.stdout or "") + (result.stderr or ""))
        require(result.returncode == 0, f"{role} argv parse failed")
        expected = {
            "role": role,
            "on_npu": "False",
            "page": "1",
            "attention_backend": "triton",
            "verify": "greedy",
            "depth": "10",
            "steps": "10",
            "cuda_graph_bs": "1,2,4",
            "widths": "2,4,8,16,32,64",
            "ks": "2,4,8,16,32,64",
            "capacity": "64" if role == "draft" else "65",
            "tp": "1" if role == "draft" else "2",
            "mem_fraction_static": "0.6" if role == "draft" else "0.8",
        }
        lines = set(result.stdout.splitlines())
        require(all(f"{key} {value}" in lines for key, value in expected.items()),
                f"{role} resolved settings differ")

    def start(self, role, mode, group, out):
        self.precheck(role, out / f"precheck-{role}-{mode}.txt")
        work = self.draft_work if role == "draft" else self.target_work
        container(role, "mkdir", "-p", f"{work}/{mode}")
        server_mode = "prefit" if group == "prefit" else "reuse"
        serve = self.launch_env(role, server_mode, group)
        serve[-1] = "serve"
        command = shlex.join(serve)
        shell = (
            'read -r stat < "/proc/$$/stat" && fields=${stat##*) } && '
            'read -r -a proc <<< "$fields" && '
            f'printf "%s %s\\n" "$$" "${{proc[19]}}" > {shlex.quote(work + "/" + mode + "/leader.pid")} && '
            f'exec {command} > {shlex.quote(work + "/" + mode + "/" + role + ".log")} 2>&1'
        )
        wrapped = f"nohup setsid bash -c {shlex.quote(shell)} >/dev/null 2>&1 &"
        self.attempted.add(role)
        container(role, "bash", "-lc", wrapped)
        self.owned[role] = self.discover_owner(role, mode)
        write_json(out / f"{role}-identity.json", self.owned[role])
        if role == "draft":
            self.draft_mode = mode
        else:
            self.target_mode = mode
            self.target_launch += 1
        print(f"{mode} {role} launched host pid {self.owned[role]['pid']}", flush=True)

    def assert_owner(self, role):
        owner = self.owned[role]
        state = self.identity(role, owner["pid"])
        keep = ("pid", "nspid", "container_nspid", "sid", "start_ticks", "uid", "boot_id")
        require(state and state.get("state") != "Z"
                and all(state.get(key) == owner.get(key) for key in keep),
                f"{role} is no longer the live owned process")

    def log_text(self, role, mode):
        work = self.draft_work if role == "draft" else self.target_work
        result = container(role, "bash", "-lc", f"tail -c +1 -- {shlex.quote(work + '/' + mode + '/' + role + '.log')}",
                           check=False)
        return result.stdout or ""

    def log_grep(self, role, mode, pattern):
        work = self.draft_work if role == "draft" else self.target_work
        path = f"{work}/{mode}/{role}.log"
        result = container(role, "awk", "-v", f"p={pattern}", "$0 ~ p {print}", path, check=False)
        return result.stdout or ""

    def log_size(self, role, mode):
        work = self.draft_work if role == "draft" else self.target_work
        result = container(role, "stat", "-c", "%s", f"{work}/{mode}/{role}.log", check=False)
        if result.returncode != 0:
            return 0
        return int(result.stdout.strip() or "0")

    def http_ready(self, role):
        port = "30001" if role == "draft" else "30000"
        probe = (
            "python3 -c \"import urllib.request,sys; "
            "sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/health', timeout=5).status==200 else 1)\""
            % port
        )
        result = container(role, "bash", "-lc", probe, check=False)
        return result.returncode == 0

    def wait_progress(self, role, mode, label, ready, idle_seconds, limit_seconds):
        last = None
        idle_since = time.monotonic()
        deadline = time.monotonic() + limit_seconds
        while time.monotonic() < deadline:
            self.assert_owner(role)
            if role == "target" and "draft" in self.owned:
                self.assert_owner("draft")
            if ready():
                return
            size = self.log_size(role, mode)
            if size != last:
                print(f"{mode} {label} log {size} bytes", flush=True)
                last = size
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since > idle_seconds:
                raise RuntimeError(f"{label} stopped advancing")
            time.sleep(20)
        raise RuntimeError(f"{label} readiness deadline exceeded")

    def draft_gate(self, mode, group, prefit):
        expected = switch_line(group, 1.0)

        def ready():
            text = self.log_grep(
                "draft", mode,
                "largest_prefix|spec_shape_mismatch|prefit started|need_prefit|ablation switches|"
                "top1 EMA|width-wise paired gain|width-wise child-scored|hold axis=|"
                "Draft scheduler ready|no fit file|wrote fit file|clear_tree_widths=|clear_tree_ks=",
            )
            if "largest_prefix" in text:
                raise Stop("draft logged largest_prefix")
            if "spec_shape_mismatch" in text:
                raise CellFault("B", "spec_shape_mismatch")
            if "prefit started" in text or "need_prefit" in text:
                raise Stop("draft requested a fit refill")
            switches = [line for line in text.splitlines() if "ablation switches" in line]
            if any(expected not in line for line in switches):
                raise CellFault("B", "ablation switch line differs")
            if any("top1 EMA p_init=" in line for line in text.splitlines()):
                raise CellFault("B", "top1 EMA init logged")
            if any(W_PGC_LINE in line for line in text.splitlines()):
                raise CellFault("B", "W-PGC ready line logged")
            calibrations = [line for line in text.splitlines() if W_CPG_LINE in line]
            if group == "main":
                if len(calibrations) > 1:
                    raise CellFault("B", "W-CPG ready line repeated")
                armed = len(calibrations) == 1
            elif calibrations:
                raise CellFault("B", "prefit logged a W-CPG ready line")
            else:
                armed = True
            hold = [line for line in text.splitlines() if "hold axis=" in line]
            hold_ok = any(
                "hold axis=mean_prefix" in line and re.search(r"graph_batches=\[([^\]]*)\]", line)
                and {1, 2, 4} <= {int(item) for item in re.search(r"graph_batches=\[([^\]]*)\]", line).group(1).split(",") if item.strip()}
                for line in hold
            )
            http = self.http_ready("draft")
            if prefit:
                absent = sum(line.endswith("no fit file at " + self.fit_path("draft")) for line in text.splitlines())
                # The hold axis is chosen from the Target header, so it is checked after the Target starts.
                return http and armed and DRAFT_READY in text and switches and absent == 1 and "wrote fit file" not in text
            # A new Draft learns the hold axis from the first Target prefill, so the
            # client is what delivers it after the opening FIT handshake is already ready.
            return (http and armed and DRAFT_READY in text and switches
                    and WIDTH_TEXT in text and KS_TEXT in text and "wrote fit file" not in text)

        try:
            self.wait_progress("draft", mode, "draft", ready, 600, 2400)
        except Stop:
            raise
        except RuntimeError as exc:
            raise CellFault("B", f"draft not ready: {exc}") from exc

    def fit_path(self, role):
        root = LOCAL_ROOT if role == "draft" else REMOTE_ROOT
        return f"{root}/python/sglang/srt/speculative/clear_tree_remote/clear_tree_fit.json"

    def wait_prefit(self, out):
        def ready():
            draft = self.log_grep("draft", self.draft_mode, "spec_shape_mismatch|wrote fit file")
            target = self.log_grep(
                "target", self.target_mode,
                "spec_shape_mismatch|current_seed|illegal memory access|NCCL error|prefit started|"
                "prefit driver finished|Capturing: bs=|CLEAR fit_state|wrote fit file",
            )
            if "spec_shape_mismatch" in draft or "spec_shape_mismatch" in target:
                raise Stop("spec shape mismatch during prefit")
            if "current_seed" in target or "illegal memory access" in target or "NCCL error" in target:
                raise Stop("target startup fault during prefit")
            hold = self.log_grep("draft", self.draft_mode, "largest_prefix|hold axis=")
            if "largest_prefix" in hold:
                raise Stop("draft logged largest_prefix")
            hold_ok = any(
                "hold axis=mean_prefix" in line and re.search(r"graph_batches=\[([^\]]*)\]", line)
                and {1, 2, 4} <= {int(item) for item in re.search(r"graph_batches=\[([^\]]*)\]", line).group(1).split(",") if item.strip()}
                for line in hold.splitlines()
            )
            writes = [line for line in draft.splitlines() if "wrote fit file" in line]
            captures = {(int(batch), int(ntpb))
                        for batch, ntpb in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", target)}
            states = fit_states(target)
            done = (hold_ok
                    and target.count("[CLEAR] prefit started") == 1
                    and re.findall(r"prefit driver finished state=(\w+)", target) == ["ready"]
                    and len(writes) == 1
                    and all(states.get(rank, {}).get("state") == "ready" for rank in ("0", "1"))
                    and {1, 2, 4} <= {batch for batch, _ntpb in captures}
                    and self.http_ready("target") and self.http_ready("draft"))
            if done:
                (out / "target-captures.txt").write_text(target)
                write_json(out / "target-captures.json", sorted(captures))
            return done

        self.wait_progress("target", self.target_mode, "prefit", ready, 600, 7200)

    def wait_fit_ready(self, out):
        def ready():
            text = self.log_grep(
                "target", self.target_mode,
                "prefit started|wrote fit file|need_prefit|CLEAR fit_state",
            )
            if "prefit started" in text or "wrote fit file" in text or "need_prefit" in text:
                raise Stop("reuse launch started a prefit")
            states = fit_states(text)
            return all(states.get(rank, {}).get("state") == "ready" for rank in ("0", "1"))

        try:
            self.wait_progress("target", self.target_mode, "fit", ready, 600, 900)
        except Stop:
            raise
        except RuntimeError as exc:
            raise CellFault("B", f"target fit_state not ready: {exc}") from exc

    def wait_reuse_target(self, out):
        def ready():
            text = self.log_grep(
                "target", self.target_mode,
                "prefit started|wrote fit file|need_prefit|spec_shape_mismatch|current_seed|"
                "Capturing: bs=|CLEAR fit_state",
            )
            draft = self.log_grep("draft", self.draft_mode, "need_prefit|spec_shape_mismatch")
            if "prefit started" in text or "wrote fit file" in text or "need_prefit" in draft:
                raise Stop("reuse launch started a prefit")
            if "spec_shape_mismatch" in text or "current_seed" in text:
                raise CellFault("B", "target reuse fault")
            states = fit_states(text)
            captures = {(int(batch), int(ntpb))
                        for batch, ntpb in re.findall(r"Capturing: bs=(\d+), ntpb=(\d+)", text)}
            fit_ready = all(states.get(rank, {}).get("state") == "ready" for rank in ("0", "1"))
            # The handshake needs a live Draft. The opening wait only proves the Target captured.
            if "draft" in self.owned and not fit_ready:
                return False
            ok = ({1, 2, 4} <= {batch for batch, _ntpb in captures}
                  and self.http_ready("target"))
            if ok:
                write_json(out / "target-captures.json", sorted(captures))
            return ok

        try:
            self.wait_progress("target", self.target_mode, "target", ready, 600, 5400)
        except RuntimeError as exc:
            if self.target_restarts >= 2:
                raise Stop(f"target failed after two restarts: {exc}") from exc
            raise

    def copy_log(self, role, mode, dest):
        work = self.draft_work if role == "draft" else self.target_work
        source = f"{work}/{mode}/{role}.log"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if role == "draft" and Path(source).is_file():
            if Path(source).resolve() == dest.resolve():
                return
            if dest.is_symlink() or dest.exists():
                dest.unlink()
            dest.symlink_to(source)
            return
        if role == "draft":
            local_docker("cp", f"{CONTAINER}:{source}", str(dest), label="draft log copy", capture=False)
        else:
            remote_name = f"/tmp/ct-2026-12-16-a-{dest.name}"
            remote(["docker", "cp", f"{CONTAINER}:{source}", remote_name], label="target log stage", capture=False)
            run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", f"{REMOTE}:{remote_name}", str(dest)],
                env=ssh_env(), label="target log copy", capture=False)

    def stop(self, role, out):
        if role not in self.owned:
            return
        owner = self.owned[role]
        sid = int(owner["sid"])
        evidence = {"signals": []}
        try:
            for _ in range(30):
                current = self.identity(role, owner["pid"])
                if current and current.get("start_ticks") != owner.get("start_ticks"):
                    raise RuntimeError(f"{role} leader identity changed")
                members = [pid for pid, sess in self.live_members(role) if sess == sid]
                if not members:
                    return
                for pid in members:
                    member = self.identity(role, pid)
                    if not member or member.get("state") == "Z":
                        continue
                    require(member.get("sid") == str(sid) and member.get("boot_id") == owner.get("boot_id"),
                            f"{role} session identity changed")
                    result = container(
                        role, "python3", "-B", "-c", SIGNAL_MEMBER,
                        member["container_nspid"], owner["container_nspid"], member["start_ticks"], member["uid"],
                        check=False,
                    )
                    evidence["signals"].append({"pid": pid, "exit": result.returncode})
                    require(result.returncode in (0, 4), f"{role} TERM failed")
                time.sleep(2)
            raise RuntimeError(f"{role} owned session still live")
        finally:
            write_json(out / f"{role}-cleanup.json", evidence)
            self.owned.pop(role, None)

    def finished_cell(self, number):
        path = self.cell_dir(number) / "metrics.json"
        if not path.is_file():
            return None
        row = json.loads(path.read_text())
        if row.get("trial") == number and row.get("verdict") == "通过":
            return row
        return None

    def cell_dir(self, number):
        path = RAW / number
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_fit(self, out):
        local = out / "clear_tree_fit.json"
        source = self.fit_path("draft")
        if Path(source).is_file():
            shutil.copy2(source, local)
        else:
            local_docker("cp", f"{CONTAINER}:{source}", str(local), label="fit copy", capture=False)
        digest = sha_file(local)
        (out / "clear_tree_fit.json.sha256").write_text(digest + "\n")
        fit = json.loads(local.read_text())
        check_fit(fit)
        self.fit_digest = digest
        self.save_notes(fit_sha256=digest, fit_fingerprint=fit.get("plan", {}).get("fingerprint"))
        return digest

    def wait_client(self, number, exit_path, client_pid):
        deadline = time.monotonic() + 6 * 3600
        try:
            while time.monotonic() < deadline:
                self.assert_owner("target")
                if "draft" in self.owned:
                    self.assert_owner("draft")
                probe = container(
                    "target", "bash", "-lc",
                    f"if [[ -s {shlex.quote(exit_path)} ]]; then tr -cd 0-9 < {shlex.quote(exit_path)}; exit 0; fi; exit 1",
                    check=False,
                )
                if probe.returncode == 0 and probe.stdout.strip().isdigit():
                    return int(probe.stdout.strip())
                time.sleep(20)
        except Exception:
            self.stop_client(client_pid)
            raise
        self.stop_client(client_pid)
        raise CellFault("B", f"trial {number} client still running after 6 hours")

    def stop_client(self, client_pid):
        if not client_pid.isdigit():
            return
        script = (
            "import os,signal,sys\n"
            "pid=int(sys.argv[1])\n"
            "try:\n"
            " cmd=open(f'/proc/{pid}/cmdline','rb').read().replace(b'\\x00',b' ').decode(errors='replace')\n"
            "except FileNotFoundError:\n"
            " raise SystemExit(0)\n"
            "if 'run-client.sh' not in cmd and 'eval_spectre_' not in cmd:\n"
            " raise SystemExit(0)\n"
            "os.killpg(pid, signal.SIGTERM)\n"
        )
        container("target", "python3", "-B", "-c", script, client_pid, check=False)

    def client(self, row, number):
        out = self.cell_dir(number)
        dest = f"{self.target_work}/{number}"
        container("target", "bash", "-lc", f"mkdir -p {shlex.quote(dest)} && rm -f {shlex.quote(dest)}/client.*")
        draft_before = self.log_size("draft", self.draft_mode)
        target_before = self.log_size("target", self.target_mode)
        write_json(out / "log-offsets.json", {"draft": draft_before, "target": target_before})
        args = [
            "env",
            "CT_HTTP_ADDR=127.0.0.1",
            "CT_HTTP_PORT=30000",
            f"CT_CLIENT_DIR={self.target_work}/client",
            f"CT_TEXT_ROOT={META['text_root_remote']}",
            f"CT_GSM8K_TEST={META['gsm8k_root_remote']}/grade_school_math/data/test.jsonl",
            f"CT_GSM8K_TRAIN={META['gsm8k_root_remote']}/grade_school_math/data/train.jsonl",
            "bash", f"{self.target_work}/run-client.sh",
            row["trial"], row["dataset"], str(row["concurrency"]), dest,
        ]
        exit_path = f"{dest}/client.exit"
        print(f"trial {number} {row['label']} started", flush=True)
        inner = (
            f"{shlex.join(args)} > {shlex.quote(dest + '/client.stdout')} 2>&1; "
            f"echo $? > {shlex.quote(exit_path)}"
        )
        wrapped = f"nohup setsid bash -c {shlex.quote(inner)} >/dev/null 2>&1 & echo $!"
        container("target", "bash", "-lc", f"rm -f {shlex.quote(exit_path)}")
        started = container("target", "bash", "-lc", wrapped)
        client_pid = started.stdout.strip()
        code = self.wait_client(number, exit_path, client_pid)
        (out / "exit-code.txt").write_text(f"{code if code is not None else ''}\n")
        pull = f"/tmp/ct-pull-{number}"
        remote(["rm", "-rf", pull], label="clear pull dir")
        remote(["mkdir", "-p", pull], label="pull dir")
        remote(["docker", "cp", f"{CONTAINER}:{dest}/.", pull], label="client copy out", capture=False)
        local_pull = out / "pull"
        if local_pull.exists():
            shutil.rmtree(local_pull)
        run(["scp", "-r", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", f"{REMOTE}:{pull}", str(local_pull)],
            env=ssh_env(), label="client scp", capture=False)
        for item in local_pull.iterdir():
            target = out / item.name
            if target.exists() or target.is_symlink():
                target.unlink()
            item.rename(target)
        local_pull.rmdir()
        draft_dest = SPILL / number / "draft.log"
        draft_dest.parent.mkdir(parents=True, exist_ok=True)
        self.copy_log("draft", self.draft_mode, draft_dest)
        link = out / "draft.log"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(draft_dest)
        flush = self.log_from("target", self.target_mode, target_before)
        (out / "target-flush.txt").write_text(flush)
        paths = [path for path in out.glob("client*.jsonl") if "rescored" not in path.name]
        if code != 0 or len(paths) != 1:
            raise CellFault("B", f"trial {number} client failed or JSONL is not unique")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
        if len(rows) != int(row["items"]) or any(item.get("error") for item in rows):
            raise CellFault("B", f"trial {number} did not return {row['items']} successes")
        if any(item.get("spec_fallback_ct") not in (0, None) and item.get("spec_fallback_ct") != 0 for item in rows):
            raise CellFault("B", f"trial {number} client fallback")
        http_ok = re.findall(r'"POST /flush_cache(?:\?[^" ]*)? HTTP/\S+" (\d+)', flush)
        rank_ok = all(len(re.findall(rf"\bTP{rank}\].*Cache flushed successfully", flush)) >= 1 for rank in ("0", "1"))
        if http_ok != ["200"] or not rank_ok:
            raise CellFault("B", f"trial {number} flush was not confirmed")
        full = draft_dest.read_text(encoding="utf-8", errors="replace")
        if "largest_prefix" in full:
            raise Stop(f"trial {number} draft logged largest_prefix")
        hold_ok = any(
            "hold axis=mean_prefix" in line and re.search(r"graph_batches=\[([^\]]*)\]", line)
            and {1, 2, 4} <= {int(item) for item in re.search(r"graph_batches=\[([^\]]*)\]", line).group(1).split(",") if item.strip()}
            for line in full.splitlines()
        )
        if not hold_ok:
            raise CellFault("B", f"trial {number} hold axis was not mean_prefix with batches 1, 2, 4")
        if "current_seed" in full or "illegal memory access" in flush or "NCCL error" in flush:
            raise CellFault("B", f"trial {number} device fault")
        counted = check_cell(full, rows, row, draft_dest, paths[0], out / "check_wcpg_widths.json")
        invalid = hold_invalid(full, rows)
        if invalid:
            raise CellFault("B", f"trial {number} hold_invalid={invalid}")
        counted["hold_invalid"] = 0
        counted["uncovered_short"] = uncovered_short(out / "check_wcpg_widths.json")
        if row["dataset"] == "gsm8k":
            counted["accuracy"] = gsm_accuracy(rows)
        metrics = csv_metrics(paths[0].with_suffix(".csv"))
        metrics.update(trial=number, dataset=row["dataset"], load=row["load"],
                       concurrency=row["concurrency"], items=row["items"], **counted)
        write_json(out / "metrics.json", metrics)
        print(f"trial {number} {metrics['verdict']} decode={metrics['decode_tok_s']} "
              f"output={metrics['output_tok_s']}", flush=True)
        return metrics

    def mark_void(self, row, number, message):
        record = {
            "trial": number, "verdict": f"作废：{message}", "tier": "B",
            "dataset": row["dataset"], "load": row["load"],
            "concurrency": row["concurrency"], "items": row["items"],
        }
        write_json(self.cell_dir(number) / "void.json", record)
        print(f"trial {number} void: {message}", flush=True)
        return record

    def restart_target(self, out):
        print("restarting target with the saved fit", flush=True)
        self.stop("target", out)
        self.target_restarts += 1
        if self.target_restarts > 2:
            raise Stop("target already restarted twice")
        self.start("target", "reuse", "main", out)
        self.wait_reuse_target(out)
        live = container("draft", "sha256sum", self.fit_path("draft")).stdout.split()
        require(live and live[0] == self.fit_digest, "fit digest changed across the target restart")

    def official(self):
        report = []
        out = self.cell_dir("reuse")
        self.validate_argv("draft", "reuse", "main", out / "parse-draft.txt")
        self.validate_argv("target", "reuse", "main", out / "parse-target.txt")
        self.start("target", "reuse", "main", out)
        try:
            self.wait_reuse_target(out)
        except Stop:
            raise
        except RuntimeError as exc:
            self.restart_target(out)
            self.save_notes(target_restart_on_open=str(exc))
        for row in META["trials"]:
            if self.consecutive_b >= 3:
                raise Stop("three consecutive B-tier cells")
            number = row["trial"]
            done = self.finished_cell(number)
            if done:
                print(f"trial {number} already {done.get('verdict')}", flush=True)
                report.append(done)
                self.consecutive_b = 0
                continue
            try:
                self.assert_owner("target")
            except RuntimeError:
                self.restart_target(self.cell_dir(number))
            cell = self.cell_dir(number)
            try:
                self.start("draft", number, "main", cell)
                self.draft_gate(number, "main", False)
                self.wait_fit_ready(cell)
                metrics = self.client(row, number)
            except Stop:
                raise
            except (CellFault, RuntimeError) as exc:
                self.consecutive_b += 1
                metrics = self.mark_void(row, number, str(exc))
            else:
                if metrics.get("tier") == "C":
                    self.consecutive_b = 0
                else:
                    self.consecutive_b = 0
            finally:
                try:
                    self.stop("draft", cell)
                except Exception as exc:
                    print(f"draft stop {number}: {exc}", flush=True)
            if self.target_launch:
                metrics["target_launch"] = self.target_launch
                if (cell / "metrics.json").is_file():
                    write_json(cell / "metrics.json", metrics)
            report.append(metrics)
            live = container("draft", "sha256sum", self.fit_path("draft"), check=False)
            # Draft is stopped; the file remains on the draft tree.
            disk = sha_file(self.fit_path("draft")) if Path(self.fit_path("draft")).is_file() else ""
            if disk and disk != self.fit_digest:
                raise Stop("fit digest changed during the matrix")
            if live.returncode == 0 and live.stdout.split()[0] != self.fit_digest:
                raise Stop("fit digest changed inside the draft container")
        voids = [row for row in report if str(row.get("verdict", "")).startswith("作废")]
        for row in list(voids):
            if self.consecutive_b >= 3:
                raise Stop("three consecutive B-tier cells")
            original = META["trials"][int(row["trial"]) - 1]
            number = row["trial"] + "r"
            cell = self.cell_dir(number)
            try:
                self.assert_owner("target")
                self.start("draft", number, "main", cell)
                self.draft_gate(number, "main", False)
                self.wait_fit_ready(cell)
                metrics = self.client(original, number)
                self.consecutive_b = 0
            except Stop:
                raise
            except (CellFault, RuntimeError) as exc:
                self.consecutive_b += 1
                metrics = self.mark_void(original, number, str(exc))
                row["verdict"] = "未跑"
            finally:
                try:
                    self.stop("draft", cell)
                except Exception as exc:
                    print(f"draft stop {number}: {exc}", flush=True)
            report.append(metrics)
        return report

    def prefit(self):
        out = self.cell_dir("00")
        saved = out / "clear_tree_fit.json"
        noted = self.notes().get("fit_sha256")
        live = self.fit_path("draft")
        if saved.is_file() and noted and sha_file(saved) == noted and Path(live).is_file() and sha_file(live) == noted:
            self.fit_digest = noted
            print(f"prefit fit reused {noted}", flush=True)
            return noted
        self.validate_argv("draft", "prefit", "prefit", out / "parse-draft.txt")
        self.validate_argv("target", "prefit", "prefit", out / "parse-target.txt")
        self.start("draft", "00", "prefit", out)
        self.draft_gate("00", "prefit", True)
        self.start("target", "00", "prefit", out)
        self.wait_prefit(out)
        digest = self.save_fit(out)
        for role in ("draft", "target"):
            dest = SPILL / "00" / f"{role}.log"
            dest.parent.mkdir(parents=True, exist_ok=True)
            mode = "00"
            self.copy_log(role, mode, dest)
        self.stop("target", out)
        self.stop("draft", out)
        print(f"prefit fit {digest}", flush=True)
        return digest

    def cleanup(self):
        errors = []
        for role in ("draft", "target"):
            try:
                self.stop(role, RAW)
            except Exception as exc:
                errors.append(f"{role} stop: {exc}")
        try:
            retire_fits()
        except Exception as exc:
            errors.append(f"fit retire: {exc}")
        if errors:
            (RAW / "cleanup-errors.txt").write_text("\n".join(errors) + "\n")
            raise RuntimeError("; ".join(errors))


def fit_states(text):
    found = {}
    for line in text.splitlines():
        prefix, sep, payload = line.partition("[CLEAR fit_state]")
        if not sep:
            continue
        rank = re.search(r"\bTP(\d+)\]", prefix)
        key = rank.group(1) if rank else "0"
        found[key] = json.JSONDecoder().raw_decode(payload.lstrip())[0]
    return found


def check_fit(fit):
    plan = fit.get("plan") or {}
    inputs = plan.get("inputs") or {}
    require(inputs.get("widths") == list(WIDTHS), "fit widths differ")
    require(inputs.get("ks") == list(WIDTHS), "fit ks differ")
    require(inputs.get("max_depth") == 10, "fit max_depth differs")
    coverage = fit.get("coverage") or {}
    required = coverage.get("required_layers") or []
    skipped = coverage.get("skipped") or []
    layers = {}
    for row in fit.get("layers") or []:
        layers[(row.get("w"), row.get("path"), row.get("g"))] = int(row.get("n") or 0)
    missing = []
    for cell in required:
        key = tuple(cell)
        if layers.get(key, 0) < 50:
            missing.append(str(key))
    require(not missing, "prefit layer cells incomplete: " + ", ".join(missing[:8]))
    seen = set()
    for cell in required:
        if len(cell) == 3:
            seen.add((int(cell[0]), int(cell[2])))
    for row in skipped:
        cell = row.get("cell") if isinstance(row, dict) else row
        if isinstance(cell, list) and len(cell) == 3:
            seen.add((int(cell[0]), int(cell[2])))
    absent = [f"W={width} batch={batch}" for batch in (1, 2, 4) for width in WIDTHS
              if (width, batch) not in seen]
    require(not absent, "fit coverage does not mention " + ", ".join(absent[:8]))
    print("prefit skipped: " + json.dumps(skipped, ensure_ascii=False)[:1000], flush=True)


def hold_invalid(text, rows):
    ids = formal_ids(rows)
    count = 0
    for record in load_rounds(text):
        if classify(record, ids) != "formal" or record.get("excluded") or record.get("prefit"):
            continue
        if record.get("hold_ms") is None:
            count += 1
    return count


def uncovered_short(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text()).get("uncovered_short") or {}
    except json.JSONDecodeError:
        return {}


def gsm_accuracy(rows):
    ok = [row for row in rows if not row.get("error")]
    correct = sum(1 for row in ok if row.get("answer_status") == "correct")
    return (correct / len(ok)) if ok else None


def csv_metrics(path):
    import csv
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 1, f"expected one CSV summary in {path.name}")
    row = rows[0]

    def value(name):
        text = row[name]
        require(text not in ("", None), f"missing {name}")
        return float(text)

    return {"output_tok_s": value("Output tok/s (wall)"), "decode_tok_s": value("Decode tok/s")}


def package_files():
    found = []
    for path in PKG.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(PKG)
        name = path.name
        if "__pycache__" in rel.parts or name.endswith((".pyc", ".tmp")) or name == "clear_tree_fit.json":
            continue
        if name.startswith("clear_tree_fit") and name.endswith(".json"):
            continue
        found.append(path)
    return found


def freeze():
    require(not FREEZE.exists(), "freeze manifest already exists")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    require(head == META["commit"], "HEAD differs from meta.json")
    paths = [RUN / "meta.json", *sorted(path for path in TOOLS.iterdir() if path.is_file()), *sorted(package_files())]
    SYNC.mkdir(parents=True, exist_ok=True)
    lines = [f"{sha_file(path)}  {path.relative_to(REPO).as_posix()}\n" for path in paths]
    FREEZE.write_text("".join(lines))
    print(f"froze {len(lines)} files at {head}", flush=True)


def verify_freeze():
    require(FREEZE.is_file(), "missing freeze manifest")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    require(head == META["commit"], "HEAD differs from meta.json")
    for line in FREEZE.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = REPO / name
        require(path.is_file() and sha_file(path) == digest, f"frozen file changed: {name}")


def move_local_fits():
    PRIOR.mkdir(parents=True, exist_ok=True)
    moved = []
    for path in PKG.glob("clear_tree_fit*.json*"):
        dest = PRIOR / f"draft-{path.name}"
        if dest.exists():
            dest = PRIOR / f"draft-{sha_file(path)[:12]}-{path.name}"
        shutil.move(str(path), dest)
        moved.append(f"{sha_file(dest)}  {path.name}")
    if not moved:
        if (PRIOR / "draft.txt").is_file():
            return
        moved.append("ABSENT  clear_tree_fit.json")
    (PRIOR / "draft.txt").write_text("\n".join(moved) + "\n")


def retire_fits():
    dest = RAW / "00"
    dest.mkdir(parents=True, exist_ok=True)
    source = Path(LOCAL_ROOT) / "python/sglang/srt/speculative/clear_tree_remote/clear_tree_fit.json"
    if source.is_file():
        shutil.copy2(source, dest / "clear_tree_fit.json")
        shutil.move(str(source), PRIOR / "draft-final-clear_tree_fit.json")
    remote_script = (
        "set -euo pipefail; src=" + shlex.quote(REMOTE_PKG) + "; "
        "mkdir -p /tmp/ct-2026-12-16-a-prior; "
        "shopt -s nullglob; "
        "for path in \"$src\"/clear_tree_fit*.json \"$src\"/clear_tree_fit*.json.tmp; do "
        "mv \"$path\" /tmp/ct-2026-12-16-a-prior/; done; "
        "find \"$src\" -maxdepth 1 \\( -name 'clear_tree_fit*.json' -o -name 'clear_tree_fit*.json.tmp' \\) -print"
    )
    remote(["bash", "-lc", remote_script], label="retire remote fits")


def recheck():
    SYNC.mkdir(parents=True, exist_ok=True)
    source = REPO / "test_sglang_liujg/clear_tree/validate/e2e/2026-12-14-f/raw/44"
    logs = list(source.glob("client*.jsonl"))
    require(len(logs) == 1 and (source / "draft.log").is_file(), "14-f trial 44 artifacts are incomplete")
    result = run(
        [sys.executable, "-I", "-B", str(TOOLS / "check_wcpg_widths.py"),
         "--draft-log", str(source / "draft.log"), "--client", str(logs[0])],
        label="recheck 14-f trial 44", check=False,
    )
    (SYNC / "recheck-14f-44.json").write_text(result.stdout or result.stderr or "")
    report = json.loads(result.stdout)
    short = report.get("uncovered_short") or {}
    require(report.get("passed") is True and len(short) == 1,
            f"14-f trial 44 recheck is not one short request: passed={report.get('passed')} short={len(short)}")
    print(f"14-f trial 44 recheck passed with one short request", flush=True)


def local_address():
    result = run(["hostname", "-I"], label="local addresses")
    addrs = [item for item in result.stdout.split() if item.startswith("172.22.14.")]
    require(len(addrs) == 1, "expected one 172.22.14 address on this host")
    return addrs[0]


def preflight(driver):
    SYNC.mkdir(parents=True, exist_ok=True)
    SPILL.mkdir(parents=True, exist_ok=True)
    data = run([sys.executable, "-B", str(TOOLS / "data_identity.py"), TEXT_LOCAL, GSM_LOCAL],
               label="local data identity")
    (SYNC / "data-local.txt").write_text(data.stdout)
    tunnels = driver.tunnel_snapshot()
    write_json(SYNC / "tunnels-before.json", tunnels)
    require(tunnels["local"]["tunnels"], "local ssh -N baseline is empty")
    probe = local_docker(
        "exec", CONTAINER, "bash", "-lc",
        "mkdir -p /home_18T/liujg/tmp/ct-2026-12-16-a && touch /home_18T/liujg/tmp/ct-2026-12-16-a/.write-test && echo OK",
        label="draft spill mount", check=False,
    )
    require(probe.returncode == 0 and "OK" in probe.stdout, "draft container cannot write the spill directory")
    driver.rpc_addr = local_address()
    driver.save_notes(rpc_addr=driver.rpc_addr)
    remote(["mkdir", "-p", driver.target_work], label="remote work dir")
    run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", str(TOOLS / "precheck.sh"),
         str(TOOLS / "process_identity.py"), f"{REMOTE}:{driver.target_work}/"],
        env=ssh_env(), label="upload precheck", capture=False)
    driver.precheck("draft", SYNC / "precheck-draft.txt")
    driver.precheck("target", SYNC / "precheck-target.txt")
    print(f"preflight ok rpc {driver.rpc_addr}", flush=True)


def sync(driver):
    verify_freeze()
    driver.rpc_addr = driver.notes().get("rpc_addr") or local_address()
    move_local_fits()
    tar_path = SYNC / "clear_tree_remote.tgz"
    run([sys.executable, "-B", str(TOOLS / "package_manifest.py"), "--root", str(PKG), "--tar", str(tar_path)],
        label="package tar")
    local_manifest = run([sys.executable, "-B", str(TOOLS / "package_manifest.py"), "--root", str(PKG)],
                         label="local package manifest").stdout
    (SYNC / "package-local.txt").write_text(local_manifest)
    remote(["mkdir", "-p", "/tmp/ct-2026-12-16-a"], label="remote work dir")
    backup = remote(["bash", "-lc", f"test -d {shlex.quote(REMOTE_PKG)} && tar -C {shlex.quote(REMOTE_PKG)} -czf /tmp/ct-2026-12-16-a/before.tgz ."],
                    label="backup remote package", check=False)
    if backup.returncode == 0:
        run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", f"{REMOTE}:/tmp/ct-2026-12-16-a/before.tgz",
             str(SYNC / "clear_tree_remote.before.tgz")], env=ssh_env(), label="fetch package backup", capture=False)
    else:
        (SYNC / "remote-package-before.txt").write_text("ABSENT\n")
    run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", str(tar_path), f"{REMOTE}:/tmp/ct-2026-12-16-a/package.tgz"],
        env=ssh_env(), label="upload package", capture=False)
    install = f'''
set -euo pipefail
src={shlex.quote(REMOTE_PKG)}
mkdir -p /tmp/ct-2026-12-16-a-prior
shopt -s nullglob
for path in "$src"/clear_tree_fit*.json "$src"/clear_tree_fit*.json.tmp; do
  mv "$path" /tmp/ct-2026-12-16-a-prior/
done
find "$src" -type f ! -name 'clear_tree_fit*.json' ! -name 'clear_tree_fit*.json.tmp' -delete
find "$src" -type d -empty -delete || true
mkdir -p "$src"
tar -xzf /tmp/ct-2026-12-16-a/package.tgz -C "$src"
'''
    remote(["bash", "-lc", install], label="install package")
    run(["scp", "-r", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", f"{REMOTE}:/tmp/ct-2026-12-16-a-prior", str(PRIOR / "target")],
        env=ssh_env(), label="fetch prior fits", check=False, capture=False)
    manifest_script = "/tmp/ct-2026-12-16-a/package_manifest.py"
    run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", str(TOOLS / "package_manifest.py"),
         f"{REMOTE}:{manifest_script}"], env=ssh_env(), label="upload manifest tool", capture=False)
    manifest_remote = remote(["python3", "-B", manifest_script, "--root", REMOTE_PKG], label="remote manifest")
    (SYNC / "package-remote-host.txt").write_text(manifest_remote.stdout)
    remote(["docker", "cp", manifest_script, f"{CONTAINER}:/tmp/package_manifest.py"],
           label="copy manifest into container")
    inside = remote(["docker", "exec", CONTAINER, "python3", "-B", "/tmp/package_manifest.py", "--root", REMOTE_PKG],
                    label="container manifest")
    (SYNC / "package-remote-container.txt").write_text(inside.stdout)
    require(manifest_remote.stdout == local_manifest, "162 host package digest differs")
    require(inside.stdout == local_manifest, "162 container package digest differs")
    data = remote(
        ["docker", "exec", CONTAINER, "python3", "-B", "/tmp/ct-2026-12-16-a/data_identity.py",
         META["text_root_remote"], META["gsm8k_root_remote"]],
        label="remote data identity", check=False,
    )
    if data.returncode != 0 and "No such file" in (data.stderr or ""):
        run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", str(TOOLS / "data_identity.py"),
             f"{REMOTE}:/tmp/ct-2026-12-16-a/data_identity.py"], env=ssh_env(), label="upload data check", capture=False)
        remote(["docker", "cp", "/tmp/ct-2026-12-16-a/data_identity.py", f"{CONTAINER}:/tmp/data_identity.py"],
               label="stage data check")
        data = remote(["docker", "exec", CONTAINER, "python3", "-B", "/tmp/data_identity.py",
                       META["text_root_remote"], META["gsm8k_root_remote"]], label="remote data identity")
    (SYNC / "data-remote.txt").write_text((data.stdout or "") + (data.stderr or ""))
    require(data.returncode == 0 and "DIFF" not in data.stdout and "MISSING" not in data.stdout,
            "remote text sha256 differs")
    stage_target_tools()
    print("sync ok", flush=True)


def stage_target_tools():
    names = [
        "server.sh", "parse_argv.py", "run-client.sh", "precheck.sh", "process_identity.py",
        "data_identity.py", "eval_spectre_gsm8k_serving.py", "eval_spectre_rsteller.py",
        "eval_spectre_rsteller_serving.py", "eval_spectre_textbench_serving.py",
    ]
    remote(["mkdir", "-p", "/tmp/ct-2026-12-16-a/client"], label="client dir")
    for name in names:
        run(["scp", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", f"ControlPath={CONTROL}", str(TOOLS / name), f"{REMOTE}:/tmp/ct-2026-12-16-a/{name}"],
            env=ssh_env(), label=f"upload {name}", capture=False)
    remote(["docker", "exec", CONTAINER, "mkdir", "-p", "/tmp/ct-2026-12-16-a/client"], label="container client dir")
    for name in names:
        dest = "/tmp/ct-2026-12-16-a/client" if name.startswith("eval_") else "/tmp/ct-2026-12-16-a"
        remote(["docker", "cp", f"/tmp/ct-2026-12-16-a/{name}", f"{CONTAINER}:{dest}/{name}"],
               label=f"stage {name}")
    remote(["docker", "exec", CONTAINER, "bash", "-lc", "chmod +x /tmp/ct-2026-12-16-a/*.sh"], label="chmod scripts")


def main():
    parser_args = sys.argv[1:]
    if len(parser_args) != 1 or parser_args[0] not in {"recheck", "preflight", "freeze", "sync", "run"}:
        raise SystemExit("usage: execute.py recheck|preflight|freeze|sync|run")
    step = parser_args[0]
    driver = Driver()
    try:
        if step == "recheck":
            recheck()
        elif step == "preflight":
            preflight(driver)
        elif step == "freeze":
            freeze()
        elif step == "sync":
            sync(driver)
        else:
            verify_freeze()
            driver.rpc_addr = driver.notes()["rpc_addr"]
            later = driver.tunnel_snapshot()
            before = json.loads((SYNC / "tunnels-before.json").read_text())
            require(later == before, "tunnel identity changed before the run")
            try:
                driver.prefit()
                report = driver.official()
                write_json(RAW / "run-report.json", report)
            finally:
                try:
                    driver.cleanup()
                except Exception as exc:
                    print(f"cleanup: {exc}", file=sys.stderr, flush=True)
            after = driver.tunnel_snapshot()
            require(after == before, "tunnel identity changed during the run")
            subprocess.run([sys.executable, "-B", str(TOOLS / "publish.py")], check=False)
            print("matrix finished", flush=True)
    except (Stop, RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        failure = f"{step}: {exc}"
        print(failure, file=sys.stderr, flush=True)
        SYNC.mkdir(parents=True, exist_ok=True)
        receipt = SYNC / f"{step}-failure.txt"
        if not receipt.exists():
            receipt.write_text(failure + "\n")
        if step == "run":
            subprocess.run([sys.executable, "-B", str(TOOLS / "publish.py")], check=False)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
