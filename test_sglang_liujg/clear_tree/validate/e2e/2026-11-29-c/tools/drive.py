#!/usr/bin/env python3
"""Drive the 2026-11-29-c autoregressive speed run. Local orchestrator only.

The formal client runs inside the NPU container. This process does not send
the benchmark HTTP requests. The laboratory password is read from AGENTS.md
into memory and is not written to the run directory.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = Path("/home/liujg/workspace/sglang")
RAW = RUN / "raw"
SYNC = RAW / "sync"
CONTAINER = "sglang-cann8_5_0-liujg"
STAGE = "/mnt/user/liujg/e2e-2026-11-29-c"
TMP = "/tmp/e2e-2026-11-29-c"
SOCKET = Path("/tmp/ar-e2e-2026-11-29-c.sock")
JUMP = "liujg@10.42.206.123"
TARGET = "liujg@10.20.25.3"
INDEX = REPO / "test_sglang_liujg/clear_tree/validate/e2e/README.md"

HASH_FILES = (
    "meta.json",
    "run.md",
    "tools/npu_server.sh",
    "tools/npu_trial.sh",
    "tools/process_identity.py",
    "tools/drive.py",
    "tools/eval_spectre_gsm8k_serving.py",
    "tools/eval_spectre_textbench_serving.py",
    "tools/eval_spectre_rsteller.py",
    "tools/eval_spectre_rsteller_serving.py",
)
REMOTE_FILES = tuple(path for path in HASH_FILES if path.startswith("tools/"))
DATA_FILES = (
    "/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl",
    "/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl",
    "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl",
    "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/HumanEval.jsonl",
    "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl",
)
MODELS = (
    {"name": "vl", "label": "Qwen3-VL-32B-Instruct", "tp": 2, "cards": "2,3", "start": 1,
     "path": "/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct"},
    {"name": "qwen3", "label": "Qwen3-32B", "tp": 2, "cards": "2,3", "start": 9,
     "path": "/mnt/user/liujg/Downloads/Qwen3-32B"},
    {"name": "qwen25", "label": "Qwen2.5-14B-Instruct", "tp": 1, "cards": "2", "start": 17,
     "path": "/mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct"},
)
DATASETS = (
    ("gsm8k", "GSM8K", 100),
    ("alpaca", "Alpaca", 100),
    ("mtbench", "MT-bench", 80),
    ("humaneval", "HumanEval", 100),
)
WALL_RE = re.compile(r"wall=([0-9]+(?:\.[0-9]+)?)s")
SUMMARY_RE = re.compile(r"summary items=(\d+)/(\d+)")

current_server: dict | None = None
link: "Link | None" = None


def log(message: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + message
    print(line, flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / "drive.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def lab_password() -> str:
    text = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    marker = "口令都是 `"
    start = text.find(marker)
    if start < 0:
        raise SystemExit("laboratory account line missing")
    start += len(marker)
    end = text.find("`", start)
    password = text[start:end]
    if not password or any(char.isspace() for char in password):
        raise SystemExit("laboratory account line missing")
    return password


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def local_manifest() -> dict[str, str]:
    found = {}
    for relative in HASH_FILES:
        path = RUN / relative
        if not path.is_file():
            raise SystemExit(f"missing local file {relative}")
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            raise SystemExit(f"refusing to hash {relative}")
        found[relative] = file_sha256(path)
    return found


def write_manifest(manifest: dict[str, str]) -> None:
    SYNC.mkdir(parents=True, exist_ok=True)
    lines = [f"{digest}  {relative}\n" for relative, digest in manifest.items()]
    (SYNC / "manifest.sha256").write_text("".join(lines), encoding="utf-8")


def check_local(manifest: dict[str, str]) -> None:
    current = local_manifest()
    if current != manifest:
        changed = [key for key in HASH_FILES if current.get(key) != manifest.get(key)]
        raise SystemExit(f"local freeze mismatch: {changed}")


class Link:
    def __init__(self) -> None:
        self.seq = 0
        self.decoder = "python3"
        self.base = [
            "ssh", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}",
            "-o", "ControlMaster=no", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20000",
            "-J", JUMP, TARGET,
        ]

    def open_master(self, password: str) -> None:
        if SOCKET.exists():
            SOCKET.unlink()
        ask = Path("/tmp/ar-e2e-askpass")
        ask.write_text("#!/bin/sh\nprintf '%s\\n' \"$AR_E2E_PW\"\n", encoding="utf-8")
        ask.chmod(0o700)
        env = os.environ.copy()
        env["AR_E2E_PW"] = password
        env["SSH_ASKPASS"] = str(ask)
        env["SSH_ASKPASS_REQUIRE"] = "force"
        env["DISPLAY"] = env.get("DISPLAY") or ":0"
        command = [
            "ssh", "-F", "/dev/null", "-o", "ControlMaster=yes",
            "-o", "ControlPersist=24h", "-o", f"ControlPath={SOCKET}",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20000",
            "-o", "PreferredAuthentications=password",
            "-o", "PubkeyAuthentication=no", "-J", JUMP, TARGET, "true",
        ]
        result = subprocess.run(
            command, env=env, text=True, capture_output=True, timeout=90,
        )
        ask.unlink(missing_ok=True)
        if result.returncode != 0 or not SOCKET.exists():
            visible = ((result.stderr or "") + (result.stdout or "")).replace(password, "***")
            SYNC.mkdir(parents=True, exist_ok=True)
            (SYNC / "control-open.txt").write_text(visible, encoding="utf-8")
            raise SystemExit(f"control master failed rc={result.returncode}")
        log("control master ready")

    def probe_decoder(self) -> None:
        result = subprocess.run(
            self.base + ["python3 -V"], text=True, capture_output=True, timeout=30,
        )
        if result.returncode == 0:
            self.decoder = "python3"
            return
        result = subprocess.run(
            self.base + ["base64 --help >/dev/null 2>&1 || base64 -d </dev/null"],
            text=True, capture_output=True, timeout=30,
        )
        if result.returncode != 0:
            raise SystemExit("NPU host has neither python3 nor base64")
        self.decoder = "base64"
        log("remote decoder base64")

    def remote_command(self, script: str) -> str:
        self.seq += 1
        remote_path = f"/tmp/e2e-2026-11-29-c-cmd-{self.seq}.sh"
        payload = base64.b64encode(script.encode()).decode()
        if self.decoder == "python3":
            write = (
                "python3 -c 'import base64,pathlib,sys; "
                f"pathlib.Path(\"{remote_path}\").write_bytes(base64.b64decode(sys.argv[1]))' {payload}"
            )
        else:
            write = f"printf %s {payload} | base64 -d > {remote_path}"
        return f"{write} && bash {remote_path}; rc=$?; rm -f {remote_path}; exit $rc"

    def run(self, script: str, timeout: float | None = 120) -> tuple[int, str]:
        result = subprocess.run(
            self.base + [self.remote_command(script)],
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        text = ((result.stdout or "") + (result.stderr or "")).replace("\r", "")
        return result.returncode, text

    def ok(self, script: str, timeout: float | None = 120) -> str:
        return_code, text = self.run(script, timeout)
        if return_code != 0:
            tail = text[-2000:]
            raise SystemExit(f"remote exit {return_code}\n{tail}")
        return text


def scp(source: Path, destination: str) -> None:
    command = [
        "scp", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}",
        "-o", "ControlMaster=no", "-o", "StrictHostKeyChecking=accept-new",
        "-J", JUMP, str(source), f"{TARGET}:{destination}",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"scp failed\n{result.stderr[-1000:]}")


def scp_back(remote: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise SystemExit(f"refusing to overwrite {destination}")
    command = [
        "scp", "-r", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}",
        "-o", "ControlMaster=no", "-o", "StrictHostKeyChecking=accept-new",
        "-J", JUMP, f"{TARGET}:{remote}", str(destination),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"scp back failed\n{result.stderr[-1000:]}")


def stage_tools() -> None:
    import tarfile
    tar_path = Path("/tmp/e2e-2026-11-29-c-tools.tar")
    with tarfile.open(tar_path, "w") as archive:
        for relative in REMOTE_FILES:
            archive.add(RUN / relative, arcname=relative)
    link.ok("rm -rf /tmp/e2e-2026-11-29-c-upload && mkdir -p /tmp/e2e-2026-11-29-c-upload")
    scp(tar_path, "/tmp/e2e-2026-11-29-c-tools.tar")
    tar_path.unlink()
    link.ok(
        "rm -rf /tmp/e2e-2026-11-29-c-upload/tools && "
        "tar -C /tmp/e2e-2026-11-29-c-upload -xf /tmp/e2e-2026-11-29-c-tools.tar && "
        f"docker exec {CONTAINER} rm -rf {STAGE}/tools && "
        f"docker exec {CONTAINER} mkdir -p {STAGE} && "
        f"docker cp /tmp/e2e-2026-11-29-c-upload/tools {CONTAINER}:{STAGE}/tools && "
        "cp /tmp/e2e-2026-11-29-c-upload/tools/process_identity.py "
        "/tmp/e2e-2026-11-29-c-process-identity.py"
    )


def remote_hashes() -> dict[str, str]:
    script = "\n".join(
        ["set -euo pipefail", f"cd {STAGE}"]
        + [f"sha256sum {shlex.quote(path)}" for path in REMOTE_FILES]
    )
    text = link.ok(f"docker exec {CONTAINER} bash -lc {shlex.quote(script)}")
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            found[parts[1]] = parts[0]
    return found


def check_remote(manifest: dict[str, str]) -> None:
    found = remote_hashes()
    changed = [
        path for path in REMOTE_FILES if found.get(path) != manifest.get(path)
    ]
    if changed:
        raise SystemExit(f"remote freeze mismatch: {changed}")


def tunnel_rows() -> str:
    script = r"""
ps -eo pid=,args= | awk '/ssh/ && / -N / && $0 !~ /awk/ {print}'
"""
    return link.ok(script)


def tunnel_identity() -> str:
    rows = []
    for line in tunnel_rows().splitlines():
        pid = line.split(maxsplit=1)[0]
        if not pid.isdigit():
            continue
        identity = link.run(
            f"python3 /tmp/e2e-2026-11-29-c-process-identity.py {pid} || true"
        )[1]
        cmdline = link.run(f"sha256sum /proc/{pid}/cmdline || true")[1]
        rows.append(f"PID {pid}\n{line}\n{identity}{cmdline}")
    return "\n".join(rows)


def precheck(tag: str) -> None:
    script = f"""
set +e
echo '=== docker ==='
docker inspect -f '{{{{.State.Running}}}}' {CONTAINER}
echo '=== port 30000 ==='
ss -H -ltn 'sport = :30000'
echo '=== live service ==='
ps -eo pid=,stat=,args= | awk '$2 !~ /^Z/ && $3 != "awk" && ($0 ~ /sglang[.]launch_server/ || $0 ~ /sglang::/) {{print}}'
echo '=== npu proc 1/0 ==='
npu-smi info -t proc-mem -i 1 -c 0
echo '=== npu proc 1/1 ==='
npu-smi info -t proc-mem -i 1 -c 1
echo '=== models ==='
ls -d /mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct /mnt/user/liujg/Downloads/Qwen3-32B /mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct
echo '=== END ==='
"""
    text = link.ok(script, timeout=180)
    (SYNC / f"precheck-{tag}.txt").write_text(text, encoding="utf-8")
    if "true" not in text.split("=== port 30000 ===")[0]:
        raise SystemExit("container is not running")
    port = text.split("=== port 30000 ===", 1)[1].split("=== live service ===", 1)[0]
    if port.strip():
        raise SystemExit("port 30000 is in use")
    live = text.split("=== live service ===", 1)[1].split("=== npu proc 1/0 ===", 1)[0]
    if live.strip():
        raise SystemExit(f"live service present\n{live}")
    for chip in ("1/0", "1/1"):
        block = text.split(f"=== npu proc {chip} ===", 1)[1]
        block = block.split("===", 1)[0]
        if "No process in device" not in block and "No running processes" not in block:
            raise SystemExit(f"npu chip {chip} is not idle\n{block}")
    if "=== END ===" not in text or "No such file" in text:
        raise SystemExit("model path missing on NPU host")
    log(f"precheck {tag} ok")


def data_identity() -> None:
    listing = "\n".join(DATA_FILES)
    script = f"""
set -euo pipefail
docker exec -i {CONTAINER} python3 - << 'PY'
from pathlib import Path
import hashlib
files = '''{listing}'''.splitlines()
for name in files:
    path = Path(name)
    if not path.is_file():
        raise SystemExit("MISSING " + name)
    data = path.read_bytes()
    print(len(data.splitlines()), name)
    print(hashlib.sha256(data).hexdigest(), name)
PY
docker exec {CONTAINER} python3 -c 'import aiohttp; print("aiohttp", aiohttp.__version__)'
docker exec {CONTAINER} bash -lc 'export PYTHONPATH=/mnt/user/liujg/sglang/python:$PYTHONPATH; python3 -c "import sglang; print(sglang.__file__)"'
"""
    text = link.ok(script, timeout=300)
    (SYNC / "data-identity.txt").write_text(text, encoding="utf-8")
    required = (
        "test.jsonl",
        "train.jsonl",
        "alpaca_data_transform.jsonl",
        "HumanEval.jsonl",
        "question.jsonl",
        "aiohttp",
    )
    for name in required:
        if name not in text:
            raise SystemExit(f"data identity missing {name}")
    log("data files present")


def read_identity(pid: str, required: bool = True) -> dict[str, str] | None:
    # Host pid. The container pid is the last NSpid and is not visible as the
    # same number in the host pid namespace.
    code, text = link.run(f"python3 /tmp/e2e-2026-11-29-c-process-identity.py {pid}")
    found = {}
    for line in text.splitlines():
        parts = line.split(" ", 1)
        if len(parts) != 2 or not re.fullmatch(r"[a-z_]+", parts[0]):
            continue
        found[parts[0]] = parts[1]
    if code != 0 or "pid" not in found or "sid" not in found:
        if required:
            raise SystemExit(f"identity missing for {pid}")
        return None
    return found


def host_pid_from_container(nspid: str) -> str:
    script = f"""
python3 -c '
from pathlib import Path
want = "{nspid}"
found = []
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    try:
        text = (entry / "status").read_text()
    except OSError:
        continue
    for line in text.splitlines():
        if line.startswith("NSpid:"):
            if line.split()[-1] == want:
                found.append(entry.name)
            break
print(" ".join(found))
'
"""
    text = link.ok(script, timeout=180)
    found = []
    for line in text.splitlines():
        for token in line.split():
            if token.isdigit():
                found.append(token)
    if len(found) != 1:
        raise SystemExit(f"host pid for container {nspid}: {found}")
    return found[0]


def adopt_server(model: dict) -> dict:
    global current_server
    text = link.ok(
        "ps -eo pid=,stat=,args= | awk '$2 !~ /^Z/ && $0 ~ /sglang[.]launch_server/ {print}'"
    )
    rows = []
    for line in text.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) == 3 and parts[0].isdigit() and model["path"] in parts[2] and "--device npu" in parts[2]:
            rows.append(parts[0])
    if len(rows) != 1:
        raise SystemExit(f"expected one matching server, found {rows}")
    pid = rows[0]
    identity = read_identity(pid)
    logdir = f"{TMP}/server-{model['name']}"
    (RAW / f"server-{model['name']}").mkdir(parents=True, exist_ok=True)
    (RAW / f"server-{model['name']}" / "identity-start.txt").write_text(
        "\n".join(f"{key} {identity[key]}" for key in identity) + "\n",
        encoding="utf-8",
    )
    current_server = {"model": model, "pid": pid, "identity": identity, "logdir": logdir}
    log(f"adopted {model['name']} pid {pid}")
    return current_server


def start_server(model: dict) -> dict:
    global current_server
    name = model["name"]
    logdir = f"{TMP}/server-{name}"
    link.ok(f"docker exec {CONTAINER} rm -rf {logdir} && docker exec {CONTAINER} mkdir -p {logdir}")
    # setsid keeps the server after docker exec returns. docker exec -d
    # delivered SIGHUP and the first process exited before any request.
    launch = (
        f"docker exec {CONTAINER} bash -lc "
        + shlex.quote(
            f"mkdir -p {logdir} && nohup setsid bash {STAGE}/tools/npu_server.sh {name} {logdir} "
            f"> {logdir}/stdout.log 2>&1 < /dev/null & echo DETACHED"
        )
    )
    text = link.ok(launch)
    if "DETACHED" not in text:
        raise SystemExit(f"server {name} did not detach")
    pid = ""
    for _ in range(30):
        time.sleep(1)
        code, text = link.run(f"docker exec {CONTAINER} cat {logdir}/pid")
        for line in text.splitlines():
            if line.strip().isdigit():
                pid = line.strip()
        if code == 0 and pid:
            break
    if not pid.isdigit():
        raise SystemExit(f"server pid missing for {name}")
    container_pid = pid
    pid = host_pid_from_container(container_pid)
    identity = read_identity(pid)
    if identity["container_nspid"] != container_pid:
        raise SystemExit(
            f"server {name} container pid {identity['container_nspid']} != {container_pid}"
        )
    (RAW / f"server-{name}").mkdir(parents=True, exist_ok=True)
    (RAW / f"server-{name}" / "identity-start.txt").write_text(
        "\n".join(f"{key} {identity[key]}" for key in identity) + "\n",
        encoding="utf-8",
    )
    current_server = {"model": model, "pid": pid, "identity": identity, "logdir": logdir}
    log(f"server {name} pid {pid}")
    return current_server


def server_alive(pid: str) -> bool:
    _code, text = link.run(f"ps -p {pid} -o stat=")
    for line in text.splitlines():
        token = line.strip()
        if re.fullmatch(r"[RSDZTWXI][slNLps+<]*", token):
            return not token.startswith("Z")
    return False


def log_size(logdir: str) -> int:
    code, text = link.run(f"docker exec {CONTAINER} stat -c %s {logdir}/stdout.log")
    if code != 0:
        return -1
    for line in reversed(text.splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    return -1


def wait_health(server: dict) -> None:
    pid = server["pid"]
    logdir = server["logdir"]
    deadline = time.time() + 6 * 3600
    last_size = -1
    while time.time() < deadline:
        code, _ = link.run(
            "docker exec "
            f"{CONTAINER} python3 -c 'import urllib.request; "
            "urllib.request.urlopen(\"http://127.0.0.1:30000/health\", timeout=5).read()'"
        )
        if code == 0:
            log(f"health ready {server['model']['name']}")
            return
        if not server_alive(pid):
            tail = link.run(f"docker exec {CONTAINER} tail -n 80 {logdir}/stdout.log")[1]
            (RAW / f"server-{server['model']['name']}" / "startup-tail.txt").write_text(
                tail, encoding="utf-8"
            )
            raise SystemExit(f"server {server['model']['name']} exited during startup")
        size = log_size(logdir)
        if size != last_size:
            last_size = size
            tail = link.run(f"docker exec {CONTAINER} tail -n 1 {logdir}/stdout.log")[1]
            log(f"startup {server['model']['name']} bytes {size} {tail.strip()[:180]}")
        time.sleep(30)
    raise SystemExit(f"server {server['model']['name']} health timeout")


def check_server_info(model: dict) -> None:
    text = link.ok(
        f"""
docker exec -i {CONTAINER} python3 - << 'PY'
import json, urllib.request
info = json.load(urllib.request.urlopen("http://127.0.0.1:30000/server_info", timeout=30))
keys = ("model_path", "tp_size", "page_size", "attention_backend", "mm_attention_backend", "speculative_algorithm", "disable_cuda_graph")
print(json.dumps({{key: info.get(key) for key in keys}}))
PY
""",
        timeout=60,
    )
    info = json.loads(text[text.find("{") : text.rfind("}") + 1])
    kept = {
        "model_path": info.get("model_path"),
        "tp_size": info.get("tp_size"),
        "page_size": info.get("page_size"),
        "attention_backend": info.get("attention_backend"),
        "mm_attention_backend": info.get("mm_attention_backend"),
        "speculative_algorithm": info.get("speculative_algorithm"),
        "disable_cuda_graph": info.get("disable_cuda_graph"),
    }
    path = RAW / f"server-{model['name']}" / "server_info.json"
    path.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    algorithm = kept["speculative_algorithm"]
    if algorithm not in (None, "", "AR"):
        raise SystemExit(f"server is not autoregressive: {algorithm}")
    if str(kept["model_path"]) != model["path"]:
        raise SystemExit(f"model path {kept['model_path']}")
    if int(kept["tp_size"]) != model["tp"]:
        raise SystemExit(f"tp {kept['tp_size']}")
    log(f"server_info {model['name']} AR tp {kept['tp_size']}")


def session_pids(sid: str) -> list[tuple[str, str]]:
    text = link.ok(f"ps -eo pid=,sid=,stat= | awk -v sid={sid} '$2==sid {{print $1, $3}}'")
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((parts[0], parts[1]))
    return rows


def stop_server(server: dict) -> None:
    global current_server
    name = server["model"]["name"]
    pid = server["pid"]
    log(f"stopping {name}")
    if not server_alive(pid):
        log(f"{name} already exited")
    else:
        again = read_identity(pid)
        keys = ("pid", "nspid", "container_nspid", "sid", "start_ticks", "uid", "boot_id")
        if any(again.get(key) != server["identity"].get(key) for key in keys):
            raise SystemExit(f"refusing to signal {name}; identity changed")
        members = session_pids(again["sid"])
        for member, stat in members:
            if stat.startswith("Z"):
                continue
            fields = read_identity(member, required=False)
            if fields is None:
                continue
            if fields.get("boot_id") != again["boot_id"] or fields.get("sid") != again["sid"]:
                continue
            nspid = fields.get("container_nspid", "")
            if nspid.isdigit() and nspid != "1":
                link.run(f"docker exec {CONTAINER} kill -TERM {nspid} || true")
        time.sleep(15)
        for member, stat in session_pids(again["sid"]):
            if stat.startswith("Z"):
                continue
            fields = read_identity(member, required=False)
            if fields is None:
                continue
            if fields.get("sid") == again["sid"] and fields.get("boot_id") == again["boot_id"]:
                nspid = fields.get("container_nspid", "")
                if nspid.isdigit() and nspid != "1":
                    link.run(f"docker exec {CONTAINER} kill -KILL {nspid} || true")
        time.sleep(2)
    deadline = time.time() + 180
    port = "listening"
    while time.time() < deadline:
        port = link.ok("ss -H -ltn 'sport = :30000' || true")
        if not port.strip():
            break
        time.sleep(5)
    pull_tree(server["logdir"], RAW / f"server-{name}")
    (RAW / f"server-{name}" / "port-after.txt").write_text(port, encoding="utf-8")
    if port.strip():
        raise SystemExit(f"port 30000 still listening after {name}")
    chips = link.ok(
        "npu-smi info -t proc-mem -i 1 -c 0; echo '---'; npu-smi info -t proc-mem -i 1 -c 1"
    )
    (RAW / f"server-{name}" / "npu-after.txt").write_text(chips, encoding="utf-8")
    current_server = None
    log(f"stopped {name}")


def pull_tree(remote_dir: str, destination: Path) -> None:
    host_dir = f"/tmp/e2e-2026-11-29-c-out-{destination.name}"
    stage = Path(f"/tmp/e2e-pull-{destination.name}")
    if stage.exists():
        shutil.rmtree(stage)
    link.ok(f"rm -rf {host_dir}")
    link.ok(f"docker cp {CONTAINER}:{remote_dir} {host_dir}")
    scp_back(host_dir, stage)
    link.run(f"rm -rf {host_dir}")
    if not destination.exists():
        shutil.move(str(stage), destination)
        return
    for child in stage.iterdir():
        target = destination / child.name
        if target.exists():
            raise SystemExit(f"refusing to overwrite {target}")
        shutil.move(str(child), target)
    stage.rmdir()


def flush_report(logdir: str, start: int) -> str:
    script = f"""
docker exec -i {CONTAINER} python3 - << 'PY'
from pathlib import Path
data = Path("{logdir}/stdout.log").read_bytes()[{start}:]
text = data.decode("utf-8", "replace")
print("flush_success", text.count("Cache flushed successfully"))
print("flush_http_200", text.count('POST /flush_cache HTTP/1.1" 200'))
for line in text.splitlines():
    if "flush_cache" in line or "Cache flushed" in line:
        print(line[:400])
PY
"""
    return link.ok(script, timeout=120)


def run_trial(model: dict, trial: str, dataset: str, concurrency: int) -> dict:
    outdir = f"{TMP}/{trial}"
    logdir = f"{TMP}/server-{model['name']}"
    log(f"start {trial} {dataset} c{concurrency}")
    link.ok(f"docker exec {CONTAINER} mkdir -p {outdir}")
    start = log_size(logdir)
    script = (
        "set +e\n"
        f"docker exec {CONTAINER} bash -lc "
        + shlex.quote(
            f"bash {STAGE}/tools/npu_trial.sh {dataset} {concurrency} {outdir} "
            f"> {outdir}/client.stdout 2>&1"
        )
        + "\necho CLIENT_EXIT:$?\n"
    )
    process_text: list[str] = []
    code_holder = {"code": 1}

    def launch() -> subprocess.Popen:
        return subprocess.Popen(
            link.base + [link.remote_command(script)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    process = launch()
    idle_since = time.time()
    last_size = start
    while process.poll() is None:
        time.sleep(30)
        if current_server is None or not server_alive(current_server["pid"]):
            log(f"{trial} server died while client running")
        size = log_size(logdir)
        if size != last_size:
            last_size = size
            idle_since = time.time()
        elif time.time() - idle_since > 1200:
            log(f"{trial} server log idle {int(time.time() - idle_since)}s")
            idle_since = time.time()
    assert process.stdout is not None
    process_text.append(process.stdout.read() or "")
    process.wait()
    client_note = "".join(process_text)
    exit_match = re.search(r"CLIENT_EXIT:(\d+)", client_note)
    code_holder["code"] = int(exit_match.group(1)) if exit_match else 1
    report = flush_report(logdir, max(start, 0))
    local = RAW / trial
    pull_tree(outdir, local)
    (local / "remote-exit.txt").write_text(client_note, encoding="utf-8")
    (local / "flush.txt").write_text(report, encoding="utf-8")
    parsed = parse_trial(local, dataset, concurrency, model, code_holder["code"])
    log(
        f"{trial} {dataset} c{concurrency} exit {parsed['client_exit']} "
        f"{parsed.get('n_ok')}/{parsed.get('n_total')} wall {parsed.get('wall_s')} "
        f"tok/s {parsed.get('tok_s')}"
    )
    return parsed


def parse_trial(
    local: Path, dataset: str, concurrency: int, model: dict, client_exit: int
) -> dict:
    manifests = list(local.glob("*.run.json"))
    stdout_path = local / "client.stdout"
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    row = {
        "dataset": dataset,
        "concurrency": concurrency,
        "model": model["name"],
        "label": model["label"],
        "tp": model["tp"],
        "cards": model["cards"],
        "stdout_summary": "",
        "client_exit": client_exit,
    }
    match = SUMMARY_RE.findall(stdout)
    wall = WALL_RE.findall(stdout)
    if match:
        row["stdout_ok"], row["stdout_total"] = (int(match[-1][0]), int(match[-1][1]))
    if wall:
        row["wall_s"] = float(wall[-1])
    summary_line = [line for line in stdout.splitlines() if line.startswith("summary items=")]
    if summary_line:
        row["stdout_summary"] = summary_line[-1]
    if len(manifests) != 1:
        row["error"] = f"manifests {len(manifests)}"
        return row
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    summary = manifest.get("summary") or {}
    server = ((manifest.get("server") or {}).get("settings") or {})
    algorithm = server.get("speculative_algorithm") or "AR"
    if (manifest.get("server") or {}).get("status") != "available":
        algorithm = "unknown"
    row.update(
        {
            "n_ok": summary.get("n_ok"),
            "n_total": summary.get("n_total"),
            "tokens": summary.get("total_tokens"),
            "tok_s": summary.get("output_tok_s"),
            "loaded_items": manifest.get("loaded_items"),
            "algorithm": algorithm,
            "model_path": server.get("model_path"),
        }
    )
    jsonl = list(local.glob("client.*.jsonl"))
    if len(jsonl) == 1:
        lines = [json.loads(line) for line in jsonl[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        ok = [item for item in lines if not item.get("error")]
        token_sum = sum(item.get("completion_tokens") or 0 for item in ok)
        row["jsonl_lines"] = len(lines)
        row["jsonl_ok"] = len(ok)
        row["jsonl_tokens"] = token_sum
    flush = (local / "flush.txt").read_text(encoding="utf-8", errors="replace") if (local / "flush.txt").is_file() else ""
    row["flush_success"] = _flush_count(flush, "flush_success")
    row["flush_http_200"] = _flush_count(flush, "flush_http_200")
    expected = dict((name, count) for name, _, count in DATASETS)[dataset]
    problems = []
    if client_exit != 0:
        problems.append("client exit")
    if row.get("n_ok") != expected or row.get("n_total") != expected:
        problems.append("count")
    if row.get("jsonl_lines") != expected or row.get("jsonl_ok") != expected:
        problems.append("jsonl")
    if row.get("algorithm") != "AR":
        problems.append("algorithm")
    if row.get("flush_http_200", 0) < 1 or row.get("flush_success", 0) < 1:
        problems.append("flush")
    tokens = row.get("tokens")
    jsonl_tokens = row.get("jsonl_tokens")
    if tokens is None or jsonl_tokens is None or abs(float(tokens) - float(jsonl_tokens)) > 0.1:
        problems.append("tokens")
    wall_s = row.get("wall_s")
    tok_s = row.get("tok_s")
    if tokens is None or not wall_s or not tok_s:
        problems.append("throughput")
    else:
        # The client prints wall to 3 decimals and stores tok/s from the full wall.
        rounding = abs(float(tok_s)) * 0.0005 / max(float(wall_s), 1e-6)
        if abs(float(tokens) / float(wall_s) - float(tok_s)) > max(0.05, rounding):
            problems.append("throughput")
    row["problems"] = problems
    row["ok"] = not problems
    return row


def _flush_count(text: str, key: str) -> int:
    for line in text.splitlines():
        if line.startswith(key + " "):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return 0
    return 0


def write_results(rows: list[dict], stopped: str) -> None:
    summary = {"run_id": "2026-11-29-c", "stopped": stopped, "trials": rows}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    checks = {
        "run_id": "2026-11-29-c",
        "passed": stopped == "" and len(rows) == 24 and all(row.get("ok") for row in rows),
        "trials": [
            {
                "id": row.get("id"),
                "ok": row.get("ok"),
                "problems": row.get("problems", []),
                "n_ok": row.get("n_ok"),
                "n_total": row.get("n_total"),
                "tokens": row.get("tokens"),
                "wall_s": row.get("wall_s"),
                "tok_s": row.get("tok_s"),
                "algorithm": row.get("algorithm"),
                "flush_success": row.get("flush_success"),
                "flush_http_200": row.get("flush_http_200"),
            }
            for row in rows
        ],
    }
    (RUN / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    stopped_line = " ".join(stopped.split()) if stopped else ""
    lines = ["## 结果", ""]
    if checks["passed"]:
        lines.append("24 格都跑完。每格成功数等于该格条数，Algorithm 为 AR，预热后的 flush 有 HTTP 200 和 Cache flushed successfully。吞吐是总输出 token 除以正式 wall。")
    else:
        lines.append(f"未完成。{stopped_line or '有格未通过'}。已跑各格的数字如下，没有把失败格重跑进同一进程。")
    lines.append("")
    lines.append("| 试验 | 模型 | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | flush |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for row in rows:
        lines.append(
            "| {id} | {label} | {dataset} | {concurrency} | {ok}/{total} | {tokens} | {wall} | {rate} | {flush} |".format(
                id=row.get("id"),
                label=row.get("label"),
                dataset=row.get("dataset"),
                concurrency=row.get("concurrency"),
                ok=row.get("n_ok"),
                total=row.get("n_total"),
                tokens=row.get("tokens"),
                wall=row.get("wall_s"),
                rate=None if row.get("tok_s") is None else round(float(row["tok_s"]), 3),
                flush=f"{row.get('flush_success')}/{row.get('flush_http_200')}",
            )
        )
    lines.append("")
    lines.append("清理和隧道核对见各 `raw/server-*/` 与 `raw/sync/tunnels-after.txt`。")
    lines.append("")
    run_md = (RUN / "run.md").read_text(encoding="utf-8")
    marker = "\n## 结果\n"
    if marker not in run_md:
        raise SystemExit("run.md has no result section")
    (RUN / "run.md").write_text(run_md.split(marker, 1)[0] + "\n" + "\n".join(lines), encoding="utf-8")
    index = INDEX.read_text(encoding="utf-8")
    result = "24 格都跑完" if checks["passed"] else (stopped_line or "有格未通过")
    suffix = "| [记录](2026-11-29-c/run.md) |"
    if index.count(suffix) != 1:
        raise SystemExit("index result cell not unique")
    head, tail = index.split(suffix, 1)
    mark = head.rfind("|")
    INDEX.write_text(head[:mark] + f"| {result} " + suffix + tail, encoding="utf-8")


def seal() -> None:
    rows = []
    for path in sorted(RUN.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(RUN).as_posix()
        rows.append(f"{file_sha256(path)}  {relative}")
    (RAW / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")


def on_signal(signum, _frame) -> None:
    log(f"signal {signum}")
    if current_server is not None:
        try:
            stop_server(current_server)
        except Exception as exc:  # noqa: BLE001
            log(f"cleanup after signal failed: {exc}")
    raise SystemExit(128 + signum)


def main() -> int:
    global link
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    RAW.mkdir(parents=True, exist_ok=True)
    link = Link()
    link.open_master(lab_password())
    link.probe_decoder()
    manifest = local_manifest()
    write_manifest(manifest)
    adopt = os.environ.get("AR_ADOPT", "")
    if adopt:
        log(f"adopt requested for {adopt}")
    else:
        precheck("initial")
    data_identity()
    stage_tools()
    check_remote(manifest)
    before = tunnel_identity()
    (SYNC / "tunnels-before.txt").write_text(before, encoding="utf-8")
    rows: list[dict] = []
    stopped = ""
    try:
        for model in MODELS:
            check_local(manifest)
            check_remote(manifest)
            if model["name"] == adopt:
                server = adopt_server(model)
            else:
                precheck(model["name"])
                server = start_server(model)
            try:
                wait_health(server)
                check_server_info(model)
                for index, (dataset, _label, _count) in enumerate(DATASETS):
                    for offset, concurrency in enumerate((1, 4)):
                        number = model["start"] + index * 2 + offset
                        trial = f"{number:02d}"
                        parsed = run_trial(model, trial, dataset, concurrency)
                        parsed["id"] = trial
                        parsed["client_exit"] = parsed.get("client_exit", 0)
                        rows.append(parsed)
                        if not parsed.get("ok"):
                            stopped = f"停在 {trial}"
                            raise SystemExit(stopped)
            finally:
                if current_server is not None:
                    stop_server(server)
        after = tunnel_identity()
        (SYNC / "tunnels-after.txt").write_text(after, encoding="utf-8")
        if before != after:
            stopped = stopped or "隧道身份变化"
            log("tunnel identity changed")
    except SystemExit as exc:
        stopped = stopped or str(exc)
        log(str(exc))
        after_code = ""
        try:
            after_code = tunnel_identity()
        except Exception as tunnel_exc:  # noqa: BLE001
            after_code = f"tunnel read failed: {tunnel_exc}"
        (SYNC / "tunnels-after.txt").write_text(after_code, encoding="utf-8")
    write_results(rows, stopped)
    seal()
    subprocess.run(
        ["ssh", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}", "-o", "ControlMaster=no",
         "-O", "exit", TARGET],
        text=True, capture_output=True,
    )
    log("drive finished " + (stopped or "ok"))
    return 0 if stopped == "" else 1


if __name__ == "__main__":
    sys.exit(main())
