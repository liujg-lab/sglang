#!/usr/bin/env python3
"""Drive the 2026-12-03-b autoregressive vision run.

Formal HTTP requests are sent only inside the NPU container. This process
starts that Target and the remote client. No Draft is started and no package
is synced. Laboratory credentials are read from AGENTS.md into memory and are
not written to the run directory.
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
import tarfile
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = Path("/home/liujg/workspace/sglang")
RAW = RUN / "raw"
SYNC = RAW / "sync"
CONTAINER = "sglang-cann8_5_0-liujg"
STAGE = "/mnt/user/liujg/e2e-2026-12-03-b"
TMP = "/tmp/e2e-2026-12-03-b"
SOCKET = Path("/tmp/ar-e2e-2026-12-03-b.sock")
INDEX = REPO / "test_sglang_liujg/clear_tree/validate/e2e/README.md"
RUN_ID = "2026-12-03-b"
HASH_FILES = (
    "meta.json",
    "run.md",
    "tools/drive.py",
    "tools/npu_server.sh",
    "tools/npu_trial.sh",
    "tools/process_identity.py",
    "tools/eval_spectre_rsteller.py",
    "tools/eval_spectre_rsteller_serving.py",
    "tools/eval_spectre_watercaption_serving.py",
)
REMOTE_FILES = tuple(path for path in HASH_FILES if path.startswith("tools/") and path != "tools/drive.py")
DATA_FILES = (
    (
        "rsteller",
        "/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json",
        "/mnt/user/liujg/Downloads/test_RSTeller",
        "/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json",
    ),
    (
        "watercaption",
        "/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json",
        "/mnt/user/liujg/Downloads/test_WaterCaption",
        "/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json",
    ),
)
MODEL = {
    "name": "vl",
    "label": "Qwen3-VL-32B-Instruct",
    "tp": 2,
    "cards": "2,3",
    "path": "/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct",
}
TRIALS = (
    {"id": "01", "dataset": "rsteller", "concurrency": 1, "expected": 100},
    {"id": "02", "dataset": "watercaption", "concurrency": 1, "expected": 100},
    {"id": "03", "dataset": "rsteller", "concurrency": 4, "expected": 100},
    {"id": "04", "dataset": "watercaption", "concurrency": 4, "expected": 100},
)
WALL_RE = re.compile(r"wall=([0-9]+(?:\.[0-9]+)?)s")
SUMMARY_RE = re.compile(r"summary items=(\d+)/(\d+)")
SECRETS: list[str] = []
current_server: dict | None = None
link: "Link | None" = None
ROWS: list[dict] = []
results_written = False


def redact(text: str) -> str:
    for secret in SECRETS:
        if secret:
            text = text.replace(secret, "<redacted>")
    return text.replace("\r", "")


def log(message: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + redact(message)
    print(line, flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / "drive.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def lab_secrets() -> tuple[str, str, str]:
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
    marker = "登录 NPU 用 `"
    start = text.find(marker)
    if start < 0:
        raise SystemExit("laboratory ssh line missing")
    start += len(marker)
    end = text.find("`", start)
    command = text[start:end].split()
    if len(command) < 4 or command[0] != "ssh" or command[1] != "-J":
        raise SystemExit("laboratory ssh line missing")
    jump, target = command[2], command[3]
    if "@" not in jump or "@" not in target:
        raise SystemExit("laboratory ssh line missing")
    return password, jump, target


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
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
    def __init__(self, jump: str, target: str) -> None:
        self.seq = 0
        self.decoder = "python3"
        self.jump = jump
        self.target = target
        self.base = [
            "ssh", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}",
            "-o", "ControlMaster=no", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20000",
            "-J", jump, target,
        ]

    def open_master(self, password: str) -> None:
        if SOCKET.exists():
            SOCKET.unlink()
        ask = Path("/tmp/ar-e2e-2026-12-03-b-askpass")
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
            "-o", "PubkeyAuthentication=no", "-J", self.jump, self.target, "true",
        ]
        try:
            result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=90)
        finally:
            ask.unlink(missing_ok=True)
        if result.returncode != 0 or not SOCKET.exists():
            visible = redact((result.stderr or "") + (result.stdout or ""))
            SYNC.mkdir(parents=True, exist_ok=True)
            (SYNC / "control-open.txt").write_text(visible, encoding="utf-8")
            raise SystemExit(f"control master failed rc={result.returncode}")
        log("control master ready")

    def probe_decoder(self) -> None:
        result = subprocess.run(self.base + ["python3 -V"], text=True, capture_output=True, timeout=30)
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
        remote_path = f"/tmp/ar-e2e-2026-12-03-b-cmd-{self.seq}.sh"
        payload = base64.b64encode(script.encode()).decode()
        if self.decoder == "python3":
            write = (
                "python3 -c 'import base64,pathlib,sys; "
                f"pathlib.Path(\"{remote_path}\").write_bytes(base64.b64decode(sys.argv[1]))' {payload}"
            )
        else:
            write = f"printf %s {shlex.quote(payload)} | base64 -d > {remote_path}"
        return f"{write} && bash {remote_path}; rc=$?; rm -f {remote_path}; exit $rc"

    def run(self, script: str, timeout: float | None = 120) -> tuple[int, str]:
        try:
            result = subprocess.run(
                self.base + [self.remote_command(script)],
                text=True, capture_output=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(f"remote timeout {timeout}") from exc
        return result.returncode, redact((result.stdout or "") + (result.stderr or ""))

    def ok(self, script: str, timeout: float | None = 120) -> str:
        return_code, text = self.run(script, timeout)
        if return_code != 0:
            raise SystemExit(f"remote exit {return_code}\n{text[-2000:]}")
        return text


def scp(source: Path, destination: str) -> None:
    assert link is not None
    command = [
        "scp", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}",
        "-o", "ControlMaster=no", "-o", "StrictHostKeyChecking=accept-new",
        "-J", link.jump, str(source), f"{link.target}:{destination}",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"scp failed\n{redact(result.stderr or '')[-1000:]}")


def scp_back(remote: str, destination: Path) -> None:
    assert link is not None
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise SystemExit(f"refusing to overwrite {destination}")
    command = [
        "scp", "-r", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}",
        "-o", "ControlMaster=no", "-o", "StrictHostKeyChecking=accept-new",
        "-J", link.jump, f"{link.target}:{remote}", str(destination),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"scp back failed\n{redact(result.stderr or '')[-1000:]}")


def read_identity(pid: str, required: bool = True) -> dict[str, str] | None:
    assert link is not None
    code, text = link.run(f"python3 /tmp/ar-e2e-2026-12-03-b-process-identity.py {pid}")
    found = {}
    for line in text.splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and re.fullmatch(r"[a-z_]+", parts[0]):
            found[parts[0]] = parts[1]
    if code != 0 or "pid" not in found or "sid" not in found:
        if required:
            return None
        return None
    return found


def host_pid_from_nspid(nspid: str) -> str:
    assert link is not None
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
        if line.startswith("NSpid:") and line.split()[-1] == want:
            found.append(entry.name)
            break
print(" ".join(found))
'
"""
    text = link.ok(script, timeout=180)
    found = [line.strip() for line in text.splitlines() if line.strip().isdigit()]
    if len(found) != 1:
        raise SystemExit(f"host pid for container {nspid}: {found}")
    return found[0]


def alive(pid: str) -> bool:
    assert link is not None
    _code, text = link.run(f"ps -p {pid} -o stat=")
    for line in text.splitlines():
        token = line.strip()
        if re.fullmatch(r"[RSDZTWXI][slNLps+<]*", token):
            return not token.startswith("Z")
    return False


def tunnel_fingerprint() -> str:
    assert link is not None
    text = link.ok(
        "ps -eo pid=,args= | python3 -c 'import sys,hashlib\n"
        "for line in sys.stdin:\n"
        "    parts=line.strip().split(None,1)\n"
        "    if len(parts)!=2 or not parts[0].isdigit():\n"
        "        continue\n"
        "    if \" -N \" not in \" \"+parts[1] or parts[1].startswith(\"awk\"):\n"
        "        continue\n"
        "    digest=hashlib.sha256(parts[1].encode()).hexdigest()\n"
        "    print(parts[0], digest)'"
    )
    lines = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        identity = read_identity(parts[0], required=False)
        if identity is None:
            lines.append(f"{parts[0]} missing")
            continue
        lines.append(
            f"{parts[0]} {identity.get('start_ticks')} {identity.get('uid')} "
            f"{identity.get('boot_id')} {parts[1]}"
        )
    return "\n".join(sorted(lines)) + "\n"


def identified_tunnels(text: str) -> dict[str, str]:
    found = {}
    for line in text.splitlines():
        if not line.strip() or line.endswith(" missing"):
            continue
        pid, rest = line.split(" ", 1)
        if pid.isdigit():
            found[pid] = rest
    return found


def tunnel_delta(before: str, after: str) -> str:
    old = identified_tunnels(before)
    new = identified_tunnels(after)
    problems = []
    for pid, rest in old.items():
        if pid not in new:
            problems.append(f"{pid} gone")
        elif new[pid] != rest:
            problems.append(f"{pid} changed")
    for pid in new:
        if pid not in old:
            problems.append(f"{pid} new")
    return "; ".join(problems)


def remote_precheck(tag: str) -> None:
    assert link is not None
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
ls -d {MODEL['path']}
echo '=== END ==='
"""
    text = link.ok(script, timeout=180)
    (SYNC / f"precheck-remote-{tag}.txt").write_text(text, encoding="utf-8")
    if "true" not in text.split("=== port 30000 ===", 1)[0]:
        raise SystemExit("target container is not running")
    port = text.split("=== port 30000 ===", 1)[1].split("=== live service ===", 1)[0]
    if port.strip():
        raise SystemExit("port 30000 is in use")
    live = text.split("=== live service ===", 1)[1].split("=== npu proc 1/0 ===", 1)[0]
    if live.strip():
        raise SystemExit(f"remote live service\n{live}")
    for chip in ("1/0", "1/1"):
        block = text.split(f"=== npu proc {chip} ===", 1)[1].split("===", 1)[0]
        if "No process in device" not in block and "No running processes" not in block:
            raise SystemExit(f"npu chip {chip} is not idle")
    if "=== END ===" not in text or "No such file" in text:
        raise SystemExit("model path missing on NPU")
    log(f"remote precheck {tag} ok")


def data_identity() -> None:
    assert link is not None
    listing = "\n".join(f"{name}\t{path}\t{image}" for name, path, image, _local in DATA_FILES)
    script = f"""
docker exec -i {CONTAINER} python3 - << 'PY'
import hashlib
from pathlib import Path
for line in '''{listing}'''.splitlines():
    name, path_s, image_s = line.split("\\t")
    path = Path(path_s)
    image = Path(image_s)
    if not path.is_file():
        raise SystemExit("MISSING " + path_s)
    if not image.is_dir():
        raise SystemExit("MISSING " + image_s)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sample = next((item for item in image.rglob("*") if item.is_file()), None)
    print(name, digest, "image_dir", int(image.is_dir()), "sample", int(sample is not None))
PY
"""
    text = link.ok(script, timeout=300)
    lines = ["remote", text.rstrip()]
    mismatch = []
    for name, _remote, _image, local in DATA_FILES:
        path = Path(local)
        if not path.is_file():
            lines.append(f"local {name} ABSENT")
            continue
        digest = file_sha256(path)
        lines.append(f"local {name} {digest}")
        if digest not in text:
            mismatch.append(name)
    (SYNC / "data-identity.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mismatch:
        raise SystemExit(f"data hash mismatch {mismatch}")
    if "sample 1" not in text or text.count("image_dir 1") != len(DATA_FILES):
        raise SystemExit("image data missing on NPU")
    link.ok(f"docker exec {CONTAINER} python3 -c 'import aiohttp; print(aiohttp.__version__)'")
    log("data identity recorded")


def stage_tools() -> None:
    assert link is not None
    tar_path = Path("/tmp/ar-e2e-2026-12-03-b-tools.tar")
    with tarfile.open(tar_path, "w") as archive:
        for relative in REMOTE_FILES:
            archive.add(RUN / relative, arcname=relative)
    link.ok("rm -rf /tmp/ar-e2e-2026-12-03-b-upload && mkdir -p /tmp/ar-e2e-2026-12-03-b-upload")
    scp(tar_path, "/tmp/ar-e2e-2026-12-03-b-tools.tar")
    tar_path.unlink()
    link.ok(
        "rm -rf /tmp/ar-e2e-2026-12-03-b-upload/tools && "
        "tar -C /tmp/ar-e2e-2026-12-03-b-upload -xf /tmp/ar-e2e-2026-12-03-b-tools.tar && "
        f"docker exec {CONTAINER} rm -rf {STAGE}/tools && "
        f"docker exec {CONTAINER} mkdir -p {STAGE} && "
        f"docker cp /tmp/ar-e2e-2026-12-03-b-upload/tools {CONTAINER}:{STAGE}/tools && "
        "cp /tmp/ar-e2e-2026-12-03-b-upload/tools/process_identity.py "
        "/tmp/ar-e2e-2026-12-03-b-process-identity.py"
    )


def check_remote_tools(manifest: dict[str, str]) -> None:
    assert link is not None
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
    changed = [path for path in REMOTE_FILES if found.get(path) != manifest.get(path)]
    if changed:
        raise SystemExit(f"remote freeze mismatch: {changed}")


def start_server() -> dict:
    global current_server
    assert link is not None
    logdir = f"{TMP}/server-vl"
    link.ok(f"docker exec {CONTAINER} rm -rf {logdir} && docker exec {CONTAINER} mkdir -p {logdir}")
    launch = (
        f"docker exec {CONTAINER} bash -lc "
        + shlex.quote(
            f"mkdir -p {logdir} && nohup setsid bash {STAGE}/tools/npu_server.sh "
            f"vl {logdir} > {logdir}/stdout.log 2>&1 < /dev/null & echo DETACHED"
        )
    )
    text = link.ok(launch)
    if "DETACHED" not in text:
        raise SystemExit("server did not detach")
    container_pid = ""
    for _ in range(30):
        time.sleep(1)
        code, text = link.run(f"docker exec {CONTAINER} cat {logdir}/pid")
        for line in text.splitlines():
            if line.strip().isdigit():
                container_pid = line.strip()
        if code == 0 and container_pid:
            break
    if not container_pid.isdigit():
        raise SystemExit("server pid missing")
    host_pid = host_pid_from_nspid(container_pid)
    identity = read_identity(host_pid)
    if identity is None or identity.get("container_nspid") != container_pid:
        raise SystemExit("server identity mismatch")
    (RAW / "server-vl").mkdir(parents=True, exist_ok=True)
    (RAW / "server-vl" / "identity-start.txt").write_text(
        "".join(f"{key} {identity[key]}\n" for key in identity), encoding="utf-8"
    )
    current_server = {"pid": host_pid, "identity": identity, "logdir": logdir, "container_pid": container_pid}
    log(f"server vl pid {host_pid}")
    return current_server


def wait_health(server: dict) -> None:
    assert link is not None
    deadline = time.time() + 6 * 3600
    last = -1
    while time.time() < deadline:
        code, _text = link.run(
            "docker exec "
            f"{CONTAINER} python3 -c 'import urllib.request; "
            "urllib.request.urlopen(\"http://127.0.0.1:30000/health\", timeout=5).read()'"
        )
        if code == 0:
            log("target health ready vl")
            return
        if not alive(server["pid"]):
            tail = link.run(f"docker exec {CONTAINER} tail -n 80 {server['logdir']}/stdout.log")[1]
            (RAW / "server-vl" / "startup-tail.txt").write_text(tail, encoding="utf-8")
            raise SystemExit("server exited during startup")
        code, text = link.run(f"docker exec {CONTAINER} stat -c %s {server['logdir']}/stdout.log")
        size = -1
        for line in reversed(text.splitlines()):
            if line.strip().isdigit():
                size = int(line.strip())
                break
        if code == 0 and size != last:
            last = size
            tail = link.run(f"docker exec {CONTAINER} tail -n 1 {server['logdir']}/stdout.log")[1].strip()
            log(f"target startup vl bytes {size} {tail[:180]}")
        time.sleep(30)
    raise SystemExit("server health timeout")


def check_server_info() -> None:
    assert link is not None
    script = f"""
docker exec -i {CONTAINER} python3 - << 'PY'
import json, urllib.request
info = json.load(urllib.request.urlopen("http://127.0.0.1:30000/server_info", timeout=30))
keys = (
    "model_path", "tp_size", "page_size", "attention_backend", "mm_attention_backend",
    "speculative_algorithm", "disable_cuda_graph", "max_running_requests", "mem_fraction_static",
)
print(json.dumps({{key: info.get(key) for key in keys}}, default=str))
PY
"""
    text = link.ok(script, timeout=60)
    start = text.find("{")
    end = text.rfind("}")
    info = json.loads(text[start : end + 1])
    (RAW / "server-vl" / "server_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    algorithm = info.get("speculative_algorithm")
    if algorithm not in (None, "", "AR", "None"):
        raise SystemExit(f"server is not autoregressive: {algorithm}")
    if str(info.get("model_path")) != MODEL["path"]:
        raise SystemExit(f"model path {info.get('model_path')}")
    if int(info.get("tp_size") or 0) != MODEL["tp"]:
        raise SystemExit(f"tp {info.get('tp_size')}")
    if int(info.get("page_size") or 0) != 128:
        raise SystemExit(f"page {info.get('page_size')}")
    if info.get("attention_backend") != "ascend" or info.get("mm_attention_backend") != "ascend_attn":
        raise SystemExit(f"attention {info.get('attention_backend')} {info.get('mm_attention_backend')}")
    if info.get("disable_cuda_graph") not in (False, "False", None):
        raise SystemExit("cuda graph disabled")
    log("server_info vl AR")


def record_capture(logdir: str) -> None:
    assert link is not None
    script = f"""
docker exec -i {CONTAINER} python3 - << 'PY'
from pathlib import Path
import re
text = Path("{logdir}/stdout.log").read_text(encoding="utf-8", errors="replace")
found = sorted(set(int(value) for value in re.findall(r"Capturing: bs=(\\d+)", text)))
print(" ".join(str(value) for value in found))
PY
"""
    text = link.ok(script, timeout=180)
    (RAW / "capture-vl.txt").write_text(text.strip() + "\n", encoding="utf-8")
    log(f"capture vl {text.strip()}")


def session_pids(sid: str) -> list[tuple[str, str]]:
    assert link is not None
    text = link.ok(f"ps -eo pid=,sid=,stat= | awk -v sid={sid} '$2==sid {{print $1, $3}}'")
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((parts[0], parts[1]))
    return rows


def stop_server(server: dict | None) -> None:
    global current_server
    if server is None:
        return
    assert link is not None
    log("stopping vl")
    if alive(server["pid"]):
        again = read_identity(server["pid"])
        keys = ("pid", "nspid", "container_nspid", "sid", "start_ticks", "uid", "boot_id")
        if again is None or any(again.get(key) != server["identity"].get(key) for key in keys):
            raise SystemExit("refusing to signal; identity changed")
        for member, stat in session_pids(again["sid"]):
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
        if alive(server["pid"]):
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
    chips = link.ok("npu-smi info -t proc-mem -i 1 -c 0; echo '---'; npu-smi info -t proc-mem -i 1 -c 1")
    pull_tree(server["logdir"], RAW / "server-vl-log")
    (RAW / "server-vl" / "port-after.txt").write_text(port, encoding="utf-8")
    (RAW / "server-vl" / "npu-after.txt").write_text(chips, encoding="utf-8")
    current_server = None
    if port.strip():
        raise SystemExit("port 30000 still listening")
    log("stopped vl")


def pull_tree(remote_dir: str, destination: Path) -> None:
    assert link is not None
    host_dir = f"/tmp/ar-e2e-2026-12-03-b-out-{destination.name}"
    stage = Path(f"/tmp/ar-pull-{destination.name}")
    if stage.exists():
        shutil.rmtree(stage)
    link.ok(f"rm -rf {host_dir}")
    link.ok(f"docker cp {CONTAINER}:{remote_dir} {host_dir}", timeout=1800)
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


def log_size(logdir: str) -> int:
    assert link is not None
    code, text = link.run(f"docker exec {CONTAINER} stat -c %s {logdir}/stdout.log")
    if code != 0:
        return -1
    for line in reversed(text.splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    return -1


def flush_report(logdir: str, start: int) -> str:
    assert link is not None
    script = f"""
docker exec -i {CONTAINER} python3 - << 'PY'
from pathlib import Path
data = Path("{logdir}/stdout.log").read_bytes()[{start}:]
text = data.decode("utf-8", "replace")
print("flush_success", text.count("Cache flushed successfully"))
print("flush_http_200", text.count('POST /flush_cache HTTP/1.1" 200'))
PY
"""
    return link.ok(script, timeout=180)


def run_trial(server: dict, trial: dict) -> dict:
    assert link is not None
    outdir = f"{TMP}/{trial['id']}"
    logdir = server["logdir"]
    log(f"start {trial['id']} {trial['dataset']} c{trial['concurrency']}")
    link.ok(f"docker exec {CONTAINER} mkdir -p {outdir}")
    start = log_size(logdir)
    script = (
        "set +e\n"
        f"docker exec {CONTAINER} bash -lc "
        + shlex.quote(
            f"bash {STAGE}/tools/npu_trial.sh {trial['dataset']} {trial['concurrency']} {outdir} "
            f"> {outdir}/client.stdout 2>&1"
        )
        + "\necho CLIENT_EXIT:$?\n"
    )
    process = subprocess.Popen(
        link.base + [link.remote_command(script)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    idle_since = time.time()
    last_size = start
    while process.poll() is None:
        time.sleep(30)
        if not alive(server["pid"]):
            log(f"{trial['id']} server died while client running")
        size = log_size(logdir)
        if size != last_size:
            last_size = size
            idle_since = time.time()
        elif time.time() - idle_since > 1200:
            log(f"{trial['id']} target log idle {int(time.time() - idle_since)}s")
            idle_since = time.time()
    assert process.stdout is not None
    client_note = redact(process.stdout.read() or "")
    process.wait()
    exit_match = re.search(r"CLIENT_EXIT:(\d+)", client_note)
    client_exit = int(exit_match.group(1)) if exit_match else 1
    report = flush_report(logdir, max(start, 0))
    local = RAW / trial["id"]
    pull_tree(outdir, local)
    (local / "remote-exit.txt").write_text(client_note, encoding="utf-8")
    (local / "flush.txt").write_text(report, encoding="utf-8")
    parsed = parse_trial(local, trial, client_exit)
    log(
        f"{trial['id']} exit {parsed['client_exit']} {parsed.get('n_ok')}/{parsed.get('n_total')} "
        f"wall {parsed.get('wall_s')} tok/s {parsed.get('tok_s')} decode {parsed.get('decode_tok_s')}"
    )
    return parsed


def _flush_count(text: str, key: str) -> int:
    for line in text.splitlines():
        if line.startswith(key + " "):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return 0
    return 0


def parse_trial(local: Path, trial: dict, client_exit: int) -> dict:
    manifests = list(local.glob("*.run.json"))
    stdout_path = local / "client.stdout"
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    row = {
        "id": trial["id"],
        "phase": "official",
        "dataset": trial["dataset"],
        "concurrency": trial["concurrency"],
        "model": MODEL["name"],
        "label": MODEL["label"],
        "tp": MODEL["tp"],
        "cards": MODEL["cards"],
        "client_exit": client_exit,
    }
    match = SUMMARY_RE.findall(stdout)
    wall = WALL_RE.findall(stdout)
    if match:
        row["stdout_ok"], row["stdout_total"] = (int(match[-1][0]), int(match[-1][1]))
    if wall:
        row["wall_s"] = float(wall[-1])
    if len(manifests) != 1:
        row["error"] = f"manifests {len(manifests)}"
        row["problems"] = ["manifest"]
        row["ok"] = False
        return row
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    summary = manifest.get("summary") or {}
    server = manifest.get("server") or {}
    settings = server.get("settings") or {}
    algorithm = settings.get("speculative_algorithm") or "AR"
    if server.get("status") != "available":
        algorithm = "unknown"
    row.update({
        "n_ok": summary.get("n_ok"),
        "n_total": summary.get("n_total"),
        "tokens": summary.get("total_tokens"),
        "tok_s": summary.get("output_tok_s"),
        "decode_tok_s": summary.get("decode_tok_s"),
        "algorithm": algorithm,
        "model_path": settings.get("model_path"),
    })
    jsonl = list(local.glob("client.*.jsonl"))
    if len(jsonl) == 1:
        lines = [json.loads(line) for line in jsonl[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        ok = [item for item in lines if not item.get("error")]
        row["jsonl_lines"] = len(lines)
        row["jsonl_ok"] = len(ok)
        row["jsonl_tokens"] = sum(item.get("completion_tokens") or 0 for item in ok)
    flush = (local / "flush.txt").read_text(encoding="utf-8", errors="replace") if (local / "flush.txt").is_file() else ""
    row["flush_success"] = _flush_count(flush, "flush_success")
    row["flush_http_200"] = _flush_count(flush, "flush_http_200")
    expected = trial["expected"]
    problems = []
    if client_exit != 0:
        problems.append("client exit")
    if row.get("n_ok") != expected or row.get("n_total") != expected:
        problems.append("count")
    if row.get("jsonl_lines") != expected or row.get("jsonl_ok") != expected:
        problems.append("jsonl")
    if row.get("algorithm") != "AR":
        problems.append("algorithm")
    if str(row.get("model_path")) != MODEL["path"]:
        problems.append("model")
    if row.get("flush_http_200", 0) < 1 or row.get("flush_success", 0) < 1:
        problems.append("flush")
    tokens = row.get("tokens")
    jsonl_tokens = row.get("jsonl_tokens")
    if tokens is None or jsonl_tokens is None or abs(float(tokens) - float(jsonl_tokens)) > 0.1:
        problems.append("tokens")
    wall_s = row.get("wall_s")
    tok_s = row.get("tok_s")
    if tokens is None or not wall_s or not tok_s or row.get("decode_tok_s") is None:
        problems.append("throughput")
    else:
        rounding = abs(float(tok_s)) * 0.0005 / max(float(wall_s), 1e-6)
        if abs(float(tokens) / float(wall_s) - float(tok_s)) > max(0.05, rounding):
            problems.append("throughput")
    row["problems"] = problems
    row["ok"] = not problems
    return row


def write_results(rows: list[dict], stopped: str) -> None:
    global results_written
    if results_written:
        return
    results_written = True
    summary = {"run_id": RUN_ID, "stopped": stopped, "trials": rows}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    passed = stopped == "" and len(rows) == len(TRIALS) and all(row.get("ok") for row in rows)
    checks = {
        "run_id": RUN_ID,
        "passed": passed,
        "stopped": stopped,
        "trials": [
            {
                "id": row.get("id"),
                "ok": row.get("ok"),
                "problems": row.get("problems", []),
                "dataset": row.get("dataset"),
                "concurrency": row.get("concurrency"),
                "n_ok": row.get("n_ok"),
                "n_total": row.get("n_total"),
                "tokens": row.get("tokens"),
                "wall_s": row.get("wall_s"),
                "tok_s": row.get("tok_s"),
                "decode_tok_s": row.get("decode_tok_s"),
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
    if passed:
        lines.append(
            "4 格都跑完。每格成功数等于 100，Algorithm 为 AR。预热后的 flush 有 HTTP 200 和 "
            "Cache flushed successfully。Decode tok/s 是可测请求在首个流式块之后的 token 数除以各请求解码时长之和。"
            "wall tok/s 是总输出 token 除以正式 wall。"
        )
    else:
        lines.append(f"未完成。{stopped_line or '有格未通过'}。已跑各格的数字如下。")
    lines.append("")
    lines.append(
        "| 试验 | 模型 | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | Decode tok/s | flush |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        lines.append(
            "| {id} | {label} | {dataset} | {concurrency} | {ok}/{total} | {tokens} | {wall} | {rate} | {decode} | {flush} |".format(
                id=row.get("id"),
                label=row.get("label"),
                dataset=row.get("dataset"),
                concurrency=row.get("concurrency"),
                ok=row.get("n_ok"),
                total=row.get("n_total"),
                tokens=row.get("tokens"),
                wall=row.get("wall_s"),
                rate=None if row.get("tok_s") is None else round(float(row["tok_s"]), 3),
                decode=None if row.get("decode_tok_s") is None else round(float(row["decode_tok_s"]), 3),
                flush=f"{row.get('flush_success')}/{row.get('flush_http_200')}",
            )
        )
    lines.append("")
    lines.append("清理和隧道核对见 `raw/server-vl/` 与 `raw/sync/tunnels-after.txt`。")
    lines.append("")
    run_md = (RUN / "run.md").read_text(encoding="utf-8")
    marker = "\n## 结果\n"
    if marker not in run_md:
        raise SystemExit("run.md has no result section")
    (RUN / "run.md").write_text(run_md.split(marker, 1)[0] + "\n" + "\n".join(lines), encoding="utf-8")
    index = INDEX.read_text(encoding="utf-8")
    result = "4 格都跑完" if passed else (stopped_line or "有格未通过")
    result = result.replace("|", "/")[:180]
    suffix = "| [记录](2026-12-03-b/run.md) |"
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
    try:
        if current_server is not None:
            stop_server(current_server)
    except Exception as exc:  # noqa: BLE001
        log(f"cleanup after signal failed: {exc}")
    try:
        write_results(ROWS, f"signal {signum}")
    except Exception as exc:  # noqa: BLE001
        log(f"results after signal failed: {exc}")
    raise SystemExit(128 + signum)


def close_master() -> None:
    if link is None:
        return
    subprocess.run(
        ["ssh", "-F", "/dev/null", "-o", f"ControlPath={SOCKET}", "-o", "ControlMaster=no",
         "-O", "exit", link.target],
        text=True, capture_output=True,
    )


def main() -> int:
    global link
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    RAW.mkdir(parents=True, exist_ok=True)
    password, jump, target = lab_secrets()
    SECRETS.extend([password, jump, target, jump.split("@", 1)[1], target.split("@", 1)[1]])
    link = Link(jump, target)
    stopped = ""
    before = ""
    server = None
    try:
        link.open_master(password)
        link.probe_decoder()
        manifest = local_manifest()
        write_manifest(manifest)
        remote_precheck("initial")
        data_identity()
        stage_tools()
        check_remote_tools(manifest)
        before = tunnel_fingerprint()
        (SYNC / "tunnels-before.txt").write_text(before, encoding="utf-8")
        log("package sync skipped; autoregressive uses the NPU tree as it is")
        check_local(manifest)
        remote_precheck("vl")
        server = start_server()
        wait_health(server)
        check_server_info()
        record_capture(server["logdir"])
        for trial in TRIALS:
            check_local(manifest)
            check_remote_tools(manifest)
            parsed = run_trial(server, trial)
            ROWS.append(parsed)
            with (RAW / "progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            if not parsed.get("ok"):
                stopped = f"停在 {trial['id']}: {parsed.get('problems')}"
                raise SystemExit(stopped)
        stop_server(server)
        server = None
        after = tunnel_fingerprint()
        (SYNC / "tunnels-after.txt").write_text(after, encoding="utf-8")
        delta = tunnel_delta(before, after)
        if delta:
            stopped = stopped or f"隧道身份变化 {delta}"
            log(stopped)
    except (SystemExit, Exception) as exc:  # noqa: BLE001
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            raise
        stopped = stopped or redact(str(exc))
        log(stopped)
        if current_server is not None:
            try:
                stop_server(current_server)
            except Exception as stop_exc:  # noqa: BLE001
                log(f"cleanup failed: {stop_exc}")
        try:
            after = tunnel_fingerprint()
        except Exception as tunnel_exc:  # noqa: BLE001
            after = f"tunnel read failed: {tunnel_exc}"
        (SYNC / "tunnels-after.txt").write_text(redact(after), encoding="utf-8")
    write_results(ROWS, stopped)
    seal()
    close_master()
    log("drive finished " + (stopped or "ok"))
    return 0 if stopped == "" else 1


if __name__ == "__main__":
    sys.exit(main())
