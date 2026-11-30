#!/usr/bin/env python3
"""Drive the 2026-11-30-a SR sequence-length run.

Formal HTTP requests are sent only inside the NPU container. This process
starts the local Draft, the NPU Target, and that remote client. Laboratory
credentials are read from AGENTS.md into memory and are not written to the
run directory.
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
import urllib.request
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = Path("/home/liujg/workspace/sglang")
RAW = RUN / "raw"
SYNC = RAW / "sync"
DRAFT_CONTAINER = "liujg_sglang"
TARGET_CONTAINER = "sglang-cann8_5_0-liujg"
STAGE = "/mnt/user/liujg/e2e-2026-11-30-a"
TMP = "/tmp/e2e-2026-11-30-a"
SOCKET = Path("/tmp/sr-e2e-2026-11-30-a.sock")
INDEX = REPO / "test_sglang_liujg/clear_tree/validate/e2e/README.md"
NPU_ROOT = "/mnt/user/liujg/sglang"
PACKAGE = "python/sglang/srt/speculative/standalone_remote"
SHARED = (
    "python/sglang/srt/server_args.py",
    "python/sglang/srt/managers/scheduler.py",
    "python/sglang/srt/speculative/spec_info.py",
)
HASH_FILES = (
    "meta.json",
    "run.md",
    "tools/drive.py",
    "tools/start-draft.sh",
    "tools/start-target.sh",
    "tools/npu_trial.sh",
    "tools/process_identity.py",
    "tools/eval_spectre_gsm8k_serving.py",
    "tools/eval_spectre_textbench_serving.py",
    "tools/eval_spectre_sr_tune_mix_serving.py",
    "tools/eval_spectre_rsteller.py",
    "tools/eval_spectre_rsteller_serving.py",
)
REMOTE_FILES = tuple(
    path for path in HASH_FILES if path.startswith("tools/") and path != "tools/drive.py" and path != "tools/start-draft.sh"
)
DATA_PAIRS = (
    (
        "alpaca_data_transform.jsonl",
        "/home_18T/liujg/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl",
        "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl",
    ),
    (
        "HumanEval.jsonl",
        "/home_18T/liujg/alpaca_and_MT_bench_and_humaneval/HumanEval.jsonl",
        "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/HumanEval.jsonl",
    ),
    (
        "question.jsonl",
        "/home_18T/liujg/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl",
        "/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl",
    ),
    (
        "test.jsonl",
        "/home_18T/liujg/grade-school-math-master/grade_school_math/data/test.jsonl",
        "/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl",
    ),
    (
        "train.jsonl",
        "/home_18T/liujg/grade-school-math-master/grade_school_math/data/train.jsonl",
        "/mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/train.jsonl",
    ),
)
MIX_LOCAL = Path("/home_18T/liujg/alpaca_and_MT_bench_and_humaneval/sr_tune_mix10.jsonl")
MIX_REMOTE = f"{STAGE}/data/sr_tune_mix10.jsonl"
MODELS = (
    {
        "name": "vl",
        "label": "Qwen3-VL-32B-Instruct",
        "tp": 2,
        "cards": "2,3",
        "target": "/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct",
        "draft": "/home_18T/liujg/Hugging_Face/mllmTeam/Qwen3-VL-2B-Instruct-W8A8-INT8",
        "mm": "triton_attn",
    },
    {
        "name": "qwen3",
        "label": "Qwen3-32B",
        "tp": 2,
        "cards": "2,3",
        "target": "/mnt/user/liujg/Downloads/Qwen3-32B",
        "draft": "/home_18T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-0.6B",
        "mm": "",
    },
    {
        "name": "qwen25",
        "label": "Qwen2.5-14B-Instruct",
        "tp": 1,
        "cards": "2",
        "target": "/mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct",
        "draft": "/home_18T/liujg/Hugging_Face/Qwen/Qwen2.5/Qwen2.5-0.5B-Instruct",
        "mm": "",
    },
)
DATASETS = (
    ("gsm8k", 100),
    ("alpaca", 100),
    ("mtbench", 80),
    ("humaneval", 100),
)
WALL_RE = re.compile(r"wall=([0-9]+(?:\.[0-9]+)?)s")
SUMMARY_RE = re.compile(r"summary items=(\d+)/(\d+)")
SECRETS: list[str] = []
current_pair: dict | None = None
link: "Link | None" = None
ROWS: list[dict] = []
CAPTURES: list[dict] = []
WINNERS: dict[tuple[str, int], int] = {}
results_written = False
pair_seq = 0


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


def package_listing(root: Path) -> list[tuple[str, Path]]:
    base = root / PACKAGE
    found = []
    for path in base.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or rel.name.endswith(".pyc") or rel.name.endswith(".tmp"):
            continue
        found.append((rel.as_posix(), path))
    found.sort(key=lambda item: item[0])
    return found


def local_package() -> dict[str, str]:
    return {rel: file_sha256(path) for rel, path in package_listing(REPO)}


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
        ask = Path("/tmp/sr-e2e-2026-11-30-a-askpass")
        ask.write_text("#!/bin/sh\nprintf '%s\\n' \"$SR_E2E_PW\"\n", encoding="utf-8")
        ask.chmod(0o700)
        env = os.environ.copy()
        env["SR_E2E_PW"] = password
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
        remote_path = f"/tmp/sr-e2e-2026-11-30-a-cmd-{self.seq}.sh"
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


def local_run(command: list[str], timeout: float | None = 120) -> tuple[int, str]:
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"local timeout {timeout}") from exc
    return result.returncode, redact((result.stdout or "") + (result.stderr or ""))


def local_ok(command: list[str], timeout: float | None = 120) -> str:
    code, text = local_run(command, timeout)
    if code != 0:
        raise SystemExit(f"local exit {code}: {' '.join(command[:3])}\n{text[-2000:]}")
    return text


def docker_exec(container: str, script: str, timeout: float | None = 180) -> str:
    return local_ok(["docker", "exec", container, "bash", "-lc", script], timeout)


def schedule() -> list[dict]:
    trials = []
    number = 1
    for model in MODELS:
        for steps in (4, 5, 6):
            for concurrency in (1, 4):
                trials.append({
                    "id": f"{number:02d}",
                    "phase": "tune",
                    "model": model["name"],
                    "steps": steps,
                    "concurrency": concurrency,
                    "dataset": "mix",
                    "expected": 40,
                })
                number += 1
    for model in MODELS:
        for concurrency in (1, 4):
            for dataset, expected in DATASETS:
                trials.append({
                    "id": f"{number:02d}",
                    "phase": "official",
                    "model": model["name"],
                    "steps": None,
                    "concurrency": concurrency,
                    "dataset": dataset,
                    "expected": expected,
                })
                number += 1
    if number != 43:
        raise SystemExit(f"schedule length {number - 1}")
    return trials


def model_by_name(name: str) -> dict:
    for model in MODELS:
        if model["name"] == name:
            return model
    raise SystemExit(f"unknown model {name}")


def read_identity(pid: str, remote: bool) -> dict[str, str] | None:
    if remote:
        assert link is not None
        code, text = link.run(f"python3 /tmp/sr-e2e-2026-11-30-a-process-identity.py {pid}")
    else:
        code, text = local_run([
            "python3", str(RUN / "tools/process_identity.py"), pid,
        ])
    found = {}
    for line in text.splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and re.fullmatch(r"[a-z_]+", parts[0]):
            found[parts[0]] = parts[1]
    if code != 0 or "pid" not in found or "sid" not in found:
        return None
    return found


def host_pid_from_nspid(nspid: str, remote: bool) -> str:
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
    if remote:
        assert link is not None
        text = link.ok(script, timeout=180)
    else:
        text = local_ok(["python3", "-c", script.split("python3 -c '", 1)[1].rsplit("'", 1)[0]], timeout=60)
    found = [line.strip() for line in text.splitlines() if line.strip().isdigit()]
    if len(found) != 1:
        raise SystemExit(f"host pid for container {nspid}: {found}")
    return found[0]


def local_host_pid(nspid: str) -> str:
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "status").read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("NSpid:") and line.split()[-1] == nspid:
                found.append(entry.name)
                break
    if len(found) != 1:
        raise SystemExit(f"host pid for container {nspid}: {found}")
    return found[0]


def alive(pid: str, remote: bool) -> bool:
    if remote:
        assert link is not None
        _code, text = link.run(f"ps -p {pid} -o stat=")
    else:
        _code, text = local_run(["ps", "-p", pid, "-o", "stat="])
    for line in text.splitlines():
        token = line.strip()
        if re.fullmatch(r"[RSDZTWXI][slNLps+<]*", token):
            return not token.startswith("Z")
    return False


def tunnel_fingerprint(remote: bool) -> str:
    if remote:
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
    else:
        _code, text = local_run(["ps", "-eo", "pid=,args="])
        rows = []
        for line in text.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2 or not parts[0].isdigit():
                continue
            if " -N " not in f" {parts[1]}" or parts[1].startswith("awk"):
                continue
            digest = hashlib.sha256(parts[1].encode()).hexdigest()
            rows.append(f"{parts[0]} {digest}")
        text = "\n".join(rows)
    lines = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        identity = read_identity(parts[0], remote)
        if identity is None:
            lines.append(f"{parts[0]} missing")
            continue
        lines.append(
            f"{parts[0]} {identity.get('start_ticks')} {identity.get('uid')} "
            f"{identity.get('boot_id')} {parts[1]}"
        )
    return "\n".join(sorted(lines)) + "\n"


def local_precheck(tag: str) -> None:
    running = docker_exec(DRAFT_CONTAINER, "true")
    del running
    state = local_ok(["docker", "inspect", "-f", "{{.State.Running}}", DRAFT_CONTAINER])
    if "true" not in state:
        raise SystemExit("draft container is not running")
    for port in (30001, 30019):
        _code, text = local_run(["ss", "-H", "-ltn", f"sport = :{port}"])
        if text.strip():
            raise SystemExit(f"local port {port} is in use")
    script = r"""
import os
from pathlib import Path
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    try:
        raw = (entry / "cmdline").read_bytes()
        stat = (entry / "stat").read_text()
    except OSError:
        continue
    end = stat.rfind(")")
    if end < 0 or end + 2 >= len(stat):
        continue
    state = stat[end + 2 :].split()[0]
    if state.startswith("Z"):
        continue
    text = raw.replace(b"\0", b" ").decode("utf-8", "replace")
    if text.startswith("awk ") or text.startswith("python3 -c"):
        continue
    if "sglang.launch_server" in text or "sglang::" in text:
        print(entry.name, state, text[:180])
"""
    code, text = local_run(["python3", "-c", script])
    if code != 0:
        raise SystemExit(f"local process scan failed\n{text[-1000:]}")
    if text.strip():
        raise SystemExit(f"local live service\n{text}")
    code, text = local_run([
        "nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader",
    ])
    if code != 0:
        raise SystemExit(f"nvidia-smi failed\n{text[-1000:]}")
    if text.strip():
        raise SystemExit(f"draft GPU is not idle\n{text}")
    for model in MODELS:
        if not Path(model["draft"]).is_dir():
            raise SystemExit(f"draft model missing {model['name']}")
    (SYNC / f"precheck-local-{tag}.txt").write_text("idle\n", encoding="utf-8")
    log(f"local precheck {tag} ok")


def remote_precheck(tag: str) -> None:
    assert link is not None
    script = f"""
set +e
echo '=== docker ==='
docker inspect -f '{{{{.State.Running}}}}' {TARGET_CONTAINER}
echo '=== port 30000 ==='
ss -H -ltn 'sport = :30000'
echo '=== port 30019 ==='
ss -H -ltnp 'sport = :30019'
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
    (SYNC / f"precheck-remote-{tag}.txt").write_text(text, encoding="utf-8")
    if "true" not in text.split("=== port 30000 ===", 1)[0]:
        raise SystemExit("target container is not running")
    port = text.split("=== port 30000 ===", 1)[1].split("=== port 30019 ===", 1)[0]
    if port.strip():
        raise SystemExit("port 30000 is in use")
    tunnel = text.split("=== port 30019 ===", 1)[1].split("=== live service ===", 1)[0]
    if not tunnel.strip() or "python" in tunnel or "sglang" in tunnel:
        raise SystemExit("NPU RPC port is not held by the existing tunnel")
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


def remote_hashes(paths: list[str]) -> dict[str, str]:
    assert link is not None
    listing = "\n".join(paths)
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
import hashlib
from pathlib import Path
root = Path("{NPU_ROOT}")
for name in '''{listing}'''.splitlines():
    path = root / name
    if not path.is_file():
        print("MISSING", name)
        continue
    print(hashlib.sha256(path.read_bytes()).hexdigest(), name)
PY
"""
    text = link.ok(script, timeout=300)
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            found[parts[1]] = parts[0]
        elif parts and parts[0] == "MISSING":
            found[parts[1]] = "MISSING"
    return found


def remote_package() -> dict[str, str]:
    assert link is not None
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
import hashlib, os
root = "{NPU_ROOT}/{PACKAGE}"
base = "{NPU_ROOT}"
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [name for name in dirnames if name != "__pycache__"]
    for name in sorted(filenames):
        if name.endswith(".pyc") or name.endswith(".tmp"):
            continue
        path = os.path.join(dirpath, name)
        if os.path.islink(path):
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        print(digest.hexdigest(), os.path.relpath(path, base))
PY
"""
    text = link.ok(script, timeout=300)
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            found[parts[1]] = parts[0]
    return found


def check_shared() -> None:
    local = {rel: file_sha256(REPO / rel) for rel in SHARED}
    remote = remote_hashes(list(SHARED))
    lines = []
    mismatch = []
    for rel in SHARED:
        lines.append(f"local  {local[rel]}  {rel}")
        lines.append(f"remote {remote.get(rel, 'ABSENT')}  {rel}")
        if remote.get(rel) != local[rel]:
            mismatch.append(rel)
    (SYNC / "shared-files.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mismatch:
        raise SystemExit(f"shared files differ: {mismatch}")
    log("shared files match")


def sync_package() -> None:
    assert link is not None
    local = local_package()
    remote = remote_package()
    lines = [f"{digest}  {rel}" for rel, digest in sorted(local.items())]
    (SYNC / "package-local.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [f"{digest}  {rel}" for rel, digest in sorted(remote.items())]
    (SYNC / "package-remote-before.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if local == remote:
        log(f"standalone_remote matches ({len(local)} files)")
        return
    log("standalone_remote differs; backing up and syncing that package")
    backup = SYNC / "standalone_remote-backup.tar"
    if not backup.exists():
        link.ok(
            f"docker exec {TARGET_CONTAINER} tar -C {NPU_ROOT} -cf /tmp/sr-2026-11-30-a-standalone-backup.tar {PACKAGE}",
            timeout=300,
        )
        link.ok("rm -f /tmp/sr-2026-11-30-a-standalone-backup.tar")
        link.ok(
            f"docker cp {TARGET_CONTAINER}:/tmp/sr-2026-11-30-a-standalone-backup.tar /tmp/sr-2026-11-30-a-standalone-backup.tar"
        )
        scp_back("/tmp/sr-2026-11-30-a-standalone-backup.tar", backup)
    tar_path = Path("/tmp/sr-2026-11-30-a-standalone.tar")
    with tarfile.open(tar_path, "w") as archive:
        for rel, path in package_listing(REPO):
            archive.add(path, arcname=rel)
    link.ok("rm -f /tmp/sr-2026-11-30-a-standalone.tar")
    scp(tar_path, "/tmp/sr-2026-11-30-a-standalone.tar")
    tar_path.unlink()
    link.ok(
        f"docker cp /tmp/sr-2026-11-30-a-standalone.tar {TARGET_CONTAINER}:/tmp/sr-2026-11-30-a-standalone.tar && "
        f"docker exec {TARGET_CONTAINER} tar -C {NPU_ROOT} -xf /tmp/sr-2026-11-30-a-standalone.tar && "
        f"docker exec {TARGET_CONTAINER} chown -R 1008:1008 {NPU_ROOT}/{PACKAGE}"
    )
    remote = remote_package()
    extra = sorted(set(remote) - set(local))
    changed = [rel for rel in local if remote.get(rel) != local[rel]]
    if changed:
        (SYNC / "package-sync-mismatch.txt").write_text(
            "changed\n" + "\n".join(changed) + "\n", encoding="utf-8"
        )
        raise SystemExit(f"package content differs: {changed}")
    if extra:
        quoted = " ".join(shlex.quote(rel) for rel in extra)
        link.ok(
            f"docker exec {TARGET_CONTAINER} tar -C {NPU_ROOT} -cf /tmp/sr-2026-11-30-a-package-extra.tar {quoted}",
            timeout=300,
        )
        link.ok("rm -f /tmp/sr-2026-11-30-a-package-extra.tar")
        link.ok(
            f"docker cp {TARGET_CONTAINER}:/tmp/sr-2026-11-30-a-package-extra.tar /tmp/sr-2026-11-30-a-package-extra.tar"
        )
        extra_tar = SYNC / "package-extra.tar"
        if not extra_tar.exists():
            scp_back("/tmp/sr-2026-11-30-a-package-extra.tar", extra_tar)
        (SYNC / "package-extra.txt").write_text("\n".join(extra) + "\n", encoding="utf-8")
        remove = " ".join(shlex.quote(f"{NPU_ROOT}/{rel}") for rel in extra)
        link.ok(f"docker exec {TARGET_CONTAINER} rm -f {remove}")
        remote = remote_package()
        log(f"moved {len(extra)} extra package files out of the NPU tree")
    lines = [f"{digest}  {rel}" for rel, digest in sorted(remote.items())]
    (SYNC / "package-remote-after.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if remote != local:
        raise SystemExit("package hash mismatch after sync")
    log("standalone_remote synced")


def data_identity() -> None:
    assert link is not None
    local_lines = []
    for name, local, _remote in DATA_PAIRS:
        path = Path(local)
        if not path.is_file():
            raise SystemExit(f"local data missing {name}")
        local_lines.append(f"{file_sha256(path)}  {name}")
    if not MIX_LOCAL.is_file():
        raise SystemExit("mix file missing")
    mix_hash = file_sha256(MIX_LOCAL)
    local_lines.append(f"{mix_hash}  sr_tune_mix10.jsonl")
    listing = "\n".join(remote for _name, _local, remote in DATA_PAIRS)
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
import hashlib
from pathlib import Path
for name in '''{listing}'''.splitlines():
    path = Path(name)
    if not path.is_file():
        raise SystemExit("MISSING " + name)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
PY
"""
    text = link.ok(script, timeout=300)
    remote = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            remote[parts[1]] = parts[0]
    mismatch = []
    for name, _local, _remote in DATA_PAIRS:
        local_hash = next(line.split()[0] for line in local_lines if line.endswith(f"  {name}"))
        if remote.get(name) != local_hash:
            mismatch.append(name)
    (SYNC / "data-identity.txt").write_text(
        "local\n" + "\n".join(local_lines) + "\nremote\n" + text + "\n",
        encoding="utf-8",
    )
    if mismatch:
        raise SystemExit(f"data hash mismatch {mismatch}")
    link.ok(f"docker exec {TARGET_CONTAINER} mkdir -p {STAGE}/data")
    scp(MIX_LOCAL, "/tmp/sr-tune-mix10.jsonl")
    link.ok(
        f"docker cp /tmp/sr-tune-mix10.jsonl {TARGET_CONTAINER}:{MIX_REMOTE} && rm -f /tmp/sr-tune-mix10.jsonl"
    )
    copied = link.ok(
        f"docker exec {TARGET_CONTAINER} sha256sum {MIX_REMOTE}"
    )
    if mix_hash not in copied:
        raise SystemExit("mix copy hash mismatch")
    link.ok(
        f"docker exec {TARGET_CONTAINER} python3 -c 'import aiohttp; print(aiohttp.__version__)'"
    )
    log("data identity matches")


def stage_tools() -> None:
    assert link is not None
    tar_path = Path("/tmp/sr-e2e-2026-11-30-a-tools.tar")
    with tarfile.open(tar_path, "w") as archive:
        for relative in REMOTE_FILES:
            archive.add(RUN / relative, arcname=relative)
    link.ok("rm -rf /tmp/sr-e2e-2026-11-30-a-upload && mkdir -p /tmp/sr-e2e-2026-11-30-a-upload")
    scp(tar_path, "/tmp/sr-e2e-2026-11-30-a-tools.tar")
    tar_path.unlink()
    link.ok(
        "rm -rf /tmp/sr-e2e-2026-11-30-a-upload/tools && "
        "tar -C /tmp/sr-e2e-2026-11-30-a-upload -xf /tmp/sr-e2e-2026-11-30-a-tools.tar && "
        f"docker exec {TARGET_CONTAINER} rm -rf {STAGE}/tools && "
        f"docker exec {TARGET_CONTAINER} mkdir -p {STAGE} && "
        f"docker cp /tmp/sr-e2e-2026-11-30-a-upload/tools {TARGET_CONTAINER}:{STAGE}/tools && "
        "cp /tmp/sr-e2e-2026-11-30-a-upload/tools/process_identity.py "
        "/tmp/sr-e2e-2026-11-30-a-process-identity.py"
    )


def check_remote_tools(manifest: dict[str, str]) -> None:
    assert link is not None
    script = "\n".join(
        ["set -euo pipefail", f"cd {STAGE}"]
        + [f"sha256sum {shlex.quote(path)}" for path in REMOTE_FILES]
    )
    text = link.ok(f"docker exec {TARGET_CONTAINER} bash -lc {shlex.quote(script)}")
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            found[parts[1]] = parts[0]
    changed = [path for path in REMOTE_FILES if found.get(path) != manifest.get(path)]
    if changed:
        raise SystemExit(f"remote freeze mismatch: {changed}")


def parse_server_info(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise SystemExit(f"server_info missing json\n{text[-1000:]}")
    return json.loads(text[start : end + 1])


def fetch_server_info(port: int, remote: bool) -> dict:
    script = f"""
import json, urllib.request
info = json.load(urllib.request.urlopen("http://127.0.0.1:{port}/server_info", timeout=30))
keys = (
    "model_path", "tp_size", "page_size", "attention_backend", "mm_attention_backend",
    "speculative_algorithm", "speculative_verify_mode", "speculative_num_steps",
    "speculative_eagle_topk", "speculative_num_draft_tokens", "max_running_requests",
    "cuda_graph_max_bs", "cuda_graph_bs", "disable_cuda_graph", "standalone_remote_role",
    "mem_fraction_static",
)
print(json.dumps({{key: info.get(key) for key in keys}}, default=str))
"""
    if remote:
        assert link is not None
        text = link.ok(
            f"docker exec -i {TARGET_CONTAINER} python3 - << 'PY'\n{script}\nPY",
            timeout=60,
        )
    else:
        text = local_ok(["python3", "-c", script], timeout=60)
    return parse_server_info(text)


def expect_server_info(info: dict, model: dict, steps: int, role: str) -> None:
    problems = []
    if info.get("speculative_algorithm") != "STANDALONE_REMOTE":
        problems.append("algorithm")
    if info.get("standalone_remote_role") != role:
        problems.append("role")
    if int(info.get("speculative_num_steps") or 0) != steps:
        problems.append("steps")
    if int(info.get("speculative_eagle_topk") or 0) != 1:
        problems.append("topk")
    if int(info.get("speculative_num_draft_tokens") or 0) != steps + 1:
        problems.append("draft_tokens")
    if str(info.get("speculative_verify_mode") or "auto") not in ("auto", ""):
        problems.append("verify")
    if int(info.get("max_running_requests") or 0) != 4:
        problems.append("max_running")
    if int(info.get("cuda_graph_max_bs") or 0) != 4:
        problems.append("graph_max")
    if info.get("disable_cuda_graph") not in (False, "False", None):
        problems.append("graph_disabled")
    if role == "target":
        if str(info.get("model_path")) != model["target"]:
            problems.append("model")
        if int(info.get("tp_size") or 0) != model["tp"]:
            problems.append("tp")
        if int(info.get("page_size") or 0) != 128:
            problems.append("page")
        if info.get("attention_backend") != "ascend":
            problems.append("attention")
        if info.get("mm_attention_backend") != "ascend_attn":
            problems.append("mm")
    else:
        if str(info.get("model_path")) != model["draft"]:
            problems.append("model")
        if int(info.get("tp_size") or 0) != 1:
            problems.append("tp")
        if int(info.get("page_size") or 0) != 1:
            problems.append("page")
        if info.get("attention_backend") != "triton":
            problems.append("attention")
        if model["mm"] and info.get("mm_attention_backend") != model["mm"]:
            problems.append("mm")
        try:
            fraction = float(info.get("mem_fraction_static"))
        except (TypeError, ValueError):
            fraction = -1
        if abs(fraction - 0.6) > 0.001:
            problems.append("mem")
    if problems:
        raise SystemExit(f"{role} server_info {model['name']} steps {steps}: {problems} {info}")


def wait_local_health(pid: str, log_path: Path, name: str) -> None:
    deadline = time.time() + 6 * 3600
    last = -1
    while time.time() < deadline:
        try:
            urllib.request.urlopen("http://127.0.0.1:30001/health", timeout=5).read()
            log(f"draft health ready {name}")
            return
        except Exception:
            pass
        if not alive(pid, remote=False):
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.is_file() else ""
            (log_path.parent / "startup-tail.txt").write_text(tail, encoding="utf-8")
            raise SystemExit(f"draft {name} exited during startup")
        if log_path.is_file():
            size = log_path.stat().st_size
            if size != last:
                last = size
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                latest = lines[-1][:180] if lines else ""
                log(f"draft startup {name} bytes {size} {latest}")
        time.sleep(30)
    raise SystemExit(f"draft {name} health timeout")


def wait_remote_health(pid: str, logdir: str, name: str) -> None:
    assert link is not None
    deadline = time.time() + 6 * 3600
    last = -1
    while time.time() < deadline:
        code, _text = link.run(
            "docker exec "
            f"{TARGET_CONTAINER} python3 -c 'import urllib.request; "
            "urllib.request.urlopen(\"http://127.0.0.1:30000/health\", timeout=5).read()'"
        )
        if code == 0:
            log(f"target health ready {name}")
            return
        if not alive(pid, remote=True):
            tail = link.run(f"docker exec {TARGET_CONTAINER} tail -n 80 {logdir}/stdout.log")[1]
            (RAW / f"startup-tail-{name}.txt").write_text(tail, encoding="utf-8")
            raise SystemExit(f"target {name} exited during startup")
        code, text = link.run(f"docker exec {TARGET_CONTAINER} stat -c %s {logdir}/stdout.log")
        size = -1
        for line in reversed(text.splitlines()):
            if line.strip().isdigit():
                size = int(line.strip())
                break
        if code == 0 and size != last:
            last = size
            tail = link.run(f"docker exec {TARGET_CONTAINER} tail -n 1 {logdir}/stdout.log")[1].strip()
            log(f"target startup {name} bytes {size} {tail[:180]}")
        time.sleep(30)
    raise SystemExit(f"target {name} health timeout")


def capture_batches(logdir: str) -> list[int]:
    assert link is not None
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
from pathlib import Path
import re
text = Path("{logdir}/stdout.log").read_text(encoding="utf-8", errors="replace")
found = sorted(set(int(value) for value in re.findall(r"Capturing: bs=(\\d+)", text)))
print(" ".join(str(value) for value in found))
PY
"""
    text = link.ok(script, timeout=180)
    found = []
    for line in text.splitlines():
        for token in line.split():
            if token.isdigit():
                found.append(int(token))
    return sorted(set(found))


def start_draft(model: dict, steps: int, tag: str) -> dict:
    logdir = RUN / "raw" / f"draft-{tag}"
    if logdir.exists():
        raise SystemExit(f"draft log exists {logdir}")
    logdir.mkdir(parents=True)
    script = str(RUN / "tools/start-draft.sh")
    inner = (
        "export CUDA_VISIBLE_DEVICES=0; "
        f"mkdir -p {shlex.quote(str(logdir))} && nohup setsid bash {shlex.quote(script)} "
        f"{model['name']} {steps} {shlex.quote(str(logdir))} "
        f"> {shlex.quote(str(logdir))}/stdout.log 2>&1 < /dev/null & echo DETACHED"
    )
    text = local_ok(["docker", "exec", DRAFT_CONTAINER, "bash", "-lc", inner])
    if "DETACHED" not in text:
        raise SystemExit(f"draft {tag} did not detach")
    pid_file = logdir / "pid"
    container_pid = ""
    for _ in range(30):
        time.sleep(1)
        if pid_file.is_file():
            container_pid = pid_file.read_text(encoding="utf-8").strip()
            if container_pid.isdigit():
                break
    if not container_pid.isdigit():
        raise SystemExit(f"draft pid missing for {tag}")
    host_pid = local_host_pid(container_pid)
    identity = read_identity(host_pid, remote=False)
    if identity is None or identity.get("container_nspid") != container_pid:
        raise SystemExit(f"draft identity mismatch {tag}")
    (logdir / "identity-start.txt").write_text(
        "".join(f"{key} {identity[key]}\n" for key in identity), encoding="utf-8"
    )
    log(f"draft {tag} pid {host_pid}")
    return {"pid": host_pid, "identity": identity, "logdir": logdir, "container_pid": container_pid}


def start_target(model: dict, steps: int, tag: str) -> dict:
    assert link is not None
    logdir = f"{TMP}/target-{tag}"
    link.ok(f"docker exec {TARGET_CONTAINER} rm -rf {logdir} && docker exec {TARGET_CONTAINER} mkdir -p {logdir}")
    launch = (
        f"docker exec {TARGET_CONTAINER} bash -lc "
        + shlex.quote(
            f"mkdir -p {logdir} && nohup setsid bash {STAGE}/tools/start-target.sh "
            f"{model['name']} {steps} {logdir} > {logdir}/stdout.log 2>&1 < /dev/null & echo DETACHED"
        )
    )
    text = link.ok(launch)
    if "DETACHED" not in text:
        raise SystemExit(f"target {tag} did not detach")
    container_pid = ""
    for _ in range(30):
        time.sleep(1)
        code, text = link.run(f"docker exec {TARGET_CONTAINER} cat {logdir}/pid")
        for line in text.splitlines():
            if line.strip().isdigit():
                container_pid = line.strip()
        if code == 0 and container_pid:
            break
    if not container_pid.isdigit():
        raise SystemExit(f"target pid missing for {tag}")
    host_pid = host_pid_from_nspid(container_pid, remote=True)
    identity = read_identity(host_pid, remote=True)
    if identity is None or identity.get("container_nspid") != container_pid:
        raise SystemExit(f"target identity mismatch {tag}")
    (RAW / f"identity-target-{tag}.txt").write_text(
        "".join(f"{key} {identity[key]}\n" for key in identity), encoding="utf-8"
    )
    log(f"target {tag} pid {host_pid}")
    return {"pid": host_pid, "identity": identity, "logdir": logdir, "container_pid": container_pid}


def start_pair(model: dict, steps: int) -> dict:
    global pair_seq, current_pair
    pair_seq += 1
    tag = f"{model['name']}-s{steps}-g{pair_seq:02d}"
    local_precheck(tag)
    remote_precheck(tag)
    draft = start_draft(model, steps, tag)
    current_pair = {"model": model, "steps": steps, "tag": tag, "draft": draft, "target": None}
    try:
        wait_local_health(draft["pid"], draft["logdir"] / "stdout.log", tag)
        info = fetch_server_info(30001, remote=False)
        (draft["logdir"] / "server_info.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        expect_server_info(info, model, steps, "draft")
        _code, listening = local_run(["ss", "-H", "-ltn", "sport = :30019"])
        if not listening.strip():
            raise SystemExit(f"draft {tag} is not listening on the RPC port")
        target = start_target(model, steps, tag)
        current_pair["target"] = target
        wait_remote_health(target["pid"], target["logdir"], tag)
        info = fetch_server_info(30000, remote=True)
        (RAW / f"server-info-target-{tag}.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        expect_server_info(info, model, steps, "target")
        batches = capture_batches(target["logdir"])
        record = {"tag": tag, "batches": batches, "ok": 1 in batches and 4 in batches}
        CAPTURES.append(record)
        (RAW / f"capture-{tag}.txt").write_text(
            " ".join(str(value) for value in batches) + "\n", encoding="utf-8"
        )
        if not record["ok"]:
            raise SystemExit(f"capture missing bs 1 or 4 for {tag}: {batches}")
        log(f"capture {tag} {batches}")
    except Exception:
        stop_pair(current_pair)
        raise
    return current_pair


def session_pids(sid: str, remote: bool) -> list[tuple[str, str]]:
    if remote:
        assert link is not None
        text = link.ok(f"ps -eo pid=,sid=,stat= | awk -v sid={sid} '$2==sid {{print $1, $3}}'")
    else:
        _code, text = local_run(["ps", "-eo", "pid=,sid=,stat="])
        rows = []
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit() and parts[1] == sid:
                rows.append(f"{parts[0]} {parts[2]}")
        text = "\n".join(rows)
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((parts[0], parts[1]))
    return rows


def signal_session(identity: dict, remote: bool, sig: str) -> None:
    keys = ("pid", "nspid", "container_nspid", "sid", "start_ticks", "uid", "boot_id")
    again = read_identity(identity["pid"], remote)
    if again is None:
        return
    if any(again.get(key) != identity.get(key) for key in keys):
        raise SystemExit("refusing to signal; identity changed")
    for member, stat in session_pids(again["sid"], remote):
        if stat.startswith("Z"):
            continue
        fields = read_identity(member, remote)
        if fields is None:
            continue
        if fields.get("boot_id") != again["boot_id"] or fields.get("sid") != again["sid"]:
            continue
        nspid = fields.get("container_nspid", "")
        if nspid.isdigit() and nspid != "1":
            if remote:
                assert link is not None
                link.run(f"docker exec {TARGET_CONTAINER} kill -{sig} {nspid} || true")
            else:
                local_run(["docker", "exec", DRAFT_CONTAINER, "kill", f"-{sig}", nspid])


def stop_draft(draft: dict) -> None:
    log(f"stopping draft {draft['logdir'].name}")
    if alive(draft["pid"], remote=False):
        signal_session(draft["identity"], remote=False, sig="TERM")
        time.sleep(15)
        if alive(draft["pid"], remote=False):
            signal_session(draft["identity"], remote=False, sig="KILL")
            time.sleep(2)
    deadline = time.time() + 180
    listening = "busy"
    while time.time() < deadline:
        _code, text = local_run(["ss", "-H", "-ltn", "sport = :30001"])
        _code2, rpc = local_run(["ss", "-H", "-ltn", "sport = :30019"])
        listening = (text + rpc).strip()
        if not listening:
            break
        time.sleep(5)
    (draft["logdir"] / "port-after.txt").write_text(listening + "\n", encoding="utf-8")
    _code, gpu = local_run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    (draft["logdir"] / "gpu-after.txt").write_text(gpu, encoding="utf-8")
    if listening:
        raise SystemExit("draft ports still listening")
    if gpu.strip():
        raise SystemExit("draft GPU still busy")


def stop_target(target: dict, tag: str) -> None:
    assert link is not None
    log(f"stopping target {tag}")
    if alive(target["pid"], remote=True):
        signal_session(target["identity"], remote=True, sig="TERM")
        time.sleep(15)
        if alive(target["pid"], remote=True):
            signal_session(target["identity"], remote=True, sig="KILL")
            time.sleep(2)
    deadline = time.time() + 180
    port = "listening"
    while time.time() < deadline:
        port = link.ok("ss -H -ltn 'sport = :30000' || true")
        if not port.strip():
            break
        time.sleep(5)
    chips = link.ok("npu-smi info -t proc-mem -i 1 -c 0; echo '---'; npu-smi info -t proc-mem -i 1 -c 1")
    pull_tree(target["logdir"], RAW / f"target-{tag}")
    (RAW / f"target-{tag}" / "port-after.txt").write_text(port, encoding="utf-8")
    (RAW / f"target-{tag}" / "npu-after.txt").write_text(chips, encoding="utf-8")
    if port.strip():
        raise SystemExit("port 30000 still listening")


def stop_pair(pair: dict | None) -> None:
    global current_pair
    if pair is None:
        return
    errors = []
    if pair.get("target") is not None:
        try:
            stop_target(pair["target"], pair["tag"])
        except Exception as exc:  # noqa: BLE001
            errors.append(redact(str(exc)))
    if pair.get("draft") is not None:
        try:
            stop_draft(pair["draft"])
        except Exception as exc:  # noqa: BLE001
            errors.append(redact(str(exc)))
    current_pair = None
    if errors:
        raise SystemExit("stop failed: " + " | ".join(errors))
    log(f"stopped {pair['tag']}")


def pull_tree(remote_dir: str, destination: Path) -> None:
    assert link is not None
    host_dir = f"/tmp/sr-e2e-2026-11-30-a-out-{destination.name}"
    stage = Path(f"/tmp/sr-pull-{destination.name}")
    if stage.exists():
        shutil.rmtree(stage)
    link.ok(f"rm -rf {host_dir}")
    link.ok(f"docker cp {TARGET_CONTAINER}:{remote_dir} {host_dir}", timeout=1800)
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
    code, text = link.run(f"docker exec {TARGET_CONTAINER} stat -c %s {logdir}/stdout.log")
    if code != 0:
        return -1
    for line in reversed(text.splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    return -1


def flush_report(logdir: str, start: int) -> str:
    assert link is not None
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
from pathlib import Path
data = Path("{logdir}/stdout.log").read_bytes()[{start}:]
text = data.decode("utf-8", "replace")
print("flush_success", text.count("Cache flushed successfully"))
print("flush_http_200", text.count('POST /flush_cache HTTP/1.1" 200'))
PY
"""
    return link.ok(script, timeout=180)


def run_trial(pair: dict, trial: dict) -> dict:
    assert link is not None
    outdir = f"{TMP}/{trial['id']}"
    logdir = pair["target"]["logdir"]
    log(f"start {trial['id']} {trial['dataset']} c{trial['concurrency']} steps {pair['steps']}")
    link.ok(f"docker exec {TARGET_CONTAINER} mkdir -p {outdir}")
    start = log_size(logdir)
    script = (
        "set +e\n"
        f"docker exec {TARGET_CONTAINER} bash -lc "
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
        if not alive(pair["target"]["pid"], remote=True) or not alive(pair["draft"]["pid"], remote=False):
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
    parsed = parse_trial(local, trial, pair, client_exit)
    log(
        f"{trial['id']} exit {parsed['client_exit']} {parsed.get('n_ok')}/{parsed.get('n_total')} "
        f"wall {parsed.get('wall_s')} tok/s {parsed.get('tok_s')}"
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


def parse_trial(local: Path, trial: dict, pair: dict, client_exit: int) -> dict:
    model = pair["model"]
    manifests = list(local.glob("*.run.json"))
    stdout_path = local / "client.stdout"
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    row = {
        "id": trial["id"],
        "phase": trial["phase"],
        "dataset": trial["dataset"],
        "concurrency": trial["concurrency"],
        "steps": pair["steps"],
        "model": model["name"],
        "label": model["label"],
        "tp": model["tp"],
        "cards": model["cards"],
        "client_exit": client_exit,
        "tag": pair["tag"],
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
        row["problems"] = ["manifest"]
        row["ok"] = False
        return row
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    summary = manifest.get("summary") or {}
    server = ((manifest.get("server") or {}).get("settings") or {})
    row.update({
        "n_ok": summary.get("n_ok"),
        "n_total": summary.get("n_total"),
        "tokens": summary.get("total_tokens"),
        "tok_s": summary.get("output_tok_s"),
        "loaded_items": manifest.get("loaded_items"),
        "algorithm": server.get("speculative_algorithm"),
        "model_path": server.get("model_path"),
        "info_steps": server.get("speculative_num_steps"),
        "info_topk": server.get("speculative_eagle_topk"),
        "info_draft_tokens": server.get("speculative_num_draft_tokens"),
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
    if row.get("algorithm") != "STANDALONE_REMOTE":
        problems.append("algorithm")
    if int(row.get("info_steps") or 0) != pair["steps"]:
        problems.append("steps")
    if int(row.get("info_topk") or 0) != 1:
        problems.append("topk")
    if int(row.get("info_draft_tokens") or 0) != pair["steps"] + 1:
        problems.append("draft_tokens")
    if str(row.get("model_path")) != model["target"]:
        problems.append("model")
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
        rounding = abs(float(tok_s)) * 0.0005 / max(float(wall_s), 1e-6)
        if abs(float(tokens) / float(wall_s) - float(tok_s)) > max(0.05, rounding):
            problems.append("throughput")
    row["problems"] = problems
    row["ok"] = not problems
    return row


def choose_winners(rows: list[dict]) -> dict[tuple[str, int], int]:
    winners = {}
    lines = []
    for model in MODELS:
        for concurrency in (1, 4):
            found = [
                row for row in rows
                if row.get("phase") == "tune" and row.get("model") == model["name"]
                and row.get("concurrency") == concurrency and row.get("ok")
            ]
            if len(found) != 3:
                raise SystemExit(f"tune incomplete for {model['name']} c{concurrency}")
            best = sorted(found, key=lambda row: (-float(row["tok_s"]), int(row["steps"])))[0]
            winners[(model["name"], concurrency)] = int(best["steps"])
            detail = ", ".join(
                f"steps {row['steps']} {float(row['tok_s']):.3f}" for row in sorted(found, key=lambda row: row["steps"])
            )
            lines.append(f"{model['label']} concurrency {concurrency}: {detail}; winner {best['steps']}")
    (RAW / "winners.json").write_text(
        json.dumps({f"{name}-c{concurrency}": steps for (name, concurrency), steps in winners.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    (RAW / "winners.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("winners " + "; ".join(lines))
    return winners


def write_results(rows: list[dict], stopped: str) -> None:
    global results_written
    if results_written:
        return
    results_written = True
    summary = {
        "run_id": "2026-11-30-a",
        "stopped": stopped,
        "winners": {f"{name}-c{concurrency}": steps for (name, concurrency), steps in WINNERS.items()},
        "captures": CAPTURES,
        "trials": rows,
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    passed = stopped == "" and len(rows) == 42 and all(row.get("ok") for row in rows) and all(
        item.get("ok") for item in CAPTURES
    )
    checks = {
        "run_id": "2026-11-30-a",
        "passed": passed,
        "stopped": stopped,
        "captures": CAPTURES,
        "trials": [
            {
                "id": row.get("id"),
                "ok": row.get("ok"),
                "problems": row.get("problems", []),
                "phase": row.get("phase"),
                "steps": row.get("steps"),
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
    if passed:
        lines.append("42 格都跑完。每格成功数等于该格条数，Algorithm 为 STANDALONE_REMOTE，topk 为 1，draft tokens 为 steps+1。预热后的 flush 有 HTTP 200 和 Cache flushed successfully。吞吐是总输出 token 除以正式 wall。")
    else:
        lines.append(f"未完成。{stopped_line or '有格未通过'}。已跑各格的数字如下。")
    if (RAW / "winners.txt").is_file():
        lines.append("")
        lines.append("混合集优胜：")
        lines.append("")
        for line in (RAW / "winners.txt").read_text(encoding="utf-8").splitlines():
            lines.append(f"- {line}")
    lines.append("")
    lines.append("| 试验 | 模型 | 阶段 | steps | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | flush |")
    lines.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---|")
    for row in rows:
        lines.append(
            "| {id} | {label} | {phase} | {steps} | {dataset} | {concurrency} | {ok}/{total} | {tokens} | {wall} | {rate} | {flush} |".format(
                id=row.get("id"),
                label=row.get("label"),
                phase=row.get("phase"),
                steps=row.get("steps"),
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
    lines.append("清理和隧道核对见各 `raw/target-*/`、`raw/draft-*/` 与 `raw/sync/tunnels-after.txt`。")
    lines.append("")
    run_md = (RUN / "run.md").read_text(encoding="utf-8")
    marker = "\n## 结果\n"
    if marker not in run_md:
        raise SystemExit("run.md has no result section")
    (RUN / "run.md").write_text(run_md.split(marker, 1)[0] + "\n" + "\n".join(lines), encoding="utf-8")
    index = INDEX.read_text(encoding="utf-8")
    result = "42 格都跑完" if passed else (stopped_line or "有格未通过")
    result = result.replace("|", "/")[:180]
    suffix = "| [记录](2026-11-30-a/run.md) |"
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
        if current_pair is not None:
            stop_pair(current_pair)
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
    global link, WINNERS
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    RAW.mkdir(parents=True, exist_ok=True)
    password, jump, target = lab_secrets()
    SECRETS.extend([password, jump, target, jump.split("@", 1)[1], target.split("@", 1)[1]])
    link = Link(jump, target)
    stopped = ""
    before = ""
    try:
        link.open_master(password)
        link.probe_decoder()
        manifest = local_manifest()
        write_manifest(manifest)
        local_precheck("initial")
        remote_precheck("initial")
        check_shared()
        sync_package()
        data_identity()
        stage_tools()
        check_remote_tools(manifest)
        before = tunnel_fingerprint(remote=False) + "\n---\n" + tunnel_fingerprint(remote=True)
        (SYNC / "tunnels-before.txt").write_text(before, encoding="utf-8")
        pair = None
        for trial in schedule():
            check_local(manifest)
            model = model_by_name(trial["model"])
            if trial["phase"] == "official":
                if not WINNERS:
                    WINNERS = choose_winners(ROWS)
                steps = WINNERS[(model["name"], trial["concurrency"])]
            else:
                steps = int(trial["steps"])
            if pair is None or pair["model"]["name"] != model["name"] or pair["steps"] != steps:
                if pair is not None:
                    stop_pair(pair)
                    pair = None
                check_remote_tools(manifest)
                pair = start_pair(model, steps)
            parsed = run_trial(pair, trial)
            ROWS.append(parsed)
            with (RAW / "progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            if not parsed.get("ok"):
                stopped = f"停在 {trial['id']}"
                raise SystemExit(stopped)
        if pair is not None:
            stop_pair(pair)
        after = tunnel_fingerprint(remote=False) + "\n---\n" + tunnel_fingerprint(remote=True)
        (SYNC / "tunnels-after.txt").write_text(after, encoding="utf-8")
        if before != after:
            stopped = stopped or "隧道身份变化"
            log("tunnel identity changed")
    except (SystemExit, Exception) as exc:  # noqa: BLE001
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            raise
        stopped = stopped or redact(str(exc))
        log(stopped)
        if current_pair is not None:
            try:
                stop_pair(current_pair)
            except Exception as stop_exc:  # noqa: BLE001
                log(f"cleanup failed: {stop_exc}")
        try:
            after = tunnel_fingerprint(remote=False) + "\n---\n" + tunnel_fingerprint(remote=True)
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
