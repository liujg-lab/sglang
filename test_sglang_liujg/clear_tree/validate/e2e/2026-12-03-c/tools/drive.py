#!/usr/bin/env python3
"""Drive the 2026-12-03-c STANDALONE_REMOTE EAGLE-2 sweep.

Formal HTTP requests are sent only inside the NPU container. This process
starts the local Draft, the NPU Target, and that remote client. Laboratory
credentials are read from AGENTS.md into memory and are not written to the
run directory.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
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
STAGE = "/mnt/user/liujg/e2e-2026-12-03-c"
TMP = "/tmp/e2e-2026-12-03-c"
SOCKET = Path("/tmp/sr-e2e-2026-12-03-c.sock")
INDEX = REPO / "test_sglang_liujg/clear_tree/validate/e2e/README.md"
NPU_ROOT = "/mnt/user/liujg/sglang"
PACKAGE = "python/sglang/srt/speculative/standalone_remote"
SHARED_FILES = (
    "python/sglang/srt/server_args.py",
    "python/sglang/srt/managers/scheduler.py",
    "python/sglang/srt/speculative/spec_info.py",
    "python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py",
)
HASH_FILES = (
    "meta.json",
    "tools/drive.py",
    "tools/argv_check.py",
    "tools/start-draft.sh",
    "tools/start-target.sh",
    "tools/npu_trial.sh",
    "tools/process_identity.py",
    "tools/package_manifest.py",
    "tools/accept_logs.py",
    "tools/eval_spectre_gsm8k_serving.py",
    "tools/eval_spectre_textbench_serving.py",
    "tools/eval_spectre_sr_tune_mix_serving.py",
    "tools/eval_spectre_rsteller.py",
    "tools/eval_spectre_rsteller_serving.py",
    "tools/eval_spectre_watercaption_serving.py",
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
IMAGE_DATASETS = (("rsteller", 100), ("watercaption", 100))
SOURCES = ("alpaca", "humaneval", "mtbench", "gsm8k")
BASE_D = 6
STAGE_D = (5, 7)
D_EXTEND = {7: 8, 5: 4}
# batch {1,2,4} x KV buckets {256,512,1024,2048,4096}; ntpb=1 is not bucketed.
WARMUP_TREE = 15
WARMUP_BAKED = 0
_GRID = {
    1: {"k": (16, 32, 64), "extend": {16: 8}, "topk": 8},
    4: {"k": (4, 8, 16), "extend": {16: 32, 4: 2}, "topk": 4},
}
GRIDS = {"vl": _GRID, "qwen3": _GRID, "qwen25": _GRID}
WALL_RE = re.compile(r"wall=([0-9]+(?:\.[0-9]+)?)s")
SUMMARY_RE = re.compile(r"summary items=(\d+)/(\d+)")
SOURCE_RE = re.compile(
    r"dataset=(\w+)\s+items=(\d+)/(\d+)\s+toks=([0-9.]+)\s+decode_tok/s=([0-9.]+|nan)"
)
WARMUP_RE = re.compile(
    r"Target verify graph warmup complete\. baked=(\d+) tree=(\d+)"
)
SECRETS: list[str] = []
current_pair: dict | None = None
link: "Link | None" = None
ROWS: list[dict] = []
CAPTURES: list[dict] = []
CHOICES: dict[tuple[str, int], dict] = {}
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


def package_listing(root: Path, relative: str) -> list[tuple[str, Path]]:
    base = root / relative
    found = []
    if not base.exists():
        return found
    if base.is_file():
        return [(relative, base)]
    for path in base.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        name = rel.name
        if "__pycache__" in rel.parts or name.endswith(".pyc") or name.endswith(".tmp"):
            continue
        if name == "clear_tree_fit.json":
            continue
        found.append((rel.as_posix(), path))
    found.sort(key=lambda item: item[0])
    return found


def local_package(relative: str = PACKAGE) -> dict[str, str]:
    return {rel: file_sha256(path) for rel, path in package_listing(REPO, relative)}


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
        ask = Path("/tmp/sr-e2e-2026-12-03-c-askpass")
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
        remote_path = f"/tmp/sr-e2e-2026-12-03-c-cmd-{self.seq}.sh"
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


def _cell(number: int, **fields) -> dict:
    row = {
        "id": f"{number:02d}",
        "dataset": "mix",
        "expected": 40,
        "phase": "stage1",
        "depth": BASE_D,
    }
    row.update(fields)
    return row


def schedule() -> list[dict]:
    """One concurrency finishes, including its official sets, before the next."""
    trials = []
    number = 1
    for model in MODELS:
        name = model["name"]
        official = DATASETS + (IMAGE_DATASETS if name == "vl" else ())
        for concurrency in (1, 4):
            grid = GRIDS[name][concurrency]
            topk = grid["topk"]
            for budget in grid["k"]:
                trials.append(_cell(
                    number, model=name, k=budget, depth=BASE_D, topk=topk,
                    concurrency=concurrency, phase="stage1",
                ))
                number += 1
            trials.append(_cell(
                number, model=name, k=None, depth=BASE_D, topk=topk,
                concurrency=concurrency, phase="boundary_k",
            ))
            number += 1
            for depth in STAGE_D:
                trials.append(_cell(
                    number, model=name, k=None, depth=depth, topk=topk,
                    concurrency=concurrency, phase="stage2",
                ))
                number += 1
            trials.append(_cell(
                number, model=name, k=None, depth=None, topk=topk,
                concurrency=concurrency, phase="boundary_d",
            ))
            number += 1
            for dataset, expected in official:
                trials.append(_cell(
                    number, model=name, k=None, depth=None, topk=topk,
                    concurrency=concurrency, phase="official",
                    dataset=dataset, expected=expected,
                ))
                number += 1
    if len(trials) != 70:
        raise SystemExit(f"schedule length {len(trials)}")
    if trials[0]["id"] != "01" or trials[3]["id"] != "04" or trials[13]["id"] != "14":
        raise SystemExit("schedule ids drifted")
    if trials[26]["id"] != "27" or trials[48]["id"] != "49" or trials[-1]["id"] != "70":
        raise SystemExit("schedule ids drifted")
    return trials


def model_by_name(name: str) -> dict:
    for model in MODELS:
        if model["name"] == name:
            return model
    raise SystemExit(f"unknown model {name}")


def read_identity(pid: str, remote: bool) -> dict[str, str] | None:
    if remote:
        assert link is not None
        code, text = link.run(f"python3 /tmp/sr-e2e-2026-12-03-c-process-identity.py {pid}")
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
        "nvidia-smi", "-i", "0", "--query-compute-apps=pid,process_name", "--format=csv,noheader",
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


def remote_package(relative: str) -> dict[str, str]:
    assert link is not None
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
import hashlib, os
root = "{NPU_ROOT}/{relative}"
base = "{NPU_ROOT}"
if not os.path.exists(root):
    raise SystemExit(0)
paths = [root] if os.path.isfile(root) else []
if not paths:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name != "__pycache__"]
        for name in sorted(filenames):
            if name.endswith(".pyc") or name.endswith(".tmp") or name == "clear_tree_fit.json":
                continue
            path = os.path.join(dirpath, name)
            if not os.path.islink(path):
                paths.append(path)
for path in paths:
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


def _backup_remote(relative: str, stamp: str) -> None:
    assert link is not None
    backup = SYNC / f"{stamp}-backup.tar"
    if backup.exists():
        return
    remote_tar = f"/tmp/sr-e2e-{stamp}-backup.tar"
    link.ok(
        f"docker exec {TARGET_CONTAINER} tar -C {NPU_ROOT} -cf {remote_tar} {relative}",
        timeout=300,
    )
    host_tar = f"/tmp/sr-e2e-{stamp}-backup.tar"
    link.ok(f"rm -f {host_tar} && docker cp {TARGET_CONTAINER}:{remote_tar} {host_tar}")
    scp_back(host_tar, backup)
    link.run(f"rm -f {host_tar}")


def _install_listing(relative: str, listing: list[tuple[str, Path]], stamp: str) -> None:
    assert link is not None
    tar_path = Path(f"/tmp/sr-e2e-{stamp}.tar")
    with tarfile.open(tar_path, "w") as archive:
        for rel, path in listing:
            archive.add(path, arcname=rel)
    link.ok(f"rm -f /tmp/sr-e2e-{stamp}.tar")
    scp(tar_path, f"/tmp/sr-e2e-{stamp}.tar")
    tar_path.unlink()
    if len(listing) == 1:
        owned = shlex.quote(f"{NPU_ROOT}/{listing[0][0]}")
        chown = f"chown 1008:1008 {owned}"
    else:
        chown = f"chown -R 1008:1008 {shlex.quote(NPU_ROOT + '/' + relative)}"
    link.ok(
        f"docker cp /tmp/sr-e2e-{stamp}.tar {TARGET_CONTAINER}:/tmp/sr-e2e-{stamp}.tar && "
        f"docker exec {TARGET_CONTAINER} tar -C {NPU_ROOT} -xf /tmp/sr-e2e-{stamp}.tar && "
        f"docker exec {TARGET_CONTAINER} {chown}"
    )


def sync_tree(relative: str, stamp: str, remove_extra: bool) -> None:
    assert link is not None
    local = local_package(relative)
    remote = remote_package(relative)
    (SYNC / f"{stamp}-local.sha256").write_text(
        "".join(f"{digest}  {rel}\n" for rel, digest in sorted(local.items())),
        encoding="utf-8",
    )
    (SYNC / f"{stamp}-remote-before.sha256").write_text(
        "".join(f"{remote[rel]}  {rel}\n" for rel in sorted(remote)),
        encoding="utf-8",
    )
    if local == remote:
        log(f"{stamp} matches ({len(local)} files)")
        return
    log(f"{stamp} differs; backing up and syncing")
    if remote:
        _backup_remote(relative, stamp)
    _install_listing(relative, package_listing(REPO, relative), stamp)
    remote = remote_package(relative)
    changed = [rel for rel in local if remote.get(rel) != local[rel]]
    extra = sorted(set(remote) - set(local))
    if changed:
        raise SystemExit(f"{stamp} still differs: {changed[:8]}")
    if extra and remove_extra:
        quoted = " ".join(shlex.quote(rel) for rel in extra)
        link.ok(
            f"docker exec {TARGET_CONTAINER} tar -C {NPU_ROOT} -cf /tmp/sr-e2e-{stamp}-extra.tar {quoted}",
            timeout=300,
        )
        extra_tar = SYNC / f"{stamp}-extra.tar"
        link.ok(
            f"rm -f /tmp/sr-e2e-{stamp}-extra.tar && "
            f"docker cp {TARGET_CONTAINER}:/tmp/sr-e2e-{stamp}-extra.tar /tmp/sr-e2e-{stamp}-extra.tar"
        )
        if not extra_tar.exists():
            scp_back(f"/tmp/sr-e2e-{stamp}-extra.tar", extra_tar)
        remove = " ".join(shlex.quote(f"{NPU_ROOT}/{rel}") for rel in extra)
        link.ok(f"docker exec {TARGET_CONTAINER} rm -f {remove}")
        (SYNC / f"{stamp}-extra.txt").write_text("\n".join(extra) + "\n", encoding="utf-8")
    elif extra:
        (SYNC / f"{stamp}-extra.txt").write_text("\n".join(extra) + "\n", encoding="utf-8")
        log(f"{stamp} left {len(extra)} extra remote files in place")
    remote = remote_package(relative)
    if remove_extra and remote != local:
        raise SystemExit(f"{stamp} hash mismatch after sync")
    if any(remote.get(rel) != digest for rel, digest in local.items()):
        raise SystemExit(f"{stamp} local files missing after sync")
    log(f"{stamp} synced")


def sync_code() -> None:
    sync_tree(PACKAGE, "standalone-remote", remove_extra=True)
    local = {rel: file_sha256(REPO / rel) for rel in SHARED_FILES}
    remote = remote_hashes(list(SHARED_FILES))
    lines = []
    mismatch = []
    for rel in SHARED_FILES:
        lines.append(f"local  {local[rel]}  {rel}")
        lines.append(f"remote {remote.get(rel, 'ABSENT')}  {rel}")
        if remote.get(rel) != local[rel]:
            mismatch.append(rel)
    (SYNC / "shared-files.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mismatch:
        raise SystemExit(f"shared files differ: {mismatch}")
    log("shared files match")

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
    record_mix_overlap(mix_hash)
    image_paths = (
        "/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json",
        "/mnt/user/liujg/Downloads/test_WaterCaption/json/test/test_WaterCaption_ar_qwen3-vl-32B.json",
    )
    listed = " ".join(shlex.quote(path) for path in image_paths)
    image = link.ok(f"docker exec {TARGET_CONTAINER} sha256sum {listed}")
    (SYNC / "image-data.sha256").write_text(image, encoding="utf-8")
    if image.count("\n") < 2 or "No such" in image:
        raise SystemExit(f"image data missing\n{image}")
    link.ok(
        f"docker exec {TARGET_CONTAINER} python3 -c 'import aiohttp; print(aiohttp.__version__)'"
    )
    log("data identity matches")


def record_mix_overlap(mix_hash: str) -> None:
    mix_ids = []
    for line in MIX_LOCAL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("dataset") == "mtbench":
            mix_ids.append(str(row.get("sample_id")))
    formal = []
    question = Path("/home_18T/liujg/alpaca_and_MT_bench_and_humaneval/mt_bench/question.jsonl")
    for line in question.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        formal.append(str(json.loads(line).get("question_id")))
        if len(formal) >= 80:
            break
    overlap = [item for item in mix_ids if item in set(formal)]
    text = (
        f"mix_sha256 {mix_hash}\n"
        f"mix_mtbench {len(mix_ids)}\n"
        f"formal_mtbench {len(formal)}\n"
        f"overlap {len(overlap)}\n"
        + "\n".join(overlap)
        + "\n"
    )
    (SYNC / "mix-overlap.txt").write_text(text, encoding="utf-8")
    log(f"mix mtbench overlap {len(overlap)} of {len(mix_ids)}")


def stage_tools() -> None:
    assert link is not None
    tar_path = Path("/tmp/sr-e2e-2026-12-03-c-tools.tar")
    with tarfile.open(tar_path, "w") as archive:
        for relative in REMOTE_FILES:
            archive.add(RUN / relative, arcname=relative)
    link.ok("rm -rf /tmp/sr-e2e-2026-12-03-c-upload && mkdir -p /tmp/sr-e2e-2026-12-03-c-upload")
    scp(tar_path, "/tmp/sr-e2e-2026-12-03-c-tools.tar")
    tar_path.unlink()
    link.ok(
        "rm -rf /tmp/sr-e2e-2026-12-03-c-upload/tools && "
        "tar -C /tmp/sr-e2e-2026-12-03-c-upload -xf /tmp/sr-e2e-2026-12-03-c-tools.tar && "
        f"docker exec {TARGET_CONTAINER} rm -rf {STAGE}/tools && "
        f"docker exec {TARGET_CONTAINER} mkdir -p {STAGE} && "
        f"docker cp /tmp/sr-e2e-2026-12-03-c-upload/tools {TARGET_CONTAINER}:{STAGE}/tools && "
        "cp /tmp/sr-e2e-2026-12-03-c-upload/tools/process_identity.py "
        "/tmp/sr-e2e-2026-12-03-c-process-identity.py"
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
    "cuda_graph_bs", "disable_cuda_graph", "mem_fraction_static",
    "standalone_remote_role",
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


def _graph_bs(info: dict) -> list[int]:
    raw = info.get("cuda_graph_bs")
    if isinstance(raw, str):
        raw = raw.strip("[]")
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        return [int(part) for part in parts]
    if isinstance(raw, list):
        return [int(part) for part in raw]
    return []


def expect_server_info(info: dict, model: dict, budget: int, depth: int, topk: int, role: str) -> None:
    problems = []
    draft_tokens = int(budget) + 1
    if info.get("speculative_algorithm") != "STANDALONE_REMOTE":
        problems.append("algorithm")
    if info.get("standalone_remote_role") != role:
        problems.append("role")
    if int(info.get("speculative_num_steps") or 0) != int(depth):
        problems.append("steps")
    if int(info.get("speculative_eagle_topk") or 0) != int(topk):
        problems.append("topk")
    if int(info.get("speculative_num_draft_tokens") or 0) != draft_tokens:
        problems.append("draft_tokens")
    if str(info.get("speculative_verify_mode") or "") != "greedy":
        problems.append("verify")
    if int(info.get("max_running_requests") or 0) != 4:
        problems.append("max_running")
    if info.get("disable_cuda_graph") not in (False, "False", None):
        problems.append("graph_disabled")
    if info.get("cuda_graph_bs") not in (None, "None") and _graph_bs(info) != [1, 2, 4]:
        problems.append("graph_bs")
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
        try:
            fraction = float(info.get("mem_fraction_static"))
        except (TypeError, ValueError):
            fraction = -1
        if abs(fraction - 0.8) > 0.001:
            problems.append("mem")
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
        raise SystemExit(
            f"{role} server_info {model['name']} K {budget} D {depth} topk {topk}: {problems} {info}"
        )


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


def start_draft(model: dict, budget: int, depth: int, topk: int, tag: str) -> dict:
    logdir = RUN / "raw" / f"draft-{tag}"
    if logdir.exists():
        raise SystemExit(f"draft log exists {logdir}")
    logdir.mkdir(parents=True)
    script = str(RUN / "tools/start-draft.sh")
    draft_tokens = int(budget) + 1
    inner = (
        f"mkdir -p {shlex.quote(str(logdir))} && nohup setsid bash {shlex.quote(script)} "
        f"{model['name']} {int(topk)} {int(depth)} {draft_tokens} {shlex.quote(str(logdir))} serve "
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
    log(f"draft {tag} pid {host_pid} K {budget} D {depth} topk {topk}")
    return {"pid": host_pid, "identity": identity, "logdir": logdir, "container_pid": container_pid}


HBM_LIMIT_MIB = 8192
HBM_PHYS = (2, 3)


def experiment_hbm(text: str) -> dict[int, int]:
    found: dict[int, int] = {}
    for line in text.splitlines():
        if "0000:" not in line or "/" not in line:
            continue
        parts = line.replace("|", " ").split()
        if len(parts) < 4 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        phy = int(parts[1])
        if phy not in HBM_PHYS:
            continue
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)", line)
        if pairs:
            found[phy] = int(pairs[-1][0])
    return found


def wait_experiment_hbm(tag: str) -> None:
    assert link is not None
    deadline = time.time() + 180
    last = ""
    usage: dict[int, int] = {}
    while True:
        last = link.ok("npu-smi info", timeout=60)
        usage = experiment_hbm(last)
        if all(phy in usage and usage[phy] < HBM_LIMIT_MIB for phy in HBM_PHYS):
            log(f"hbm idle {tag} phy2 {usage.get(2)} phy3 {usage.get(3)}")
            return
        if time.time() >= deadline:
            (RAW / f"hbm-{tag}.txt").write_text(last, encoding="utf-8")
            raise SystemExit(f"experiment HBM still high for {tag}: {usage}")
        time.sleep(10)


def start_target(model: dict, budget: int, depth: int, topk: int, tag: str) -> dict:
    assert link is not None
    wait_experiment_hbm(tag)
    logdir = f"{TMP}/target-{tag}"
    draft_tokens = int(budget) + 1
    link.ok(f"docker exec {TARGET_CONTAINER} rm -rf {logdir} && docker exec {TARGET_CONTAINER} mkdir -p {logdir}")
    launch = (
        f"docker exec {TARGET_CONTAINER} bash -lc "
        + shlex.quote(
            f"mkdir -p {logdir} && nohup setsid bash {STAGE}/tools/start-target.sh "
            f"{model['name']} {int(topk)} {int(depth)} {draft_tokens} {logdir} serve "
            f"> {logdir}/stdout.log 2>&1 < /dev/null & echo DETACHED"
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
    log(f"target {tag} pid {host_pid} K {budget} D {depth} topk {topk}")
    return {"pid": host_pid, "identity": identity, "logdir": logdir, "container_pid": container_pid}


def check_warmup(logdir: str, tag: str) -> None:
    assert link is not None
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
from pathlib import Path
text = Path("{logdir}/stdout.log").read_text(encoding="utf-8", errors="replace")
for line in text.splitlines():
    if "Target verify graph warmup" in line:
        print(line)
PY
"""
    text = link.ok(script, timeout=180)
    (RAW / f"warmup-{tag}.txt").write_text(text, encoding="utf-8")
    if "warmup skipped" in text:
        raise SystemExit(f"warmup skipped for {tag}")
    found = WARMUP_RE.findall(text)
    if not found:
        raise SystemExit(f"warmup complete line missing for {tag}")
    baked = {int(item[0]) for item in found}
    tree = {int(item[1]) for item in found}
    if baked != {WARMUP_BAKED} or tree != {WARMUP_TREE}:
        raise SystemExit(f"warmup count {found} for {tag}, expected baked {WARMUP_BAKED} tree {WARMUP_TREE}")
    log(f"warmup {tag} lines {len(found)} tree {WARMUP_TREE}")


def check_fixed_accept(logdir: str, tag: str) -> None:
    assert link is not None
    script = f"""
docker exec -i {TARGET_CONTAINER} python3 - << 'PY'
from pathlib import Path
text = Path("{logdir}/stdout.log").read_text(encoding="utf-8", errors="replace")
for line in text.splitlines():
    if "fixed accept" in line:
        print(line)
PY
"""
    text = link.ok(script, timeout=180)
    (RAW / f"fixed-accept-{tag}.txt").write_text(text, encoding="utf-8")
    if "requested=True" in text:
        raise SystemExit(f"fixed accept is on for {tag}")
    if "requested=False" not in text or "effective=False" not in text or "reason=env off" not in text:
        raise SystemExit(f"fixed accept off line missing for {tag}")
    log(f"fixed accept off {tag}")


def start_pair(model: dict, budget: int, depth: int, topk: int) -> dict:
    global pair_seq, current_pair
    budget, depth, topk = int(budget), int(depth), int(topk)
    total = topk + max(depth - 1, 0) * topk * topk
    if budget > total:
        raise SystemExit(f"K {budget} exceeds candidate count {total} at topk {topk} D {depth}")
    pair_seq += 1
    tag = f"{model['name']}-k{budget}-d{depth}-w{topk}-g{pair_seq:02d}"
    local_precheck(tag)
    remote_precheck(tag)
    draft = start_draft(model, budget, depth, topk, tag)
    current_pair = {
        "model": model,
        "k": budget,
        "depth": depth,
        "topk": topk,
        "tag": tag,
        "draft": draft,
        "target": None,
    }
    try:
        wait_local_health(draft["pid"], draft["logdir"] / "stdout.log", tag)
        info = fetch_server_info(30001, remote=False)
        (draft["logdir"] / "server_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        expect_server_info(info, model, budget, depth, topk, "draft")
        _code, listening = local_run(["ss", "-H", "-ltn", "sport = :30019"])
        if not listening.strip():
            raise SystemExit(f"draft {tag} is not listening on the RPC port")
        target = start_target(model, budget, depth, topk, tag)
        current_pair["target"] = target
        wait_remote_health(target["pid"], target["logdir"], tag)
        info = fetch_server_info(30000, remote=True)
        (RAW / f"server-info-target-{tag}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        expect_server_info(info, model, budget, depth, topk, "target")
        check_fixed_accept(target["logdir"], tag)
        check_warmup(target["logdir"], tag)
        batches = capture_batches(target["logdir"])
        record = {"tag": tag, "batches": batches, "ok": {1, 2, 4}.issubset(set(batches))}
        CAPTURES.append(record)
        (RAW / f"capture-{tag}.txt").write_text(" ".join(str(value) for value in batches) + "\n", encoding="utf-8")
        if not record["ok"]:
            raise SystemExit(f"capture missing bs 1, 2, or 4 for {tag}: {batches}")
        log(f"capture {tag} {batches}")
    except Exception:
        stop_pair(current_pair)
        raise
    return current_pair


def ensure_pair(model: dict, budget: int, depth: int, topk: int) -> dict:
    global current_pair
    budget, depth, topk = int(budget), int(depth), int(topk)
    pair = current_pair
    same = (
        pair is not None
        and pair["model"]["name"] == model["name"]
        and pair["k"] == budget
        and pair["depth"] == depth
        and pair["topk"] == topk
        and pair.get("target") is not None
    )
    if same:
        return pair
    if pair is not None:
        stop_pair(pair)
    return start_pair(model, budget, depth, topk)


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
    _code, gpu = local_run([
        "nvidia-smi", "-i", "0", "--query-compute-apps=pid,process_name", "--format=csv,noheader",
    ])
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
    wait_experiment_hbm(tag)


def stop_pair(pair: dict | None) -> None:
    global current_pair
    if pair is None:
        return
    errors = []
    if pair.get("target") is not None:
        try:
            stop_target(pair["target"], pair["tag"])
        except (Exception, SystemExit) as exc:
            errors.append(redact(str(exc)))
    if pair.get("draft") is not None:
        try:
            stop_draft(pair["draft"])
        except (Exception, SystemExit) as exc:
            errors.append(redact(str(exc)))
    current_pair = None
    if errors:
        raise SystemExit("stop failed: " + " | ".join(errors))
    log(f"stopped {pair['tag']}")


def pull_tree(remote_dir: str, destination: Path) -> None:
    assert link is not None
    host_dir = f"/tmp/sr-e2e-2026-12-03-c-out-{destination.name}"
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
print("shape_mismatch", text.count("spec_shape_mismatch"))
PY
"""
    return link.ok(script, timeout=180)


def run_trial(pair: dict, trial: dict) -> dict:
    assert link is not None
    outdir = f"{TMP}/{trial['id']}"
    logdir = pair["target"]["logdir"]
    log(
        f"start {trial['id']} {trial['dataset']} c{trial['concurrency']} "
        f"K {pair['k']} D {pair['depth']} topk {pair['topk']}"
    )
    link.ok(
        f"docker exec {TARGET_CONTAINER} rm -rf {outdir} && "
        f"docker exec {TARGET_CONTAINER} mkdir -p {outdir}"
    )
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
    manifests = sorted(local.glob("client.*.run.json"))
    stdout_path = local / "client.stdout"
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    row = {
        "id": trial["id"],
        "phase": trial["phase"],
        "dataset": trial["dataset"],
        "concurrency": trial["concurrency"],
        "k": pair["k"],
        "depth": pair["depth"],
        "topk": pair["topk"],
        "model": model["name"],
        "label": model["label"],
        "tp": model["tp"],
        "cards": model["cards"],
        "client_exit": client_exit,
        "tag": pair["tag"],
        "triggered": True,
    }
    match = SUMMARY_RE.findall(stdout)
    wall = WALL_RE.findall(stdout)
    if match:
        row["stdout_ok"], row["stdout_total"] = (int(match[-1][0]), int(match[-1][1]))
    if wall:
        row["wall_s"] = float(wall[-1])
    sources = {}
    for found in SOURCE_RE.finditer(stdout):
        name, _ok, _total, _toks, rate = found.groups()
        if name in SOURCES:
            sources[name] = float(rate)
    row["source_decode"] = sources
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
        "decode_tok_s": summary.get("decode_tok_s"),
        "loaded_items": manifest.get("loaded_items"),
        "algorithm": server.get("speculative_algorithm"),
        "model_path": server.get("model_path"),
        "info_steps": server.get("speculative_num_steps"),
        "info_topk": server.get("speculative_eagle_topk"),
        "info_draft_tokens": server.get("speculative_num_draft_tokens"),
        "info_verify": server.get("speculative_verify_mode"),
    })
    jsonl = sorted(local.glob("client.*.jsonl"))
    accept = 0.0
    accept_missing = False
    if len(jsonl) == 1:
        lines = [json.loads(line) for line in jsonl[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        ok_lines = [item for item in lines if not item.get("error")]
        row["jsonl_lines"] = len(lines)
        row["jsonl_ok"] = len(ok_lines)
        row["jsonl_tokens"] = sum(item.get("completion_tokens") or 0 for item in ok_lines)
        for item in ok_lines:
            value = item.get("spec_accept_token_num")
            if value is None:
                accept_missing = True
            else:
                accept += float(value)
    row["accept_tokens"] = accept
    flush = (local / "flush.txt").read_text(encoding="utf-8", errors="replace") if (local / "flush.txt").is_file() else ""
    row["flush_success"] = _flush_count(flush, "flush_success")
    row["flush_http_200"] = _flush_count(flush, "flush_http_200")
    row["shape_mismatch"] = _flush_count(flush, "shape_mismatch")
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
    if int(row.get("info_steps") or 0) != int(pair["depth"]):
        problems.append("steps")
    if int(row.get("info_topk") or 0) != int(pair["topk"]):
        problems.append("topk")
    if int(row.get("info_draft_tokens") or 0) != int(pair["k"]) + 1:
        problems.append("draft_tokens")
    if str(row.get("info_verify") or "") != "greedy":
        problems.append("verify")
    if str(row.get("model_path")) != model["target"]:
        problems.append("model")
    if row.get("flush_http_200", 0) < 1 or row.get("flush_success", 0) < 1:
        problems.append("flush")
    if row.get("shape_mismatch", 0) > 0:
        problems.append("shape")
    if accept_missing or accept <= 0:
        problems.append("accept")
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
    if trial["dataset"] == "mix":
        if set(sources) != set(SOURCES) or any(value != value for value in sources.values()):
            problems.append("sources")
    peers = [
        previous for previous in ROWS
        if previous.get("ok") and previous.get("tokens") is not None
        and previous.get("model") == model["name"] and previous.get("dataset") == trial["dataset"]
    ]
    if peers and tokens is not None:
        median = statistics.median(float(previous["tokens"]) for previous in peers)
        if median > 0:
            row["token_median"] = median
            row["token_drift_ratio"] = abs(float(tokens) - median) / median
    row["problems"] = problems
    row["ok"] = not problems
    return row


def _score_rows(rows: list[dict]) -> list[tuple[float, dict]]:
    best = {
        source: max(float(row["source_decode"][source]) for row in rows)
        for source in SOURCES
    }
    scored = []
    for row in rows:
        ratios = []
        for source in SOURCES:
            top = best[source]
            if top <= 0:
                raise SystemExit(f"nonpositive decode rate for {source}")
            ratios.append(float(row["source_decode"][source]) / top)
        score = math.prod(ratios) ** (1.0 / len(SOURCES))
        scored.append((score, row))
    return scored


def _pick(rows: list[dict], kind: str) -> tuple:
    scored = _score_rows(rows)
    top = max(score for score, _row in scored)
    tied = [item for item in scored if top == 0 or (top - item[0]) / top < 0.03]
    if kind == "k":
        tied.sort(key=lambda item: (int(item[1]["k"]), -item[0]))
    elif kind == "depth":
        tied.sort(key=lambda item: (int(item[1]["depth"]), -item[0]))
    else:
        raise SystemExit(f"unknown pick kind {kind}")
    per_source = {}
    for source in SOURCES:
        winner = max(rows, key=lambda row: float(row["source_decode"][source]))
        per_source[source] = {
            "id": winner["id"],
            "k": winner["k"],
            "depth": winner["depth"],
            "decode_tok_s": winner["source_decode"][source],
        }
    detail = [
        {
            "id": row["id"],
            "k": row["k"],
            "depth": row["depth"],
            "topk": row.get("topk"),
            "score": score,
            "wall_tok_s": row.get("tok_s"),
            "source_decode": row.get("source_decode"),
        }
        for score, row in sorted(scored, key=lambda item: item[1]["id"])
    ]
    return tied[0][0], tied[0][1], detail, per_source


def _tuned_rows(model: str, concurrency: int, phases: tuple[str, ...], budget: int | None = None) -> list[dict]:
    found = []
    for row in ROWS:
        if not row.get("ok") or not row.get("triggered", True):
            continue
        if row.get("model") != model or row.get("concurrency") != concurrency:
            continue
        if row.get("phase") not in phases or row.get("dataset") != "mix":
            continue
        if budget is not None and int(row.get("k")) != int(budget):
            continue
        found.append(row)
    return found


def remember(row: dict) -> None:
    ROWS.append(row)
    with (RAW / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_results(rows: list[dict], stopped: str) -> None:
    global results_written
    if results_written:
        return
    results_written = True
    if not CAPTURES:
        for path in sorted(RAW.glob("capture-*.txt")):
            batches = [int(part) for part in path.read_text(encoding="utf-8").split() if part.isdigit()]
            CAPTURES.append({
                "tag": path.stem.removeprefix("capture-"),
                "batches": batches,
                "ok": {1, 2, 4}.issubset(batches),
            })
    summary = {
        "run_id": "2026-12-03-c",
        "stopped": stopped,
        "choices": {f"{name}-c{concurrency}": value for (name, concurrency), value in CHOICES.items()},
        "captures": CAPTURES,
        "trials": rows,
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ran = [row for row in rows if row.get("triggered", True)]
    passed = stopped == "" and len(rows) == 70 and all(row.get("ok") for row in rows) and all(
        item.get("ok") for item in CAPTURES
    )
    checks = {
        "run_id": "2026-12-03-c",
        "passed": passed,
        "stopped": stopped,
        "captures": CAPTURES,
        "choices": summary["choices"],
        "trials": [
            {
                "id": row.get("id"),
                "ok": row.get("ok"),
                "triggered": row.get("triggered", True),
                "problems": row.get("problems", []),
                "phase": row.get("phase"),
                "k": row.get("k"),
                "depth": row.get("depth"),
                "topk": row.get("topk"),
                "dataset": row.get("dataset"),
                "concurrency": row.get("concurrency"),
                "n_ok": row.get("n_ok"),
                "n_total": row.get("n_total"),
                "tokens": row.get("tokens"),
                "wall_s": row.get("wall_s"),
                "tok_s": row.get("tok_s"),
                "accept_tokens": row.get("accept_tokens"),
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
            f"{len(ran)} 格有正式请求，其余边界格未触发。"
            "每格成功数等于该格条数。Algorithm 为 STANDALONE_REMOTE，验证是 greedy。"
            "FIXED_ACCEPT 为关。预热完成行是 baked=0 tree=15。"
            "预热后的 flush 有 HTTP 200 和 Cache flushed successfully。"
            "选格用四源 Decode tok/s 的等权几何平均，相差不足 3% 取较小的 K 和 D。"
            "wall 吞吐不参与选格。K=64 不再外扩，验证图宽度停在 65。"
        )
    else:
        lines.append(f"未完成。{stopped_line or '有格未通过'}。已跑各格的数字如下。")
    lines.append("输出 token 总数的格间偏离只记在各格的 token_drift_ratio，不作为停止条件。")
    if (RAW / "selection.json").is_file():
        lines.extend(["", "选格见 `raw/selection.json`。各来源自己的最优格只作描述。"])
    lines.extend([
        "",
        "| 试验 | 模型 | 阶段 | K | D | topk | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | Decode tok/s | 接受 token | flush |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in rows:
        if not row.get("triggered", True):
            lines.append(
                f"| {row.get('id')} | {row.get('label')} | {row.get('phase')} |  |  |  | mix | {row.get('concurrency')} | 未触发 |  |  |  |  |  |  |"
            )
            continue
        lines.append(
            "| {id} | {label} | {phase} | {k} | {depth} | {topk} | {dataset} | {concurrency} | {ok}/{total} | {tokens} | {wall} | {rate} | {decode} | {accept} | {flush} |".format(
                id=row.get("id"),
                label=row.get("label"),
                phase=row.get("phase"),
                k=row.get("k"),
                depth=row.get("depth"),
                topk=row.get("topk"),
                dataset=row.get("dataset"),
                concurrency=row.get("concurrency"),
                ok=row.get("n_ok"),
                total=row.get("n_total"),
                tokens=row.get("tokens"),
                wall=row.get("wall_s"),
                rate=None if row.get("tok_s") is None else round(float(row["tok_s"]), 3),
                decode=None if row.get("decode_tok_s") is None else round(float(row["decode_tok_s"]), 3),
                accept=None if row.get("accept_tokens") is None else round(float(row["accept_tokens"]), 1),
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
    result = "通过" if passed else (stopped_line or "有格未通过")
    result = result.replace("|", "/")[:180]
    suffix = "| [记录](2026-12-03-c/run.md) |"
    if index.count(suffix) != 1:
        raise SystemExit("index result cell not unique")
    head, tail = index.split(suffix, 1)
    mark = head.rfind("|")
    INDEX.write_text(head[:mark] + f"| {result} " + suffix + tail, encoding="utf-8")


def _done(trial_id: str) -> bool:
    return any(row.get("id") == trial_id for row in ROWS)


def _run_one(trial: dict, manifest: dict[str, str]) -> None:
    if _done(trial["id"]):
        log(f"skip {trial['id']}")
        return
    existing = RAW / trial["id"]
    if existing.exists() and any(existing.glob("client*.jsonl")):
        raise SystemExit(f"{trial['id']} already has client output")
    check_local(manifest)
    check_remote_tools(manifest)
    model = model_by_name(trial["model"])
    ensure_pair(model, int(trial["k"]), int(trial["depth"]), int(trial["topk"]))
    parsed = run_trial(current_pair, trial)
    remember(parsed)
    log(
        f"{trial['id']} exit {parsed['client_exit']} {parsed.get('n_ok')}/{parsed.get('n_total')} "
        f"wall {parsed.get('wall_s')} tok/s {parsed.get('tok_s')} problems {parsed.get('problems')}"
    )
    if not parsed.get("ok"):
        raise SystemExit(f"停在 {trial['id']}: {parsed.get('problems')}")


def _save_choice(model: str, concurrency: int, kind: str, chosen: dict, score: float, detail: list, per_source: dict) -> None:
    CHOICES[(model, concurrency)] = {
        "k": int(chosen["k"]),
        "depth": int(chosen["depth"]),
        "topk": int(chosen["topk"]),
        "score": score,
        "id": chosen["id"],
        "kind": kind,
    }
    payload = {}
    if (RAW / "selection.json").is_file():
        payload = json.loads((RAW / "selection.json").read_text(encoding="utf-8"))
    payload[f"{model}-c{concurrency}-{kind}"] = {
        "chosen": CHOICES[(model, concurrency)],
        "cells": detail,
        "per_source_best": per_source,
    }
    (RAW / "selection.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(
        f"choice {model} c{concurrency} {kind} K {chosen['k']} D {chosen['depth']} "
        f"score {score:.4f}"
    )


def _mark_idle(trial: dict, model: dict) -> None:
    if _done(trial["id"]):
        return
    remember({
        "id": trial["id"],
        "phase": trial["phase"],
        "dataset": "mix",
        "concurrency": trial["concurrency"],
        "model": model["name"],
        "label": model["label"],
        "topk": trial["topk"],
        "triggered": False,
        "ok": True,
        "problems": [],
    })
    log(f"{trial['id']} boundary not triggered")


def run_matrix(manifest: dict[str, str]) -> None:
    trials = schedule()
    for model in MODELS:
        name = model["name"]
        mine = [trial for trial in trials if trial["model"] == name]
        for concurrency in (1, 4):
            grid = GRIDS[name][concurrency]
            block = [trial for trial in mine if trial["concurrency"] == concurrency]
            for trial in block:
                if trial["phase"] == "stage1":
                    _run_one(trial, manifest)
            rows = _tuned_rows(name, concurrency, ("stage1",))
            if len(rows) != len(grid["k"]):
                raise SystemExit(f"stage1 incomplete {name} c{concurrency}: {len(rows)}")
            score, chosen, detail, per_source = _pick(rows, "k")
            _save_choice(name, concurrency, "stage1", chosen, score, detail, per_source)
            winner_k = int(chosen["k"])
            for trial in block:
                if trial["phase"] != "boundary_k":
                    continue
                if _done(trial["id"]):
                    continue
                extend = grid["extend"].get(winner_k)
                if extend is None:
                    _mark_idle(trial, model)
                    continue
                running = dict(trial)
                running["k"] = int(extend)
                running["depth"] = BASE_D
                _run_one(running, manifest)
            rows = _tuned_rows(name, concurrency, ("stage1", "boundary_k"))
            score, chosen, detail, per_source = _pick(rows, "k")
            _save_choice(name, concurrency, "k", chosen, score, detail, per_source)
            winner_k = int(chosen["k"])
            for trial in block:
                if trial["phase"] != "stage2":
                    continue
                running = dict(trial)
                running["k"] = winner_k
                _run_one(running, manifest)
            rows = _tuned_rows(name, concurrency, ("stage1", "boundary_k", "stage2"), winner_k)
            if len(rows) < 3:
                raise SystemExit(f"stage2 incomplete {name} c{concurrency}: {len(rows)}")
            score, chosen, detail, per_source = _pick(rows, "depth")
            _save_choice(name, concurrency, "stage2", chosen, score, detail, per_source)
            winner_d = int(chosen["depth"])
            for trial in block:
                if trial["phase"] != "boundary_d":
                    continue
                if _done(trial["id"]):
                    continue
                extend = D_EXTEND.get(winner_d)
                if extend is None:
                    _mark_idle(trial, model)
                    continue
                running = dict(trial)
                running["k"] = winner_k
                running["depth"] = int(extend)
                _run_one(running, manifest)
            rows = _tuned_rows(
                name, concurrency, ("stage1", "boundary_k", "stage2", "boundary_d"), winner_k,
            )
            score, chosen, detail, per_source = _pick(rows, "depth")
            _save_choice(name, concurrency, "final", chosen, score, detail, per_source)
            final = CHOICES[(name, concurrency)]
            for trial in block:
                if trial["phase"] != "official":
                    continue
                running = dict(trial)
                running["k"] = final["k"]
                running["depth"] = final["depth"]
                _run_one(running, manifest)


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


def load_progress() -> None:
    path = RAW / "progress.jsonl"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ROWS.append(json.loads(line))
    log(f"resumed {len(ROWS)} rows")


def main() -> int:
    global link, pair_seq
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    RAW.mkdir(parents=True, exist_ok=True)
    highest = 0
    for path in RAW.iterdir():
        for match in re.finditer(r"-g(\d+)", path.name):
            highest = max(highest, int(match.group(1)))
    pair_seq = highest
    load_progress()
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
        sync_code()
        data_identity()
        stage_tools()
        check_remote_tools(manifest)
        before = tunnel_fingerprint(remote=False) + "\n---\n" + tunnel_fingerprint(remote=True)
        (SYNC / "tunnels-before.txt").write_text(before, encoding="utf-8")
        run_matrix(manifest)
        if current_pair is not None:
            stop_pair(current_pair)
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
