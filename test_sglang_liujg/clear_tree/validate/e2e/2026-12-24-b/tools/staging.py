"""Stage this run's fixed inputs and Target shared-file overlay."""
import hashlib
import json
import subprocess
from pathlib import Path

from staging_reuse import META, PKG, RAW, REPO, RUN, SYNC, base, fit_coverage, require
from staging_reuse import StagingDriver as ReuseStagingDriver
from supervisor_base import guard_output

# execute.py writes failure receipts itself, so reject redirected outputs
# before its CLI can enter the failure-writing path.
guard_output()

SHARED = (
    "python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py",
    "python/sglang/srt/speculative/standalone_remote/verifier/sr_target_tree_fia.py",
)

# Runs only inside the Target container. The expected and previous digests
# come from outside the operation, so neither an incomplete backup nor a
# third-party change can be mistaken for our installed revision.
SHARED_TOOL = r'''
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

operation, root, work, paths, *args = sys.argv[1:]
root, work, paths = Path(root), Path(work), json.loads(paths)

def receipt(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or path.resolve() != path:
        raise RuntimeError(f'not a regular file at its expected path: {path}')
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                uid=s.st_uid, gid=s.st_gid, mode=stat.S_IMODE(s.st_mode),
                mtime_ns=s.st_mtime_ns)

def replace(dest, source, metadata):
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.ct-e-', delete=False) as f:
        path = Path(f.name)
    try:
        shutil.copyfile(source, path)
        os.chown(path, metadata['uid'], metadata['gid'])
        path.chmod(metadata['mode'])
        os.utime(path, ns=(metadata['mtime_ns'], metadata['mtime_ns']))
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)

current = {p: receipt(root / p) for p in paths}
if operation == 'backup':
    for p in paths:
        backup = work / ('before-' + Path(p).name)
        with backup.open('xb') as f:
            f.write((root / p).read_bytes())
        if receipt(backup)['sha256'] != current[p]['sha256']:
            raise RuntimeError(f'backup digest mismatch: {p}')
elif operation in ('install', 'restore'):
    before, expected = map(json.loads, args)
    for p in paths:
        name = Path(p).name
        backup = work / ('before-' + name)
        if receipt(backup)['sha256'] != before[p]['sha256']:
            raise RuntimeError(f'backup digest changed: {p}')
        if operation == 'install':
            if receipt(work / name)['sha256'] != expected[p] or current[p] != before[p]:
                raise RuntimeError(f'staged or previously backed up file changed: {p}')
        elif current[p] not in (before[p], dict(before[p], sha256=expected[p])):
            raise RuntimeError(f'unknown live file; refusing to restore: {p}')
    for p in paths:
        name = Path(p).name
        desired = expected[p] if operation == 'install' else before[p]['sha256']
        if current[p]['sha256'] != desired:
            replace(root / p, work / (name if operation == 'install' else 'before-' + name), before[p])
        current[p] = receipt(root / p)
        if current[p] != dict(before[p], sha256=desired):
            raise RuntimeError(f'installed or restored bytes/metadata differ: {p}')
elif operation != 'inventory':
    raise ValueError(operation)
print(json.dumps(current, sort_keys=True))
'''

IMPORT_CHECK = r'''
import hashlib
import importlib
import json
from pathlib import Path
import sys

root, paths = Path(sys.argv[1]), json.loads(sys.argv[2])
files = {}
for rel, sha in paths.items():
    name = '.'.join(Path(rel).with_suffix('').parts[1:])
    loaded = Path(importlib.import_module(name).__file__).resolve()
    if loaded != root / rel or hashlib.sha256(loaded.read_bytes()).hexdigest() != sha:
        raise RuntimeError(f'wrong runtime module for {name}: {loaded}')
    files[rel] = str(loaded)
import torch
import torch_npu
print('CT_IMPORT_EVIDENCE=' + json.dumps(dict(files=files, torch=torch.__version__,
    torch_npu=torch_npu.__version__), sort_keys=True))
'''


# ClearTree staging installs only its own package, SHARED and HOOKS. OPT-Tree also
# runs from these; they are compared with this checkout and never written.
OPT_GATE = (
    "python/sglang/srt/speculative/opt_tree_remote/",
    "python/sglang/srt/speculative/standalone_remote/",
    "python/sglang/srt/server_args.py",
    "python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py",
)
SRT = "python/sglang/srt"
TREE_TOOL = r'''
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
print(json.dumps({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted((root / sys.argv[2]).rglob('*.py')) if p.is_file()}))
'''

HOOKS = (
    "python/sglang/srt/managers/scheduler.py",
    "python/sglang/srt/speculative/spec_info.py",
)
# Lines the Target copies may lack. Any other difference stops the run.
HOOK_LINES = {
    "scheduler.py": {
        "        # Exception to the shared-hook list: module state set while checking",
        "        # server args stays in the launcher; a spawned scheduler re-applies it here.",
        "        self.spec_algorithm.prepare_scheduler_process(server_args)",
    },
    "spec_info.py": {
        "    def prepare_scheduler_process(self, server_args) -> None:",
        '        """Re-apply algorithm settings a spawned scheduler does not inherit.',
        "",
        "        Server-args checks run in the launcher process; module state they set",
        "        does not reach a spawned scheduler. Other algorithms need nothing here.",
        '        """',
        "        if not self.is_clear_tree_remote():",
        "            return",
        "        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (",
        "            install_process_settings,",
        "        )",
        "",
        "        install_process_settings(server_args)",
    },
}


def hook_delta_only(local, remote, allowed):
    """True when remote is local, or local only adds the scheduler hook."""
    import difflib
    remote_lines, local_lines = remote.splitlines(), local.splitlines()
    if remote_lines == local_lines:
        return True
    matcher = difflib.SequenceMatcher(a=remote_lines, b=local_lines)
    inserted = False
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "insert" or any(line not in allowed for line in local_lines[j1:j2]):
            return False
        inserted = True
    return inserted


class StagingDriver(ReuseStagingDriver):
    def _shared_operation(self, operation, *args, paths=SHARED):
        result = self.container("target", "python3", "-B", "-c", SHARED_TOOL, operation,
                                self.cfg["target"]["ROOT"], self.work, json.dumps(list(paths)),
                                *(json.dumps(arg) for arg in args))
        return json.loads(result.stdout)

    def gate_opt_tree(self, label, installed):
        """Stop when a file OPT-Tree runs from differs on the NPU. Other differences are recorded."""
        names = subprocess.check_output(["git", "ls-files", "--", f"{SRT}/*.py"], cwd=REPO, text=True).split()
        local = {rel: base.sha_bytes(REPO / rel) for rel in names}
        result = self.container("target", "python3", "-B", "-c", TREE_TOOL, self.cfg["target"]["ROOT"], SRT)
        remote = json.loads(result.stdout)
        pending = () if installed else (*SHARED, *HOOKS)
        differs = sorted(rel for rel in local if remote.get(rel) != local[rel]
                         and not rel.startswith(f"{PKG}/"))
        blocked = [rel for rel in differs if rel.startswith(OPT_GATE) and rel not in pending]
        base.write_json(SYNC / f"npu-tree-{label}.json", dict(
            compared=len(local), blocked=blocked, differs=differs,
            only_on_npu=sorted(rel for rel in remote if rel not in local)))
        require(not blocked, f"NPU files used by OPT-Tree differ from this checkout: {blocked[:5]}")

    def gate_hooks(self):
        import difflib
        root = self.cfg["target"]["ROOT"]
        report = {}
        for rel in HOOKS:
            local = (REPO / rel).read_text()
            remote = self.container("target", "cat", f"{root}/{rel}").stdout
            name = Path(rel).name
            ok = hook_delta_only(local, remote, HOOK_LINES[name])
            report[rel] = ok
            if not ok:
                diff = "".join(difflib.unified_diff(
                    remote.splitlines(keepends=True), local.splitlines(keepends=True),
                    fromfile=f"npu/{name}", tofile=f"local/{name}"))
                (SYNC / f"hook-diff-{name}.txt").write_text(diff)
        require(all(report.values()),
                "Target scheduler.py or spec_info.py differs beyond prepare_scheduler_process")
        base.write_json(SYNC / "hook-gate.json", report)

    def install_hooks(self):
        self.precheck("target", SYNC / "pre-hook-install-target.txt")
        before = self._shared_operation("backup", paths=HOOKS)
        expected = {}
        for rel in HOOKS:
            contents = (REPO / rel).read_bytes()
            name = Path(rel).name
            expected[rel] = hashlib.sha256(contents).hexdigest()
            (SYNC / name).write_bytes(contents)
            saved = SYNC / f"before-{name}"
            self.copyout("target", f"{self.work}/{saved.name}", SYNC)
            require(base.sha_bytes(saved) == before[rel]["sha256"], f"hook backup mismatch: {rel}")
        base.write_json(SYNC / "hook-before.json", dict(files=before, expected=expected))
        self.upload(*(SYNC / Path(rel).name for rel in HOOKS))
        current = self._shared_operation("install", before, expected, paths=HOOKS)
        require(all(current[rel]["sha256"] == expected[rel] for rel in HOOKS),
                "installed hook files do not match this workspace")
        draft_root = self.cfg["draft"]["ROOT"]
        for rel in HOOKS:
            require(self._digest("draft", f"{draft_root}/{rel}") == expected[rel],
                    f"Draft checkout does not match the installed hook file: {rel}")
        base.write_json(SYNC / "hook-installed.json", dict(files=current, expected=expected, matches=True))

    def _shared_spec(self):
        files = {p: subprocess.check_output(["git", "show", f"{META['commit']}:{p}"], cwd=REPO)
                 for p in SHARED}
        return files, {p: hashlib.sha256(contents).hexdigest() for p, contents in files.items()}

    def sync(self):
        self.gate_opt_tree("before-sync", installed=False)
        self.gate_hooks()
        super().sync()
        self.precheck("target", SYNC / "pre-shared-install-target.txt")
        before = self._shared_operation("backup")
        files, expected = self._shared_spec()
        for rel, contents in files.items():
            name = Path(rel).name
            saved = SYNC / f"before-{name}"
            self.copyout("target", f"{self.work}/{saved.name}", SYNC)
            require(base.sha_bytes(saved) == before[rel]["sha256"], f"Target backup copy mismatch: {rel}")
            (SYNC / name).write_bytes(contents)
        base.write_json(SYNC / "shared-target-before.json", dict(files=before, expected=expected))
        self.upload(*(SYNC / Path(p).name for p in SHARED))
        self.precheck("target", SYNC / "pre-shared-write-target.txt")
        current = self._shared_operation("install", before, expected)
        root = self.cfg["target"]["ROOT"]
        result = self.container("target", "env", f"PYTHONPATH={root}/python", "python3", "-B", "-c",
                                IMPORT_CHECK, root, json.dumps(expected), check=False)
        (SYNC / "shared-target-import.txt").write_text(result.stdout)
        evidence = [line.split("=", 1)[1] for line in result.stdout.splitlines()
                    if line.startswith("CT_IMPORT_EVIDENCE=")]
        require(result.returncode == 0 and len(evidence) == 1, "Target runtime import verification failed")
        base.write_json(SYNC / "shared-target-installed.json",
                        dict(files=current, expected=expected, imports=json.loads(evidence[0]), matches=True))
        self.install_hooks()

    def verify_synced(self):
        super().verify_synced()
        installed = json.loads((SYNC / "shared-target-installed.json").read_text())
        require(installed["matches"] and self._shared_operation("inventory") == installed["files"],
                "Target shared files no longer match the verified install")
        hooks = json.loads((SYNC / "hook-installed.json").read_text())
        require(hooks["matches"] and self._shared_operation("inventory", paths=HOOKS) == hooks["files"],
                "Target hook files no longer match the verified install")
        self.gate_opt_tree("live", installed=True)

    def restore_shared(self):
        path = SYNC / "shared-target-before.json"
        if not path.exists():
            return
        self.precheck("target", SYNC / "pre-shared-restore-target.txt")
        self.precheck("draft", SYNC / "final-precheck-draft.txt")
        receipt = json.loads(path.read_text())
        restored = self._shared_operation("restore", receipt["files"], receipt["expected"])
        require(restored == receipt["files"], "Target shared file restoration mismatch")
        base.write_json(SYNC / "shared-target-restored.json", dict(files=restored, matches=True))
        hook_path = SYNC / "hook-before.json"
        if hook_path.exists():
            hook = json.loads(hook_path.read_text())
            hook_restored = self._shared_operation("restore", hook["files"], hook["expected"], paths=HOOKS)
            require(hook_restored == hook["files"], "Target hook file restoration mismatch")
            base.write_json(SYNC / "hook-restored.json", dict(files=hook_restored, matches=True))
