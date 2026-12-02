"""Stage this run's fixed inputs and Target shared-file overlay.

Existing fit files stay in the package. This run records their digests and
does not move them.
"""
import hashlib
import json
import subprocess
from pathlib import Path

from staging_reuse import META, RAW, REPO, RUN, SYNC, base, require
from staging_reuse import StagingDriver as ReuseStagingDriver
from supervisor_base import guard_output

guard_output()

SHARED = (
    "python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py",
    "python/sglang/srt/speculative/standalone_remote/verifier/sr_target_tree_fia.py",
)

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


class StagingDriver(ReuseStagingDriver):
    def archive_prior_fits(self):
        """Record fit digests and leave the files where the servers read them."""
        root = SYNC / "fit-inventory"
        root.mkdir(parents=True)
        for role in base.ROLES:
            fits = self._fits(role)
            base.write_json(root / f"{role}.json", fits)
            lines = []
            for name in sorted(fits):
                record = fits[name]
                digest = record.get("sha256") if isinstance(record, dict) else None
                lines.append(f"{digest or 'ABSENT'}  {name}\n")
            if not lines:
                lines.append("ABSENT  clear_tree_fit.json\n")
            (root / f"{role}.sha256").write_text("".join(lines))

    def _approved_fits(self, fits):
        require(isinstance(fits, dict), "fit inventory is not an object")

    def _shared_operation(self, operation, *args):
        result = self.container("target", "python3", "-B", "-c", SHARED_TOOL, operation,
                                self.cfg["target"]["ROOT"], self.work, json.dumps(SHARED),
                                *(json.dumps(arg) for arg in args))
        return json.loads(result.stdout)

    def _shared_spec(self):
        files = {p: subprocess.check_output(["git", "show", f"{META['commit']}:{p}"], cwd=REPO)
                 for p in SHARED}
        return files, {p: hashlib.sha256(contents).hexdigest() for p, contents in files.items()}

    def sync(self):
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

    def verify_synced(self):
        super().verify_synced()
        installed = json.loads((SYNC / "shared-target-installed.json").read_text())
        require(installed["matches"] and self._shared_operation("inventory") == installed["files"],
                "Target shared files no longer match the verified install")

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
