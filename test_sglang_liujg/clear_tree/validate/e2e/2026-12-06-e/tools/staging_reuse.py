"""Stage the fixed ClearTree source and move any existing fits aside."""
import argparse
import hashlib
import io
import json
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path, PurePosixPath

from supervisor_base import (
    PKG, RAW, REPO, RUN, RUN_ID, SYNC, TOOLS, StagingDriver as SupervisorDriver,
    base, fit_coverage, guard_output, require,
)


class RunMetadata(Mapping):
    # Restore needs the saved backup receipt, not valid prelaunch inputs.
    @cached_property
    def data(self):
        data = json.loads((RUN / "meta.json").read_bytes())
        require(isinstance(data, dict) and data.get("run_id") == RUN_ID,
                f"meta.json must describe {RUN_ID}")
        return data

    def __getitem__(self, key):
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


META = RunMetadata()
PREFLIGHT = SYNC / "execution-script-hashes.txt"
SETUP_COMPLETE = SYNC / "setup-complete.txt"
DRAFT_HOST_TOOLS = ("precheck.sh", "process_identity.py")
DRAFT_STAGE = ("server.sh", "parse_argv.py")
TARGET_STAGE = (*DRAFT_STAGE, *DRAFT_HOST_TOOLS, "run-client.sh", "ar-server.sh", "data_identity.py")
CLIENT_STAGE = (
    "eval_spectre_gsm8k_serving.py",
    "eval_spectre_math500_serving.py",
    "eval_spectre_rsteller.py",
    "eval_spectre_rsteller_serving.py",
)
FIT_DATA = re.compile(r"clear_tree_fit.*\.json(?:\.tmp)?\Z")
CANONICAL_FITS = (
    "clear_tree_fit.json",
    "clear_tree_fit.rpd.json",
    "clear_tree_fit.bak.json",
    "clear_tree_fit.bak2.json",
    "clear_tree_fit.rpd.bak.json",
    "clear_tree_fit.rpd.bak2.json",
)
APPROVED_FIT_SHA = "48aec15af7968f7b1c8c28c0ae49d0c40d4f13170b75fe8b1d160c6778db90f5"
SOURCE_FIT = RUN.parent / "2026-12-05-b" / "raw" / "vl" / "clear_tree_fit.json"
ARCHIVE_FITS = r'''
set -euo pipefail
keep_name=$1
keep_sha=$2
src=$3
dest=$4
shift 4
mkdir -p -- "$dest"
shopt -s nullglob
moved=" "
kept=" "
for path in "$src"/clear_tree_fit*.json "$src"/clear_tree_fit*.json.tmp; do
  name=$(basename -- "$path")
  sha=$(sha256sum -- "$path" | awk '{print $1}')
  if [[ $keep_name != "-" && $name == $keep_name ]]; then
    [[ $sha == $keep_sha ]] || exit 3
    printf 'KEPT %s  %s\n' "$sha" "$name"
    kept="$kept$name "
    continue
  fi
  mv -- "$path" "$dest/$name"
  printf '%s  %s\n' "$sha" "$name"
  moved="$moved$name "
done
if [[ $keep_name != "-" && $kept != *" $keep_name "* ]]; then
  echo "approved fit was not present" >&2
  exit 3
fi
for name in "$@"; do
  case "$moved$kept" in
    *" $name "*) ;;
    *) printf 'ABSENT  %s\n' "$name" ;;
  esac
done
remaining=$(find "$src" -maxdepth 1 \( -name 'clear_tree_fit*.json' -o -name 'clear_tree_fit*.json.tmp' \) -printf '%f\n' | sort)
if [[ $keep_name == "-" ]]; then
  [[ -z $remaining ]]
else
  [[ $remaining == $keep_name ]]
fi
'''

__all__ = ["StagingDriver", "RUN", "RAW", "SYNC", "META", "REPO", "PKG",
           "base", "require", "fit_coverage"]

FIT_PATTERN = r"clear_tree_fit.*\.json(?:\.tmp)?\Z"
SOURCE_EXCLUDES = ("**/clear_tree_fit*.json", "**/clear_tree_fit*.json.tmp",
                   "**/__pycache__/**", "**/*.pyc", "**/*.tmp")
MANIFESTS = ("head", "draft", "staged", "npu")

# A stdlib-only helper runs identically in both containers. Source and fit
# inventories are disjoint; only source paths from the verified stage are written.
PACKAGE_TOOL = r'''
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

operation, root, fit_pattern, *args = sys.argv[1:]
root = Path(root)
fit_name = re.compile(fit_pattern).fullmatch


def fail(error):
    raise error


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inventory(directory, fits):
    if not directory.is_dir() or directory.is_symlink():
        raise RuntimeError(f'not a real package directory: {directory}')
    entries = {}
    for parent, dirs, files in os.walk(directory, onerror=fail):
        # Do not recurse into caches, symlinks, or anything named like a fit.
        names = dirs + files
        dirs[:] = [name for name in dirs if name != '__pycache__' and not fit_name(name)
                   and not name.endswith(('.pyc', '.tmp')) and not (Path(parent) / name).is_symlink()]
        for name in names:
            path = Path(parent) / name
            if fits != bool(fit_name(name)):
                continue
            if not fits and (name == '__pycache__' or name.endswith(('.pyc', '.tmp'))):
                continue
            info = path.lstat()
            if not fits and stat.S_ISDIR(info.st_mode):
                continue
            rel = path.relative_to(directory).as_posix()
            if fits:
                record = dict(inode=info.st_ino, device=info.st_dev, mode=info.st_mode,
                              uid=info.st_uid, gid=info.st_gid, size=info.st_size,
                              mtime_ns=info.st_mtime_ns)
                if stat.S_ISREG(info.st_mode):
                    record['sha256'] = digest(path)
                elif stat.S_ISLNK(info.st_mode):
                    record['link'] = os.readlink(path)
                else:
                    raise RuntimeError(f'unsupported fit entry: {path}')
                entries[rel] = record
            elif stat.S_ISREG(info.st_mode):
                entries[rel] = digest(path)
            else:
                raise RuntimeError(f'unsupported source entry: {path}')
    return entries


def manifest(entries):
    return ''.join(f'{entries[name]}  ./{name}\n' for name in sorted(entries))


if operation == 'fits':
    print(json.dumps(inventory(root, True), sort_keys=True))
elif operation == 'manifest':
    sys.stdout.write(manifest(inventory(root, False)))
elif operation == 'install':
    stage, expected, previous, fits = map(Path, args)
    source = inventory(stage, False)
    live = inventory(root, False)
    if manifest(source) != expected.read_text() or inventory(stage, True):
        raise RuntimeError('staged source does not match the fixed manifest or contains fits')
    if manifest(live) != previous.read_text() or inventory(root, True) != json.loads(fits.read_text()):
        raise RuntimeError('Target package changed since backup')
    # Do not silently delete unknown local files. The approved revision is an
    # in-place source update, not a cleanup of unexpected Target files.
    if extra := live.keys() - source.keys():
        raise RuntimeError(f'unexpected Target source files: {sorted(extra)}')
    for rel in source:
        dest = root / rel
        if dest.is_dir():
            raise RuntimeError(f'source file would overwrite a directory: {dest}')
        for parent in dest.parents:
            if parent == root:
                break
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise RuntimeError(f'invalid source parent: {parent}')
    for rel in sorted(source):
        src, dest = stage / rel, root / rel
        mode = stat.S_IMODE(src.stat().st_mode)
        if live.get(rel) == source[rel]:
            existing = dest.stat()
            if (existing.st_uid, existing.st_gid, stat.S_IMODE(existing.st_mode)) == (1008, 1008, mode):
                continue
        for parent in reversed(dest.parents):
            if parent != root and root in parent.parents and not parent.exists():
                parent.mkdir(mode=0o755)
                os.chown(parent, 1008, 1008)
        fd, temp = tempfile.mkstemp(prefix='.ct-source-', suffix='.tmp', dir=dest.parent)
        os.close(fd)
        try:
            shutil.copyfile(src, temp)
            os.chmod(temp, mode)
            os.chown(temp, 1008, 1008)
            os.replace(temp, dest)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    if inventory(root, False) != source or inventory(root, True) != json.loads(fits.read_text()):
        raise RuntimeError('installed source or preserved fit verification failed')
else:
    raise ValueError(operation)
'''


def checked_head():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    require(head == META["commit"], "local HEAD differs from the approved commit")


def _regular_file(path):
    require(path.resolve() == path and path.is_file(), f"not a regular file at its expected path: {path}")


def _package_sources():
    root = REPO / PKG
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or path.name.endswith((".pyc", ".tmp")) or FIT_DATA.fullmatch(path.name):
            continue
        found.append(path)
    require(found, "ClearTree package source is empty")
    return found


def _prelaunch_inputs():
    require(TOOLS.resolve() == TOOLS and TOOLS.is_dir(), "tools/ must be a real directory")
    tool_files = {path for path in TOOLS.iterdir()
                  if path.is_file() and not path.name.endswith(".pyc") and path.name != "__pycache__"}
    required = {*TARGET_STAGE, *CLIENT_STAGE, "execute.py", "drive_base.py", "staging.py",
                "staging_reuse.py", "supervisor_base.py", "accept.py", "accept_logs.py",
                "review.py", "seal.py"}
    require({TOOLS / name for name in required} <= tool_files, "missing required local tool files")
    paths = sorted({RUN / "meta.json", *tool_files, *_package_sources()})
    for path in paths:
        _regular_file(path)
        require(not any(ch in path.name for ch in "\r\n\\"), f"invalid prelaunch input name: {path}")
    return {path.relative_to(REPO).as_posix(): path for path in paths}


def freeze_prelaunch():
    """Explicit, one-time freeze after all local files and meta.json are final."""
    guard_output()
    require(not SETUP_COMPLETE.exists(), "cannot freeze after setup")
    require(not PREFLIGHT.exists() and not PREFLIGHT.is_symlink(), f"manifest already exists: {PREFLIGHT}")
    inputs = _prelaunch_inputs()
    checked_head()
    contents = "".join(f"{base.sha_bytes(path)}  {name}\n" for name, path in inputs.items()).encode("utf-8")
    SYNC.mkdir(parents=True, exist_ok=True)
    with PREFLIGHT.open("xb") as manifest:
        manifest.write(contents)
    return PREFLIGHT


def verify_prelaunch():
    """Check exact inventory and bytes, never create or rewrite the freeze."""
    guard_output()
    _regular_file(PREFLIGHT)
    frozen = PREFLIGHT.read_bytes()
    hashes = {}
    for line in frozen.decode("utf-8").splitlines(keepends=True):
        entry = re.fullmatch(r"([0-9a-f]{64})  ([^\r\n]+)\n", line)
        require(entry and entry[2] not in hashes, "malformed or duplicate prelaunch hash entry")
        hashes[entry[2]] = entry[1]
    inputs = _prelaunch_inputs()
    require(hashes.keys() == inputs.keys(), "prelaunch manifest does not cover the exact input set")
    for name, path in inputs.items():
        require(base.sha_bytes(path) == hashes[name], f"prelaunch file hash differs: {name}")
    checked_head()
    return {path: hashes[name] for name, path in inputs.items()}, hashlib.sha256(frozen).hexdigest()


def normalized_work(value):
    path = PurePosixPath(value)
    require(re.fullmatch(r"/[A-Za-z0-9_./-]+", value) and path.root == "/"
            and len(path.parts) >= 3 and str(path) == value and ".." not in path.parts,
            "CT_WORK must be a normalized absolute path below an existing directory")
    return value


def source_archive():
    script = REPO / ".cursor/skills/clear-tree-e2e-validation/scripts/package_manifest.py"
    require(script.is_file(), "package manifest helper is missing")
    with tempfile.TemporaryDirectory(prefix="ct-30b-src-") as temp:
        tar_path = Path(temp) / "clear_tree_remote.tar.gz"
        lines = subprocess.check_output(
            [sys.executable, "-B", str(script), "--root", str(REPO / PKG), "--tar", str(tar_path)],
            text=True,
        )
        archive = tar_path.read_bytes()
    require(lines.endswith("\n"), "package manifest is empty")
    for line in lines.splitlines():
        rel = line.split("  ./", 1)[1]
        require(not FIT_DATA.fullmatch(Path(rel).name), f"source archive contains fit data: {rel}")
    entries = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        for member in handle:
            name = member.name[2:] if member.name.startswith("./") else member.name
            rel = PurePosixPath(name)
            require(rel.parts and not rel.is_absolute() and ".." not in rel.parts
                    and not any(FIT_DATA.fullmatch(part) for part in rel.parts),
                    f"unexpected source archive member: {member.name}")
            if member.isdir():
                continue
            require(member.isfile() and name not in entries, f"invalid source archive member: {member.name}")
            with handle.extractfile(member) as stream:
                entries[name] = hashlib.sha256(stream.read()).hexdigest()
    require(entries, "approved source archive is empty")
    packed = "".join(f"{entries[path]}  ./{path}\n" for path in sorted(entries))
    require(packed == lines, "packed source bytes differ from the package manifest")
    return archive, packed


class StagingDriver(SupervisorDriver):
    def __init__(self):
        # The base initializer requires a jump host; this run must never open
        # a new connection. ProxyCommand=false fails closed if mux is lost.
        self.work = normalized_work(base.env("CT_WORK"))
        self.remote = base.env("CT_REMOTE")
        socket = Path(base.env("CT_SSH_SOCKET"))
        require(stat.S_ISSOCK(socket.stat().st_mode), "authenticated SSH control socket unavailable")
        self.ssh = ["-F", "/dev/null", "-o", f"ControlPath={socket}", "-o", "ControlMaster=no",
                    "-o", "BatchMode=yes", "-o", "ProxyCommand=false", "-o", "IdentityFile=none",
                    "-o", "IdentityAgent=none", "-o", "ServerAliveInterval=30",
                    "-o", "ServerAliveCountMax=20000"]
        self.shared = {key: base.env(f"CT_{key}") for key in ("RPC_PORT", "RPC_ADDR", "HTTP_ADDR")}
        self.cfg = {role: {key: base.env(f"CT_{role.upper()}_{key}") for key in
                           ("CONTAINER", "ROOT", "MODEL", "DEVICE", "HTTP_PORT", "TUNNEL")}
                    for role in base.ROLES}
        self.identity_path = {"draft": str(TOOLS / "process_identity.py"),
                              "target": f"{self.work}/process_identity.py"}
        self.precheck_path = {"draft": str(TOOLS / "precheck.sh"),
                              "target": f"{self.work}/precheck.sh"}

    def data_check(self, suffix=""):
        result = self.container("target", "python3", "-B", f"{self.work}/data_identity.py")
        (SYNC / f"data-identity{suffix}.json").write_text(result.stdout)
        observed = json.loads(result.stdout)
        local = {
            "gsm8k_test": Path("/home_18T/liujg/grade-school-math-master/grade_school_math/data/test.jsonl"),
            "gsm8k_train": Path("/home_18T/liujg/grade-school-math-master/grade_school_math/data/train.jsonl"),
            "math500_test": Path("/home_18T/liujg/Hugging_Face/AI-ModelScope/MATH-500/test.jsonl"),
        }
        require(set(observed) == set(local), "dataset identity is incomplete")
        compared = {}
        for name, path in local.items():
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            rows = sum(1 for line in data.splitlines() if line.strip())
            remote = observed[name]
            require(remote["sha256"] == digest and remote["rows"] == rows,
                    f"{name} on the Target does not match the local file")
            compared[name] = dict(sha256=digest, rows=rows)
        require(compared["gsm8k_test"]["rows"] > 500 and compared["math500_test"]["rows"] == 500,
                "GSM8K test is not longer than 500 rows, or MATH-500 is not 500 rows")
        base.write_json(SYNC / f"data-identity-local{suffix}.json", compared)
        return observed

    def _stage_tune_data(self):
        local_json = Path("/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/"
                          "test_RSTeller/json/test/test_RSTeller_tune_101_150.json")
        local_img = Path("/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/test_RSTeller")
        remote_json = "/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_tune_101_150.json"
        remote_img = "/mnt/user/liujg/Downloads/test_RSTeller"
        require(local_json.is_file(), "local tune slice is missing")
        rows = json.loads(local_json.read_text())
        require(isinstance(rows, list) and len(rows) == 50, "local tune slice is not 50 rows")
        self.run(["scp", *self.ssh, str(local_json), f"{self.remote}:{remote_json}"],
                 label="tune JSON copy", capture=False)
        missing = []
        for row in rows:
            rel = str(row["image"])
            require((local_img / rel).is_file(), f"local tune image missing: {rel}")
            probe = self.container("target", "test", "-f", f"{remote_img}/{rel}", check=False)
            if probe.returncode != 0:
                missing.append(rel)
        if missing:
            import tarfile
            import tempfile
            with tempfile.TemporaryDirectory(prefix="ct-tune-img-") as temp:
                archive = Path(temp) / "tune-images.tar"
                with tarfile.open(archive, "w") as handle:
                    for rel in missing:
                        handle.add(local_img / rel, arcname=rel)
                remote_tar = f"{self.work}/tune-images.tar"
                self.run(["scp", *self.ssh, str(archive), f"{self.remote}:{remote_tar}"],
                         label="tune image archive copy", capture=False)
                self.host("target", ["tar", "-xf", remote_tar, "-C", remote_img],
                          label="tune image extract")
                self.host("target", ["rm", "-f", remote_tar], label="tune image archive remove")

    def setup(self):
        hashes, frozen = verify_prelaunch()
        require(not SETUP_COMPLETE.exists() and not SETUP_COMPLETE.is_symlink(), "setup has already completed")
        self._check_fresh_work()
        self.initial_check("draft")
        self.host("target", ["mkdir", "-m", "700", self.work], label="Target staging directory")
        self.host("target", ["mkdir", f"{self.work}/client"], label="Target client staging directory")
        self.container("target", "mkdir", self.work, f"{self.work}/client")
        self.container("draft", "mkdir", self.work)
        self.upload(*(TOOLS / name for name in TARGET_STAGE))
        self.upload(*(TOOLS / name for name in CLIENT_STAGE), subdir="client")
        for name in DRAFT_STAGE:
            self.docker("draft", "cp", TOOLS / name, f"{self.cfg['draft']['CONTAINER']}:{self.work}/")
        self._verify_stage(hashes)
        self.initial_check("target")
        self.data_check()
        with SETUP_COMPLETE.open("x", encoding="utf-8") as receipt:
            receipt.write(self._setup_receipt(frozen))

    def _check_fresh_work(self):
        # Check all namespaces before creating anything; mkdir still reserves
        # each leaf exclusively and fails closed if it appears after the check.
        check = ('parent=${1%/*}; [[ $(realpath -e -- "$parent") == "$parent" && -d $parent '
                 '&& ! -e $1 && ! -L $1 ]]')
        args = ("bash", "-c", check, "fresh-ct-work", self.work)
        self.host("target", args, label="fresh Target host CT_WORK")
        for role in base.ROLES:
            self.container(role, *args)

    def _setup_receipt(self, frozen):
        return ("Host prechecks, staged scripts, and both dataset identities verified.\n"
                f"CT_WORK={self.work}\nprelaunch_sha256={frozen}\n")

    def _verify_setup_inputs(self):
        hashes, frozen = verify_prelaunch()
        _regular_file(SETUP_COMPLETE)
        require(SETUP_COMPLETE.read_text() == self._setup_receipt(frozen),
                "CT_WORK or the frozen manifest differs from setup")
        self._verify_stage(hashes)

    def _verify_stage(self, hashes):
        for role, names, dest in (("draft", DRAFT_STAGE, self.work),
                                  ("target", TARGET_STAGE, self.work),
                                  ("target", CLIENT_STAGE, f"{self.work}/client")):
            for name in names:
                require(self._stage_digest(role, f"{dest}/{name}") == hashes[TOOLS / name],
                        f"{role} container staging hash differs: {name}")
        for name in DRAFT_HOST_TOOLS:
            remote = f"{self.work}/{name}"
            require(self._stage_digest("target", remote, on_host=True) == hashes[TOOLS / name],
                    f"Target host staging hash differs: {name}")
        # execute.py's check-file command runs from the Draft checkout mount,
        # not from CT_WORK; check the exact paths that process will import.
        for path, digest in hashes.items():
            remote = f"{self.cfg['draft']['ROOT']}/{path.relative_to(REPO).as_posix()}"
            require(self._stage_digest("draft", remote) == digest,
                    f"Draft checkout mount hash differs: {path.relative_to(REPO)}")

    def _stage_digest(self, role, path, *, on_host=False):
        check = '[[ -f $1 && $(realpath -e -- "$1") == "$1" ]] && sha256sum -- "$1"'
        args = ("bash", "-c", check, "stage-digest", path)
        result = (self.host(role, args, label=f"{role} host staging digest") if on_host
                  else self.container(role, *args))
        fields = result.stdout.split()
        require(fields and re.fullmatch(r"[0-9a-f]{64}", fields[0]), f"invalid {role} staging digest: {path}")
        return fields[0]

    def _digest(self, role, path):
        fields = self.container(role, "sha256sum", path).stdout.split()
        require(fields and re.fullmatch(r"[0-9a-f]{64}", fields[0]), f"invalid {role} digest: {path}")
        return fields[0]

    def _root(self, role):
        return f"{self.cfg[role]['ROOT']}/{PKG}"

    def _package(self, role, operation, root, *args):
        return self.container(role, "python3", "-B", "-c", PACKAGE_TOOL, operation, root, FIT_PATTERN, *args).stdout

    def _fits(self, role):
        return json.loads(self._package(role, "fits", self._root(role)))

    def _approved_fits(self, fits):
        record = fits.get("clear_tree_fit.json") if isinstance(fits, dict) else None
        require(set(fits) == {"clear_tree_fit.json"} and isinstance(record, dict)
                and record.get("sha256") == APPROVED_FIT_SHA,
                "Draft is not holding the approved greedy fit")

    def _greedy_fit_kept(self, current):
        """Ablation reuses the greedy file written by this run's prefit."""
        saved = RAW / "00" / "clear_tree_fit.json"
        record = current.get("clear_tree_fit.json") if isinstance(current, dict) else None
        return (set(current) == {"clear_tree_fit.json"} and saved.is_file()
                and isinstance(record, dict) and record.get("sha256") == base.sha_bytes(saved))

    def place_reused_fit(self):
        """Copy the saved VL fit onto Draft. The 2026-12-05-b source stays unchanged."""
        require(SOURCE_FIT.is_file(), "source VL fit is missing")
        require(base.sha_bytes(SOURCE_FIT) == APPROVED_FIT_SHA, "source VL fit sha differs")
        local_dir = SYNC / "reused-fit"
        local_dir.mkdir(parents=True, exist_ok=True)
        local = local_dir / "clear_tree_fit.json"
        if not local.is_file():
            local.write_bytes(SOURCE_FIT.read_bytes())
        require(base.sha_bytes(local) == APPROVED_FIT_SHA, "local reused fit sha differs")
        require(base.sha_bytes(SOURCE_FIT) == APPROVED_FIT_SHA, "source VL fit changed while copying")
        remote = f"{self.work}/reused-clear_tree_fit.json"
        self.docker("draft", "cp", str(local), f"{self.cfg['draft']['CONTAINER']}:{remote}")
        require(self._digest("draft", remote) == APPROVED_FIT_SHA, "staged reused fit sha differs")
        script = (
            "set -euo pipefail; src=$1; staged=$2; approved=$3; current=$src/clear_tree_fit.json; "
            "if [[ -e $current || -L $current ]]; then sha=$(sha256sum -- \"$current\" | awk '{print $1}'); "
            "if [[ $sha != \"$approved\" ]]; then mv -- \"$current\" \"$src/clear_tree_fit.previous.json\"; fi; fi; "
            "if [[ ! -e $current ]]; then cp -a -- \"$staged\" \"$current\"; fi; "
            "sha=$(sha256sum -- \"$current\" | awk '{print $1}'); [[ $sha == \"$approved\" ]]"
        )
        result = self.container(
            "draft", "bash", "-c", script, "place-reused-fit",
            self._root("draft"), remote, APPROVED_FIT_SHA, check=False,
        )
        require(result.returncode == 0, "could not install the reused fit on Draft")
        require(base.sha_bytes(SOURCE_FIT) == APPROVED_FIT_SHA, "source VL fit changed after install")

    def archive_prior_fits(self):
        self.place_reused_fit()
        root = SYNC / "prior-fits"
        root.mkdir(parents=True)
        for role in base.ROLES:
            remote = f"{self.work}/prior-fits-{role}"
            self.container(role, "rm", "-rf", remote)
            keep_name, keep_sha = ("clear_tree_fit.json", APPROVED_FIT_SHA) if role == "draft" else ("-", "-")
            result = self.container(
                role, "bash", "-c", ARCHIVE_FITS, "archive-fits", keep_name, keep_sha,
                self._root(role), remote, *CANONICAL_FITS,
                check=False,
            )
            receipt = SYNC / f"prior-fits-{role}.txt"
            receipt.write_text(result.stdout)
            require(result.returncode == 0, f"{role} fit archive failed")
            local = root / role
            self.copyout(role, remote, local)
            seen = {}
            kept = {}
            for line in result.stdout.splitlines():
                if line.startswith("KEPT "):
                    _, digest, name = line.split(maxsplit=2)
                    require(name not in seen and name not in kept, f"duplicate fit record: {name}")
                    require(digest == APPROVED_FIT_SHA and name == "clear_tree_fit.json",
                            f"{role} kept an unexpected fit")
                    kept[name] = digest
                    continue
                digest, name = line.split(maxsplit=1)
                require(name not in seen and name not in kept, f"duplicate archived fit: {name}")
                seen[name] = digest
                if digest == "ABSENT":
                    require(not (local / name).exists(), f"{role} recorded ABSENT but copied {name}")
                    continue
                require(FIT_DATA.fullmatch(name), f"unexpected archived fit name: {name}")
                require(base.sha_bytes(local / name) == digest, f"{role} archived fit hash differs: {name}")
            require(set(CANONICAL_FITS) <= set(seen) | set(kept), f"{role} fit archive missed a canonical name")
            copied = {path.name for path in local.iterdir()} if local.exists() else set()
            require(copied == {name for name, digest in seen.items() if digest != "ABSENT"},
                    f"{role} archived fit copy does not match the receipt")
            if role == "draft":
                require(kept == {"clear_tree_fit.json": APPROVED_FIT_SHA}, "approved greedy fit was not kept")
                (SYNC / "reused-fit.sha256").write_text(f"{APPROVED_FIT_SHA}  clear_tree_fit.json\n")

    def sync(self):
        self._verify_setup_inputs()
        require(not (SYNC / "sync-complete.txt").exists(), "sync has already completed")
        for role in base.ROLES:
            self.precheck(role, SYNC / f"pre-sync-{role}.txt")
        self.archive_prior_fits()
        archive, head = source_archive()
        manifest_path = SYNC / "head.manifest"
        manifest_path.write_text(head)
        package = SYNC / "clear_tree_remote.tar.gz"
        package.write_bytes(archive)
        draft = self._package("draft", "manifest", self._root("draft"))
        (SYNC / "draft.manifest").write_text(draft)
        require(draft == head, "shared Draft source differs from the approved git archive")
        fits = {role: self._fits(role) for role in base.ROLES}
        self._approved_fits(fits["draft"])
        for role in base.ROLES:
            base.write_json(SYNC / f"{role}-fits-before.json", fits[role])

        previous = SYNC / "npu-before.manifest"
        previous.write_text(self._package("target", "manifest", self._root("target")))
        backup = SYNC / "npu-package-before.tar.gz"
        remote_backup = f"{self.work}/{backup.name}"
        self.container("target", "tar", "-czf", remote_backup, "-C", self._root("target"), ".")
        digest = self._digest("target", remote_backup)
        self.copyout("target", remote_backup, SYNC)
        require(base.sha_bytes(backup) == digest, "full Target backup hash differs after copy")
        (SYNC / f"{backup.name}.sha256").write_text(f"{digest}  {backup.name}\n")

        staged_inputs = (package, manifest_path, previous, SYNC / "target-fits-before.json")
        self.upload(*staged_inputs)
        for path in staged_inputs:
            require(self._digest("target", f"{self.work}/{path.name}") == base.sha_bytes(path),
                    f"Target staged input hash differs: {path.name}")
        self.precheck("target", SYNC / "pre-install-target.txt")
        remote_package = f"{self.work}/{package.name}"
        stage = f"{self.work}/source-stage"
        self.container("target", "mkdir", stage)
        self.container("target", "tar", "-xzf", remote_package, "-C", stage)
        staged = self._package("target", "manifest", stage)
        (SYNC / "staged.manifest").write_text(staged)
        require(staged == head, "unpacked Target stage differs from approved source")
        self._package("target", "install", self._root("target"), stage,
                      f"{self.work}/{manifest_path.name}", f"{self.work}/{previous.name}",
                      f"{self.work}/target-fits-before.json")
        npu = self._package("target", "manifest", self._root("target"))
        (SYNC / "npu.manifest").write_text(npu)
        require(npu == head, "installed Target source differs from approved source")
        for role in base.ROLES:
            after = self._fits(role)
            base.write_json(SYNC / f"{role}-fits-after.json", after)
            require(after == fits[role], f"{role} fit data or metadata changed during source sync")
        (SYNC / "sync-complete.txt").write_text("Working-tree source manifests match; prior fits were archived.\n")

    def verify_synced(self):
        self._verify_setup_inputs()
        require((SYNC / "sync-complete.txt").is_file(), "missing successful sync evidence")
        _, head = source_archive()
        require(all((SYNC / f"{name}.manifest").read_text() == head for name in MANIFESTS),
                "stored source manifests differ from the approved commit")
        for role in base.ROLES:
            require(self._package(role, "manifest", self._root(role)) == head,
                    f"{role} live source differs from the approved commit")
            before = json.loads((SYNC / f"{role}-fits-before.json").read_text())
            current = self._fits(role)
            require(current == before, f"{role} fit data or metadata changed since sync")
            if role == "draft":
                self._approved_fits(current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "verify"))
    args = parser.parse_args()
    try:
        if args.step == "freeze":
            print(freeze_prelaunch())
        else:
            hashes, frozen = verify_prelaunch()
            print(f"Verified {len(hashes)} prelaunch inputs; manifest sha256={frozen}")
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"prelaunch {args.step}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
