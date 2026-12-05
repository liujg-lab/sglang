"""Local staging helpers and schema-5 fit checks for the saved-fit run."""
from importlib import import_module
from pathlib import Path

import drive_base as base

RUN_ID = "2026-12-05-b"
RUN = Path(__file__).resolve().parents[1]
TOOLS = RUN / "tools"
RAW = RUN / "raw"
SYNC = RAW / "sync"
REPO = RUN.parents[4]
PKG = "python/sglang/srt/speculative/clear_tree_remote"
require = base.require


def guard_output():
    require(RUN.name == RUN_ID and Path(base.__file__).resolve() == TOOLS / "drive_base.py"
            and (base.ROOT, base.RAW, base.SYNC) == (RUN, RAW, SYNC),
            f"output and supervisor must be local to {RUN_ID}")
    for path in (RAW, SYNC, RAW / "vl", RAW / "qwen3", RAW / "qwen25"):
        require(not path.is_symlink() and (not path.exists() or path.is_dir()),
                f"refusing redirected evidence directory: {path}")
    require(not (RAW / "SHA256SUMS").exists() and not (RAW / "SHA256SUMS").is_symlink(),
            "refusing to write into sealed raw/")


def fit_coverage(fit, mode, captures):
    package = PKG.removeprefix("python/").replace("/", ".")
    prefit = import_module(f"{package}.clear_tree_prefit")
    width = import_module(f"{package}.clear_tree_width")
    for module, name in ((prefit, "clear_tree_prefit.py"), (width, "clear_tree_width.py")):
        require(Path(module.__file__).resolve() == REPO / PKG / name,
                f"loaded {name} outside this checkout")
    header, saved = fit["header"], fit["plan"]
    require(fit["schema"] == header["schema"] == 5, "not a schema 5 fit")
    require(header["draft"].get("lookahead") is True, "Draft lookahead not installed")
    target = header["target"]
    require(target.get("verify_mode") == "rpd" if mode == "rpd" else "verify_mode" not in target,
            "wrong mode fit identity")
    expected = dict(batches=list(base.BATCHES), ks=list(base.TIERS), widths=list(base.TIERS),
                    buckets=list(base.BUCKETS), max_depth=10)
    require(saved["inputs"] == expected and target["kv_buckets"] == expected["buckets"],
            "wrong fit plan inputs")
    plan = prefit.build_plan(prefit.PlanInputs(**expected))
    require(saved["fingerprint"] == plan.fingerprint, "wrong fit plan fingerprint")
    h_required = {tuple(key) for key in plan.required_h}
    layer_required = {(w, "graph", b) for b, w in captures if w in base.TIERS}
    coverage = fit["coverage"]
    require({tuple(k) for k in coverage["required_h"]} == h_required and
            {tuple(k) for k in coverage["required_layers"]} == layer_required,
            "persisted fit coverage differs from plan or runtime captures")
    hs, layers = {}, {}
    for row in fit["h"]:
        key = (row["b"], row["k"], row["bucket"])
        require(key not in hs and len(row["samples_ms"]) == len(row["ells"]), "invalid H row")
        hs[key] = len(row["ells"])
    for row in fit["layers"]:
        key = (row["w"], row["path"], row["g"])
        require(key not in layers and all(type(row[k]) is int and row[k] >= 0 for k in ("n", "dropped")),
                "invalid layer sample or spike count")
        layers[key] = row
    require(all(hs.get(k, 0) >= prefit.PREFIT_CELL_SAMPLES for k in h_required), "H coverage incomplete")
    require(all(layers.get(k, {}).get("n", 0) >= prefit.PREFIT_LAYER_SAMPLES for k in layer_required),
            "post-filter layer coverage incomplete")
    budgets = {str(b): sorted({(g["rounds"], g["max_new"]) for g in plan.groups
                              if g["kind"] == "w" and g["b"] == b}) for b in base.BATCHES}
    return dict(schema=5, fingerprint=plan.fingerprint, run=fit["run"],
                required_h=len(h_required), min_h_samples=min(hs[k] for k in h_required),
                required_layers=len(layer_required), min_layer_samples=min(layers[k]["n"] for k in layer_required),
                layers=[dict(cell=k, n=v["n"], dropped=v["dropped"]) for k, v in sorted(layers.items())],
                skipped=coverage["skipped"], width_plan_rounds_and_max_new_by_batch=budgets)


class StagingDriver(base.Driver):
    def upload(self, *sources, subdir=""):
        dest = f"{self.work}/{subdir}"
        self.run(["scp", *self.ssh, *map(str, sources), f"{self.remote}:{dest}"],
                 label="Target staging copy", capture=False)
        for source in sources:
            self.docker("target", "cp", f"{dest}/{Path(source).name}",
                        f"{self.cfg['target']['CONTAINER']}:{dest}")

    def initial_check(self, role):
        result = self.host(role, ["bash", self.precheck_path[role], role, self.cfg[role]["TUNNEL"],
                                 self.identity_path[role]], label=f"{role} precheck", check=False)
        path = SYNC / f"precheck-{role}.txt"
        path.write_text(result.stdout)
        require(result.returncode == 0 and f"{role}_ports_and_service_precheck OK" in result.stdout,
                f"{role} idle/tunnel precheck did not pass")
