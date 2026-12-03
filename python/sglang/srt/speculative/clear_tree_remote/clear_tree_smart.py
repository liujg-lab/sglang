"""SMART stop and verify rule on the ClearTree engine, for comparison runs.

SMART is from Wang and Zhou, "SMART: When is it Actually Worth Expanding a
Speculative Tree?" (arXiv 2604.09731). ``SGLANG_CLEAR_SMART=1`` turns it on, and
only the Draft reads it. ClearTree's tree builder, transport, Target verify
graphs and post-window work stay the same. Only three things change: which
nodes count as kept, when a tree stops, and which nodes are verified.

Default ClearTree paths call three entry points here, switch set or not:
``smart_enabled()`` from ``make_round``, ``check_smart_env()`` from the Draft
startup check, and ``smart_rule_line()`` from the Draft-ready log. With the
switch unset they only read the environment and return (``check_smart_env``
also rejects a stray budget or alpha). A failing import of this module
would therefore stop every ClearTree Draft, not only SMART runs.

The rule follows the paper (Eq. 1-16, Algorithm 1):

- ``|T|`` is the kept nodes plus the root. ``L`` is the mean, over
  root-to-leaf paths of the kept tree, of the sum of path weights along the
  path. ``|P|`` is the number of such paths (leaves); an empty tree has
  ``L = 0`` and ``|P| = 1``.
- ``C_spec(|T|) = lambda*|T| + eta + gamma*(exp(delta*|T|**rho) - 1)``.
- At each layer, the candidates are this layer's nodes whose parent was kept
  on the previous layer (every node on the first layer). The global terms are
  computed once on the tree before this layer. A candidate ``u`` is kept iff
  ``alpha * (P(u)/|P|) / dC_spec > L / C_spec``. The paper's ``c_T`` cancels.
- A tree stops when a layer keeps nothing, when the kept count reaches
  ``B = B_verify // b``, or at ``max_depth - 1``. The verify set is the kept
  set itself, with no rerank.

Mapping onto this engine (also documented in the package README):

1. Each layer still forwards ClearTree's top-W nodes. SMART only marks which
   of them are kept, so pruned rows are still computed, and children of
   pruned nodes can take top-W slots that the paper would give to children
   of kept nodes (it expands each kept node with its own top-k). This only
   loses candidates, so SMART is conservative here;
   ``e_rid.smart.candidates`` counts the kept-parent rows per layer.
2. A layer that would push the kept count past ``B`` is cut to ``B`` by path
   weight. The paper lets the last layer overshoot.
3. The window is padded to the smallest captured verify tier that holds the
   largest kept set in the batch.
4. ``lambda`` and the verify curve come from the prefit file the Draft loaded
   (layer time / W, and H(b, K, bucket) sample medians). They are fitted once
   and never updated online; they exclude Q (network and Draft wait).
   ``layer_ms`` is ClearTree's own layer price: the live ledger cell (its
   span and coefficients grow with online samples), else the file's cell.
   No fit is used outside the span it saw; such a round waits
   (``no_layer_cost``).
   H comes from the smallest prefit batch that holds b (prefit measures
   1, 2 and 4; b=3 uses b=4, the padded graph the Target replays). A batch
   above every measured one waits (``no_batch_cell``).
5. Greedy only: greedy requests and a greedy Target. A round without fitted
   costs, a non-greedy round or an RPD Target uses tau with the flat K, as
   ClearTree does before its own estimates exist.
6. The verify intercept ``eta`` is fitted, not fixed to 0. The paper's Eq. 5
   has the term; it fixes it to 0 for its GPUs. The NPU hold time is mostly a
   fixed cost, and a curve through the origin can only match it with a tiny
   ``rho``, which overstates the marginal verify cost of small trees several
   times (README).
7. Every tree keeps at least one node, so ``B_verify < b`` still verifies one
   node per tree, and a first layer that admits nothing keeps its best node.
   ``B`` counts drafted nodes only (the verify tier K; the Target window is
   K plus the root). The paper's S_0 holds the root, so its B is ours plus 1.
8. ``lambda * |T|`` charges the Draft per kept node, as the paper's smooth
   surrogate does. Under item 1 this engine pays a full layer (W rows) per
   depth however many nodes are kept, so a narrow tree's real Draft cost is
   higher than the model's. The global term (threshold side) and the
   marginal term (candidate side) are both low, so the net direction is not
   fixed; ``e_rid.smart.last.kept`` against W shows how narrow the trees are.

The rule needs ``SGLANG_CLEAR_LEDGER=1``: without the ledger the Draft loads
no fit file, so the rule could never leave tau.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SMART_ENV = "SGLANG_CLEAR_SMART"
BUDGET_ENV = "SGLANG_CLEAR_SMART_BUDGET"
ALPHA_ENV = "SGLANG_CLEAR_SMART_ALPHA"
DEFAULT_ALPHA = 0.8
FIT_MODE = "greedy"
_RHO_GRID = tuple(0.05 * i for i in range(1, 41))
_DELTA_GRID = tuple(10.0 ** (-4.0 + 5.0 * i / 59.0) for i in range(60))
_EXP_LIMIT = 700.0


def _switch_values():
    from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
        SWITCH_OFF,
        SWITCH_ON,
    )

    return SWITCH_ON, SWITCH_OFF


def smart_enabled() -> bool:
    """``SGLANG_CLEAR_SMART`` is a known on value."""
    on, _ = _switch_values()
    return os.environ.get(SMART_ENV, "").strip().lower() in on


def smart_budget() -> Optional[int]:
    """``B_verify``, the whole batch's verify budget. Unset is None."""
    raw = os.environ.get(BUDGET_ENV, "").strip()
    if not raw:
        return None
    value = int(raw)
    if value < 1:
        raise ValueError(f"{BUDGET_ENV} must be >= 1, got {value}")
    return value


def smart_alpha() -> float:
    """Discount on the draft-based benefit, in (0, 1]. The paper uses 0.8."""
    raw = os.environ.get(ALPHA_ENV, "").strip()
    if not raw:
        return DEFAULT_ALPHA
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"{ALPHA_ENV} must be in (0, 1], got {raw!r}")
    return value


def check_smart_env() -> None:
    """Startup checks, from ``clear_tree_args._check_served_width_env``.

    A switch value other than a known on or off value, a budget or alpha that
    is set while the rule is off, a missing or bad budget, a bad alpha, an
    unfrozen width, or a switch that would also change the stop or K rule
    each stops the Draft from starting.
    """
    on, off = _switch_values()
    raw = os.environ.get(SMART_ENV)
    if raw is not None and raw.strip().lower() not in on | off:
        raise ValueError(
            f"{SMART_ENV}={raw!r} is not a switch value: use 1/true/yes/y to turn "
            "it on, or 0/false/no/n (or leave it unset) to keep it off."
        )
    if not smart_enabled():
        for name in (BUDGET_ENV, ALPHA_ENV):
            if os.environ.get(name, "").strip():
                raise ValueError(f"{name} is set but {SMART_ENV} is off.")
        return
    try:
        budget = smart_budget()
    except ValueError as exc:
        raise ValueError(f"{BUDGET_ENV} must be an integer >= 1.") from exc
    if budget is None:
        raise ValueError(f"{SMART_ENV}=1 needs {BUDGET_ENV}=<B_verify>.")
    try:
        smart_alpha()
    except ValueError as exc:
        raise ValueError(f"{ALPHA_ENV} must be a number in (0, 1].") from exc
    from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
        fixed_depth_from_env,
        group_select,
        locked_k_from_env,
        price_scale,
        stop_at_preset_k,
    )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
        served_width_frozen,
    )

    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        ledger_enabled,
    )

    if not ledger_enabled():
        raise ValueError(
            f"{SMART_ENV}=1 needs SGLANG_CLEAR_LEDGER=1: without the ledger the "
            "Draft loads no fit file, and every round would run tau."
        )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import VERIFY_KS

    if len(VERIFY_KS) < 3:
        raise ValueError(
            f"{SMART_ENV}=1 needs at least 3 verify tiers in --clear-tree-ks to "
            f"fit its verify curve, got {list(VERIFY_KS)}."
        )
    if not served_width_frozen():
        raise ValueError(
            f"{SMART_ENV}=1 needs SGLANG_CLEAR_FREEZE_W=1: SMART does not choose "
            "the width."
        )
    conflicts = []
    if fixed_depth_from_env() is not None:
        conflicts.append("SGLANG_CLEAR_FIXED_DEPTH")
    if stop_at_preset_k():
        conflicts.append("SGLANG_CLEAR_STOP_PRESET_K")
    if group_select():
        conflicts.append("SGLANG_CLEAR_GROUP_SELECT")
    try:
        locked = locked_k_from_env()
    except ValueError:
        locked = -1
    if locked is not None:
        conflicts.append("SGLANG_CLEAR_LOCK_K")
    if price_scale() != 1.0:
        conflicts.append("SGLANG_CLEAR_PRICE_SCALE")
    if conflicts:
        raise ValueError(
            f"{SMART_ENV}=1 cannot be combined with {', '.join(conflicts)}: "
            "SMART replaces the stop and verify rule they change."
        )


def smart_rule_line() -> Optional[str]:
    """The Draft-ready log line, only when the rule is on."""
    if not smart_enabled():
        return None
    return (
        f"[CLEAR] smart rule budget={smart_budget()} alpha={smart_alpha()} "
        f"costs=prefit_{FIT_MODE} q=excluded"
    )


@dataclass(frozen=True)
class VerifyCurve:
    """``eta + gamma * (exp(delta * n**rho) - 1)`` in ms, with ``n = |T|``."""

    gamma: float
    delta: float
    rho: float
    rmse: float
    eta: float = 0.0

    def as_list(self) -> List[float]:
        """``[gamma, delta, rho, rmse, eta]`` for the logs."""
        return [self.gamma, self.delta, self.rho, self.rmse, self.eta]


def c_verify(curve: VerifyCurve, n: float) -> float:
    exponent = curve.delta * float(n) ** curve.rho
    if exponent > _EXP_LIMIT:
        return math.inf
    return curve.eta + curve.gamma * math.expm1(exponent)


def dc_verify(curve: VerifyCurve, n: float) -> float:
    """Derivative of ``c_verify`` in ``n`` (paper Eq. 15, without lambda)."""
    n = float(n)
    if n <= 0.0:
        return 0.0
    exponent = curve.delta * n**curve.rho
    if exponent > _EXP_LIMIT:
        return math.inf
    return (
        curve.gamma * curve.delta * curve.rho * n ** (curve.rho - 1.0) * math.exp(exponent)
    )


def _fit_linear(basis: List[float], ys: List[float]) -> Tuple[float, float]:
    """``(gamma, eta)`` minimizing ``sum((gamma*f + eta - y)**2)``, both >= 0."""
    count = len(ys)
    mean_f = sum(basis) / count
    mean_y = sum(ys) / count
    var_f = sum((f - mean_f) ** 2 for f in basis)
    gamma = 0.0
    if var_f > 0.0:
        gamma = sum((f - mean_f) * (y - mean_y) for f, y in zip(basis, ys)) / var_f
    gamma = max(gamma, 0.0)
    eta = mean_y - gamma * mean_f
    if eta < 0.0:
        # No negative fixed cost: fall back to the curve through the origin.
        norm = sum(f * f for f in basis)
        gamma = max(sum(f * y for f, y in zip(basis, ys)) / norm, 0.0) if norm else 0.0
        eta = 0.0
    return gamma, eta


def fit_verify_curve(points: Iterable[Tuple[float, float]]) -> Optional[VerifyCurve]:
    """Least squares over a (rho, delta) grid; gamma and eta closed-form, >= 0.

    ``points`` are ``(n, ms)``. Fewer than three usable points is None. A flat
    hold time fits as ``gamma = 0`` (no marginal verify cost).
    """
    pts = [
        (float(x), float(y))
        for x, y in points
        if float(x) > 0.0 and math.isfinite(float(y))
    ]
    if len(pts) < 3:
        return None
    best = None
    for rho in _RHO_GRID:
        for delta in _DELTA_GRID:
            basis = []
            for x, _ in pts:
                exponent = delta * x**rho
                if exponent > 50.0:
                    basis = None
                    break
                basis.append(math.expm1(exponent))
            if basis is None:
                continue
            ys = [y for _, y in pts]
            gamma, eta = _fit_linear(basis, ys)
            sse = sum((gamma * v + eta - y) ** 2 for v, y in zip(basis, ys))
            if best is None or sse < best[0]:
                best = (sse, gamma, delta, rho, eta)
    if best is None:
        return None
    sse, gamma, delta, rho, eta = best
    return VerifyCurve(
        gamma=float(gamma),
        delta=float(delta),
        rho=float(rho),
        rmse=float(math.sqrt(sse / len(pts))),
        eta=float(eta),
    )


def tree_terms(
    weights: Sequence[Sequence[float]],
    parents: Sequence[Sequence[int]],
    width: int,
    kept: Iterable[int],
) -> Tuple[float, int]:
    """``(L, |P|)`` for the kept flat indices (``row * width + col``)."""
    kept = set(int(i) for i in kept)
    if not kept:
        return 0.0, 1
    width = int(width)
    has_child = set()
    for idx in kept:
        row, col = divmod(idx, width)
        if row > 0:
            has_child.add((row - 1) * width + int(parents[row][col]))
    leaves = [idx for idx in kept if idx not in has_child]
    total = 0.0
    for leaf in leaves:
        idx = leaf
        while True:
            row, col = divmod(idx, width)
            total += float(weights[row][col])
            if row == 0:
                break
            idx = (row - 1) * width + int(parents[row][col])
    return total / len(leaves), len(leaves)


def _finite(value) -> Optional[float]:
    """A float for the JSON logs, or None for inf and NaN."""
    value = float(value)
    return value if math.isfinite(value) else None


def smart_layer(
    weights: Sequence[Sequence[float]],
    parents: Sequence[Sequence[int]],
    width: int,
    row: int,
    kept: Iterable[int],
    frontier: Optional[Iterable[int]],
    *,
    lam: float,
    curve: VerifyCurve,
    alpha: float,
    budget: int,
) -> Tuple[set, List[int], dict]:
    """Judge one written layer. Returns (kept after it, kept on it, info).

    ``frontier`` is the kept set of ``row - 1`` (ignored on row 0, whose
    parent is the root).
    """
    width = int(width)
    row = int(row)
    kept = set(int(i) for i in kept)
    n_tree = len(kept) + 1
    mean_l, paths = tree_terms(weights, parents, width, kept)
    c_spec = float(lam) * n_tree + c_verify(curve, n_tree)
    d_spec = float(lam) + dc_verify(curve, n_tree)
    ratio = mean_l / c_spec if c_spec > 0.0 else math.inf
    allowed = None if row == 0 else set(int(i) for i in (frontier or ()))
    candidates = []
    for col in range(width):
        if allowed is not None:
            parent = (row - 1) * width + int(parents[row][col])
            if parent not in allowed:
                continue
        candidates.append(row * width + col)
    chosen = []
    if math.isfinite(d_spec) and d_spec > 0.0:
        for idx in candidates:
            weight = float(weights[row][idx % width])
            if alpha * (weight / paths) / d_spec - ratio > 0.0:
                chosen.append(idx)
    room = max(int(budget) - len(kept), 0)
    cut = len(chosen) > room
    if cut:
        chosen = sorted(chosen, key=lambda i: (-float(weights[row][i % width]), i))
        chosen = chosen[:room]
    chosen = sorted(chosen)
    info = {
        "row": row,
        "candidates": len(candidates),
        "kept": len(chosen),
        "cut": bool(cut),
        "L": _finite(mean_l),
        "paths": int(paths),
        "c_spec": _finite(c_spec),
        "dc_spec": _finite(d_spec),
        "ratio": _finite(ratio),
    }
    return kept | set(chosen), chosen, info


def _best_root_child(row: Sequence[float]) -> int:
    """Column of the highest finite weight on row 0, else column 0."""
    best, best_value = 0, -math.inf
    for col, value in enumerate(row):
        value = float(value)
        if math.isfinite(value) and value > best_value:
            best, best_value = col, value
    return best


class SmartRound:
    """Per-round SMART state, hung on ``RoundPlan.smart``.

    Trees are keyed by ``id(state)``; ``reset`` clears them when a lookahead
    attempt is abandoned and the trees are rebuilt.
    """

    def __init__(
        self,
        *,
        lam: float,
        curve: VerifyCurve,
        alpha: float,
        budget: int,
        budget_verify: int,
        tiers: Sequence[int],
        layer_ms: float,
        hold_batch: Optional[int] = None,
    ) -> None:
        self.lam = float(lam)
        self.curve = curve
        self.alpha = float(alpha)
        self.budget = int(budget)
        self.budget_verify = int(budget_verify)
        self.tiers = sorted(int(k) for k in tiers)
        self.layer_ms = float(layer_ms)
        self.hold_batch = None if hold_batch is None else int(hold_batch)
        self.reset()

    def reset(self) -> None:
        self._kept: Dict[int, set] = {}
        self._frontier: Dict[int, List[int]] = {}
        self._rows: Dict[int, int] = {}
        self._grow: Dict[int, bool] = {}
        self._last: Dict[int, dict] = {}
        self._cands: Dict[int, List[int]] = {}

    def _judge(self, state) -> None:
        key = id(state)
        depth = int(state.depth)
        last = self._rows.get(key, -1)
        if last >= depth - 1:
            return
        width = int(state.config.width)
        weights = state.weight[:depth].tolist()
        parents = state.parents[:depth].tolist()
        kept = self._kept.get(key, set())
        frontier = self._frontier.get(key)
        layer_kept: List[int] = []
        for row in range(last + 1, depth):
            kept, layer_kept, info = smart_layer(
                weights,
                parents,
                width,
                row,
                kept,
                frontier,
                lam=self.lam,
                curve=self.curve,
                alpha=self.alpha,
                budget=self.budget,
            )
            if row == 0 and not kept:
                # Every tree keeps one node (degenerate weights or costs).
                kept = {_best_root_child(weights[0])}
                info["forced"] = True
            frontier = layer_kept
            self._last[key] = info
            # Kept-parent candidates among the W forwarded rows, per row.
            self._cands.setdefault(key, []).append(int(info["candidates"]))
        self._kept[key] = kept
        self._frontier[key] = layer_kept
        self._rows[key] = depth - 1
        cap = int(state.config.max_depth) - 1
        self._grow[key] = bool(layer_kept) and len(kept) < self.budget and depth < cap

    def should_grow(self, state) -> bool:
        self._judge(state)
        return bool(self._grow.get(id(state), False))

    def verify_nodes(self, state) -> List[int]:
        self._judge(state)
        return sorted(self._kept.get(id(state), ()))

    def verify_k(self, states) -> int:
        need = 1
        for state in states:
            self._judge(state)
            need = max(need, len(self._kept.get(id(state), ())))
        for tier in self.tiers:
            if tier >= need:
                return int(tier)
        return int(self.tiers[-1])

    def window_mass(self, state) -> float:
        kept = self.verify_nodes(state)
        if not kept:
            return 0.0
        flat = state.weight[: int(state.depth)].reshape(-1).tolist()
        return float(sum(flat[i] for i in kept if i < len(flat)))

    def detail(self, state) -> dict:
        key = id(state)
        return {
            "kept": len(self._kept.get(key, ())),
            "budget": self.budget,
            "budget_verify": self.budget_verify,
            "alpha": self.alpha,
            "lambda_ms": self.lam,
            "layer_ms": self.layer_ms,
            "hold_batch": self.hold_batch,
            "curve": self.curve.as_list(),
            "last": dict(self._last.get(key, {})),
            "candidates": list(self._cands.get(key, ())),
        }


class _Tables:
    """Parsed prefit rows from one stashed fit payload."""

    def __init__(self, entry: dict) -> None:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            _parse_h_row,
            _parse_layer_row,
        )

        self.entry = entry
        self.h: Dict[Tuple[int, int, int], float] = {}
        for row in entry.get("h") or ():
            try:
                key, parsed = _parse_h_row(row)
            except Exception:
                continue
            values = sorted(parsed["samples_ms"])
            mid = len(values) // 2
            median = (
                values[mid]
                if len(values) % 2
                else 0.5 * (values[mid - 1] + values[mid])
            )
            self.h[key] = float(median)
        self.layers = {}
        for row in entry.get("layers") or ():
            try:
                key, model = _parse_layer_row(row)
            except Exception:
                continue
            self.layers[key] = model
        self.curves: Dict[tuple, Optional[VerifyCurve]] = {}
        self.batches = sorted({key[0] for key in self.h})

    def hold_batch(self, batch: int) -> Optional[int]:
        """Smallest measured H batch that holds ``batch``, else None."""
        for measured in self.batches:
            if measured >= int(batch):
                return int(measured)
        return None


_tables: Optional[_Tables] = None
_wait_counts: Dict[str, int] = {}
_active = False


def _tables_for(entry: dict) -> _Tables:
    global _tables
    if _tables is None or _tables.entry is not entry:
        _tables = _Tables(entry)
    return _tables


def reset_smart_cache() -> None:
    global _tables, _active
    _tables = None
    _wait_counts.clear()
    _active = False


def _log_wait(reason: str) -> None:
    """INFO on the 1st, 2nd, 4th, 8th... wait for a reason; d_round has each round."""
    global _active
    count = _wait_counts.get(reason, 0) + 1
    _wait_counts[reason] = count
    if count & (count - 1) == 0:
        logger.info(
            "[CLEAR] smart rule waits: %s (%d rounds so far); tau with the flat K",
            reason,
            count,
        )
    if _active:
        logger.debug("[CLEAR] smart rule left active: %s", reason)
    _active = False


def _log_active() -> None:
    global _active
    if not _active and _wait_counts:
        logger.debug("[CLEAR] smart rule active")
    _active = True


def offline_costs(
    scheduler,
    *,
    width: int,
    batch: int,
    max_ell: int,
    sum_ell: int,
    buckets: Sequence[int],
    fitting: Sequence[int],
):
    """``((lambda, curve, layer_ms, hold_batch), None)``, or ``(None, reason)``.

    The verify curve is the prefit file's H. ``layer_ms`` is ClearTree's live
    layer price, or the file's when the ledger has no cell yet.
    """
    if not getattr(scheduler, "_clear_fit_ready", False):
        return None, "fit_not_ready"
    from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import _fit_mode

    # _clear_fit_ready speaks for the file of the Target's mode only.
    if _fit_mode(getattr(scheduler, "_clear_target_header", None)) != FIT_MODE:
        return None, "rpd_target"
    files = getattr(scheduler, "_clear_fit_files", None)
    entry = files.get(FIT_MODE) if isinstance(files, dict) else None
    if not isinstance(entry, dict):
        return None, "no_fit_file"
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        _layer_features,
        _scan_layer_models,
        layer_graph_bs,
        smallest_bucket,
    )

    tables = _tables_for(entry)
    g = layer_graph_bs(scheduler, batch)
    features = _layer_features(int(sum_ell))
    # The layer price is ClearTree's own: the live ledger cell (span and
    # coefficients together, as predict_layer_ms), else the prefit file's
    # cell inside its own span. No fit is used outside the span it saw.
    ledger = getattr(scheduler, "_clear_ledger", None)
    model = None
    if ledger:
        model = _scan_layer_models(
            getattr(ledger, "layer_models", {}) or {}, int(width), int(g), ready=True
        )
    if model is None:
        model = _scan_layer_models(tables.layers, int(width), int(g), ready=True)
    if model is None:
        return None, "no_layer_cell"
    if not model.span_allows(features):
        return None, "no_layer_cost"
    layer_ms = model.predict(features)
    if layer_ms is None or not math.isfinite(float(layer_ms)) or float(layer_ms) <= 0.0:
        return None, "no_layer_cost"
    # Prefit measures H only at some batches (1, 2, 4). The Target verify
    # graph for an unmeasured batch is the next captured one (b=3 runs the
    # padded b=4 graph), so take the smallest measured batch >= b.
    hold_batch = tables.hold_batch(int(batch))
    if hold_batch is None:
        return None, "no_batch_cell"
    points = []
    for k in sorted(int(k) for k in fitting):
        bucket = smallest_bucket(int(max_ell) + k + 1, buckets)
        if bucket is None:
            continue
        hold = tables.h.get((hold_batch, k, int(bucket)))
        if hold is not None:
            points.append((float(k + 1), float(hold)))
    key = (hold_batch, tuple(points))
    if key not in tables.curves:
        tables.curves[key] = fit_verify_curve(points)
    curve = tables.curves[key]
    if curve is None:
        return None, "no_verify_curve"
    return (float(layer_ms) / int(width), curve, float(layer_ms), hold_batch), None


def attach(plan, scheduler, *, greedy: bool, max_ell: int, fitting, sum_ell: int):
    """Hang a ``SmartRound`` on ``plan``, or turn the plan into tau with the flat K."""
    reason = None
    costs = None
    if not greedy:
        reason = "not_greedy"
    else:
        costs, reason = offline_costs(
            scheduler,
            width=int(plan.width),
            batch=int(plan.batch),
            max_ell=int(max_ell),
            sum_ell=int(sum_ell),
            buckets=plan.buckets,
            fitting=fitting,
        )
    plan.replay_eligible = False
    if costs is None:
        _log_wait(str(reason))
        flat = int(plan.flat_k)
        plan.use_tau = True
        plan.k = flat
        plan.locked_k = flat
        plan._verify_quotes = None
        plan.smart_wait = reason
        return None
    _log_active()
    lam, curve, layer_ms, hold_batch = costs
    tiers = sorted(int(k) for k in fitting) or [int(plan.flat_k)]
    budget_verify = int(smart_budget())
    # At least one node per tree, even when B_verify < b.
    budget = min(max(budget_verify // max(int(plan.batch), 1), 1), tiers[-1])
    plan.locked_k = None
    # make_round may have set tau (no theta or layer quote yet); SMART needs neither.
    plan.use_tau = False
    plan.smart = SmartRound(
        lam=lam,
        curve=curve,
        alpha=smart_alpha(),
        budget=budget,
        budget_verify=budget_verify,
        tiers=tiers,
        layer_ms=layer_ms,
        hold_batch=hold_batch,
    )
    return plan.smart
