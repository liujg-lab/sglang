"""Flat layer width and online verify count for one ClearTree round.

W and the tau verify count start from a fixed table. Batch size 1 uses width
8 and K 16. Every other batch uses width 4 and K 8. Eligible rounds first
build the next narrower width when that width has not run for 300 rounds.
That burst lasts until the width has four layer samples, at most four
rounds, and two rounds once the fit exists. A narrow width that already has
four samples but cannot price this round's prefix sum is built for one
round after 20 eligible rounds. Every 20th eligible round that is not one
of those builds the next wider candidate. A shadow replay may replace the
served width when that candidate's gain clears 3 percent. Either replacement
needs 30 paired rounds, and a narrower one is only the next smaller
candidate. Measured bias is logged and does not gate the switch. Online K
stays inside the tiers that can hold the tree and that already have a
sample. The default candidates are 2, 4, 8, 16, 32, and 64. Target graphs
are captured at K + 1, so a short tree is padded only inside the graph of
the K that was chosen.

K-probe rounds, and rounds whose flat tier or layer sample is still short,
keep the tau stop and the flat K. A K-probe round locks the probed K.
Probes start only after that flat tier has a sample, skip the tier, and
take the nearest other tier first. Each of those tiers is probed until it
has two samples. The flat tier above the cover is replaced by the largest
tier inside it. Past ``max(2 * K tiers, rounds / 20)`` probes, the round
keeps choosing among tiers that already have a sample. A cell whose flat
tier still lacks a sample stays on tau and does not probe. Ordinary rounds
choose K only inside the covering tier of the width built for that round.
The joint stop rule compares the current tree's best priced tier with the
best priced tier within the cover of a tree grown by one layer. The final K
uses the cover of the nodes actually built. Every request in the round,
including one that already stopped growing, stays in that J. Verify time
stays on the full batch. The layer cost is only for the forwarded requests.
"""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from typing import Callable, Dict, NamedTuple, Optional, Sequence, Union

logger = logging.getLogger(__name__)

from sglang.srt.speculative.clear_tree_remote.clear_tree_config import TOP1_EMA_DECAY
from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import policy_timed
from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
    BONUS_NTPBS,
    CANDIDATE_WIDTHS,
    LAYER_WIDTHS,
    VERIFY_KS,
    batch_bucket,
    bonus_ntpbs,
    capture_ntpb,
    _next_wider,
    flat_k,
    flat_width,
    persistent_width,
    served_width_frozen,
)

EXPLORE_EVERY = 20
PROBE_RUNS = 2
VERIFY_WINDOW = 16
CALIBRATE_LAMBDA = 3.0
# Half-life of the pooled accept ratio, in units of verified path mass.
ACCEPT_HALF_LIFE = 1000.0
# Width of the tree-mass bins the accept ratio is kept per, in path mass.
ACCEPT_BIN_WIDTH = 1.5
PRICE_EMA_FLOOR = 0.05
PRICE_PRIOR_N0 = 10.0

_clock: Dict[tuple, list] = {}
# Committed prefix of each H sample, parallel to ``_clock``. None is unknown.
_clock_ell: Dict[tuple, list] = {}
# (b, K) -> [(ell, H)] from the installed prefit cells, sorted by ell.
_hold_anchors: Dict[tuple, list] = {}
# H minus the curve at the sample's ell, parallel to ``_clock``. None when the
# sample has no ell or its (b, K) has no anchors. Anchors only change together
# with ``_clock``, so a residual stays valid while its sample is kept.
_clock_res: Dict[tuple, list] = {}
# (b, K, bucket) -> (offset, weight). It does not depend on the queried ell.
_offset_cache: Dict[tuple, tuple] = {}
_curve_cache: Dict[tuple, object] = {}
# CUDA Target H model (``set_hold_axis``). The online terms forget with memory
# ``HOLD_MEMORY`` samples; each shrinks to 0 by a prior of this many samples
# that decays with the term's own samples, so the prefit share goes to 0
# wherever samples keep arriving (2026-12-07-a replay).
HOLD_MEMORY = 64.0
HOLD_CELL_PRIOR = 8.0
HOLD_LEVEL_PRIOR = 4.0
# True once a CUDA Target header arrived. False keeps the bucket model.
_hold_cuda = False
# The CUDA Target's captured graph batches (``graph_capture_bs``), empty when
# it runs without graphs, None when its header does not say.
_hold_axis: Optional[tuple] = None
# False when the Target runs ``--disable-cuda-graph-padding``: a batch that is
# not captured runs eager instead of replaying a larger graph.
_hold_padding = True
# Bumped when the CUDA replay setup changes. A round opened under another
# value writes no H (``clear_tree_ledger``).
_hold_epoch = 0
# b -> [weight, residual sum, samples]: H minus the curve, every K together.
_hold_level: Dict[int, list] = {}
# (b, K) -> [weight, residual sum, samples]: what the level leaves for this K.
_hold_cell: Dict[tuple, list] = {}
# (b, K) -> prefit samples behind its anchors. On a CUDA Target they count
# toward the K probe like online samples do.
_hold_prefit_n: Dict[tuple, int] = {}
_q_raw: Dict[tuple, deque] = {}
_q_coefficients: Dict[int, tuple] = {}
Q_RIDGE = (0.0, 1.0)
Q_RES_WINDOW = 32
_price_n: Dict[int, int] = {}
_price_tok: Dict[int, float] = {}
_price_ms: Dict[int, float] = {}
# Receive-to-first-layer time of clean rounds, per batch size.
_seed_n: Dict[int, int] = {}
_seed_ms: Dict[int, float] = {}
_sum_a: Dict[str, float] = {}
_sum_e: Dict[str, float] = {}
_total_a = 0.0
_total_e = 0.0
# Pooled accepts and path mass per tree-mass bin. Every settlement ages all
# bins by the same factor as the totals, so the bins always sum to them.
_bin_a: Dict[int, float] = {}
_bin_e: Dict[int, float] = {}
_bin_logged = False
_pending: Dict[str, dict] = {}
_rounds = 0
_probe_rounds = 0
# Request sets of the latest three planned rounds. On a CUDA Target a K probe
# waits until they agree: a finish or a new request is excluded from H, and
# that shows here one round before the round closes.
_member_history: list = []
# Build token of the latest recorded round, so a packet counts once.
_member_token = None
_bucket_warned = False
_gain_pred = 0.0
_gain_actual = 0.0
_gain_pin_logged = False


class Top1EMA(NamedTuple):
    p: float
    samples: int = 0


class WidthGain(NamedTuple):
    actual: float = 0.0
    predicted: float = 0.0
    samples: int = 0

    def ratio(self) -> float:
        if _gain_pinned():
            return 1.0
        return min(
            1.0, (self.actual + CALIBRATE_LAMBDA) / (self.predicted + CALIBRATE_LAMBDA)
        )


# W-CPG keeps its pairs in bins of b/a: P(gamma) only needs the pairs whose
# ratio is below gamma. The bins set the resolution on that axis, not memory.
W_CPG_BINS = 200
W_CPG_FOLD_BELOW = 1e-6


class WidthPairs:
    """One built width's child-scored calibration (W-CPG).

    ``sa``/``sb`` hold the decayed sums of a and b per ratio bin and ``act``
    the decayed actual mass gain, all divided by ``scale``: a decay only
    multiplies ``scale``. ``n`` counts observations and does not decay.
    """

    __slots__ = ("sa", "sb", "act", "scale", "n", "gamma")

    def __init__(self) -> None:
        self.sa = [0.0] * W_CPG_BINS
        self.sb = [0.0] * W_CPG_BINS
        self.act = 0.0
        self.scale = 1.0
        self.n = 0
        self.gamma = 1.0

    def observe(self, delta: float, pairs, forget: float) -> None:
        """One request's grown layer: decay once, then add its pairs."""
        self.scale *= float(forget)
        inv = 1.0 / self.scale
        for a, b in pairs:
            j = min(W_CPG_BINS - 1, int(W_CPG_BINS * b / a))
            self.sa[j] += a * inv
            self.sb[j] += b * inv
        self.act += float(delta) * inv
        self.n += 1
        if self.scale < W_CPG_FOLD_BELOW:
            s = self.scale
            self.sa = [value * s for value in self.sa]
            self.sb = [value * s for value in self.sb]
            self.act *= s
            self.scale = 1.0

    def solve(self) -> float:
        """Smallest gamma in [0, 1] with P(gamma) + lam*gamma >= A + lam.

        On each bin's segment P is linear in gamma, so the scan solves each
        segment in turn; the bin that holds gamma counts whole, an error of at
        most one bin.
        """
        lam = CALIBRATE_LAMBDA
        s = self.scale
        target = self.act * s + lam
        bins = W_CPG_BINS
        sa = sb = 0.0
        for j in range(bins):
            sa += self.sa[j] * s
            sb += self.sb[j] * s
            gamma = (target + sb) / (sa + lam)
            if gamma <= (j + 1) / bins:
                return gamma
        return 1.0

    def copy(self) -> "WidthPairs":
        other = WidthPairs()
        other.sa = list(self.sa)
        other.sb = list(self.sb)
        other.act = self.act
        other.scale = self.scale
        other.n = self.n
        other.gamma = self.gamma
        return other

    def summary(self) -> list:
        """[gamma, A, U, n] in true units; U is the unscaled paired bound."""
        s = self.scale
        return [
            float(self.gamma),
            float(self.act * s),
            float((sum(self.sa) - sum(self.sb)) * s),
            int(self.n),
        ]


def on_external_event(scheduler, batch=None) -> None:
    """Target session advanced.

    The same Target header keeps H, Q, and the layer fit. Anything else
    clears those fits and then tries the file for the new header. Neither
    path writes the file. A missing batch keeps the full clear.

    A new header whose verify regime differs from the previous one (greedy
    vs RPD, or another RPD tau) also drops the pooled accept ratio, Θ, c_i,
    the served widths, replay and gain calibration. Within one regime the
    gain calibration is retained across sessions.
    tau is not part of the fit identity, so a tau-only change keeps H, Q,
    the layer fit and the installed file. A session whose first packet has
    no header leaves the regime check to the header that arrives later
    (``on_target_info`` runs the same check).
    """
    global _probe_rounds, _member_token
    from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
        on_target_info,
        target_headers_match,
    )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
        reset_replay_state,
    )

    info = getattr(batch, "target_info", None) if batch is not None else None
    current = getattr(scheduler, "_clear_target_header", None)
    ledger = getattr(scheduler, "_clear_ledger", None)

    if target_headers_match(info, current):
        _pending.clear()
        reset_replay_state()
        if ledger:
            ledger.drop_open()
        scheduler._clear_replay_to_hold = []
        # Only tau can change here: same fit identity, so H and the file stay.
        note_verify_regime(scheduler, info)
        if isinstance(info, dict):
            on_target_info(scheduler, info)
        return
    _clock.clear()
    _clock_ell.clear()
    _hold_anchors.clear()
    _hold_prefit_n.clear()
    _clock_res.clear()
    _offset_cache.clear()
    _curve_cache.clear()
    _hold_level.clear()
    _hold_cell.clear()
    _member_history.clear()
    _member_token = None
    _q_raw.clear()
    _q_coefficients.clear()
    _probe_rounds = 0
    _pending.clear()
    reset_replay_state()
    if ledger:
        ledger.drop_fitted()
        ledger.split_capable = False
    scheduler._clear_replay_to_hold = []
    scheduler._clear_fit_installed = False
    scheduler._clear_prefit = None
    note_verify_regime(scheduler, info)
    if isinstance(info, dict):
        on_target_info(scheduler, info)


def note_verify_regime(scheduler, info) -> bool:
    """Drop regime-bound state when a header names another verify regime.

    The regime (greedy, or RPD with its tau) that the online state was
    learned under is kept in ``scheduler._clear_verify_regime``; before the
    first check it is read from the installed Target header. A missing or
    empty header says nothing and changes nothing, so a header that only
    arrives after the session changed is still compared here before it is
    installed. The first header ever only records its regime. A change drops
    the pooled accept ratio, Θ, c_i, served widths, replay, the gain
    calibration and the W-PGC / W-CPG width state; H, Q and the layer fit
    stay. Returns True when it dropped.
    """
    from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
        regime_label,
        verify_regime,
    )

    if not isinstance(info, dict) or not info:
        return False
    new = verify_regime(info)
    old = getattr(scheduler, "_clear_verify_regime", None)
    if old is None:
        header = getattr(scheduler, "_clear_target_header", None)
        if isinstance(header, dict) and header:
            old = verify_regime(header)
    scheduler._clear_verify_regime = new
    if old is None or old == new:
        return False
    reset_policy(keep_fits=True)
    for name in ("_clear_w_pgc", "_clear_w_cpg", "_clear_w_cpg_gamma"):
        by_width = getattr(scheduler, name, None)
        if by_width is not None:
            by_width.clear()
    logger.info(
        "[CLEAR] target verify changed %s -> %s; dropped P, theta, "
        "served widths and replay",
        regime_label(old),
        regime_label(new),
    )
    return True


def reset_gain_calibration() -> None:
    """Drop the next-layer gain ratio. An external event does not call this."""
    global _gain_pred, _gain_actual
    _gain_pred = 0.0
    _gain_actual = 0.0


def reset_policy(keep_fits: bool = False) -> None:
    """Drop prices, accept ratios, probe counts, and replay.

    ``keep_fits`` leaves H, Q, and the layer regressions.
    """
    global _total_a, _total_e, _rounds, _probe_rounds, _member_token
    global _bucket_warned
    if not keep_fits:
        _clock.clear()
        _clock_ell.clear()
        _hold_anchors.clear()
        _hold_prefit_n.clear()
        _clock_res.clear()
        _offset_cache.clear()
        _hold_level.clear()
        _hold_cell.clear()
        _q_raw.clear()
        _q_coefficients.clear()
    _curve_cache.clear()
    _member_history.clear()
    _member_token = None
    _price_n.clear()
    _price_tok.clear()
    _price_ms.clear()
    _seed_n.clear()
    _seed_ms.clear()
    _sum_a.clear()
    _sum_e.clear()
    _bin_a.clear()
    _bin_e.clear()
    _pending.clear()
    _bucket_warned = False
    reset_gain_calibration()
    from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
        reset_replay_state,
    )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
        reset_persistent_widths,
    )

    reset_persistent_widths()
    reset_replay_state()
    _total_a = 0.0
    _total_e = 0.0
    _rounds = 0
    _probe_rounds = 0


def select_k(values: Dict[int, float]) -> int:
    """Argmax of J. Equal values keep the larger K."""
    if not values:
        raise ValueError("select_k needs at least one J")
    return max(values, key=lambda key: (float(values[key]), int(key)))


def layer_should_continue(stop_value: float, next_value: float) -> bool:
    """True when one more layer is worth more than verifying now."""
    return float(next_value) > float(stop_value)


def request_terms(state, k: int) -> tuple:
    """Path mass inside K, and how much of the newest layer still clears it."""
    return _prefix_mass(_path_scores(state), int(k)), _marginal_gain(state, int(k))


def keep_by_net_benefit(
    requests,
    *,
    theta: float,
    verify_times: Dict[int, float],
    layer_cost,
    kappa: Optional[Union[float, Callable]],
    whole_batch: bool = False,
    fallback_layer_ms: Optional[float] = None,
    on_grow: Optional[Callable[[int, list], None]] = None,
    stop_cap: Optional[int] = None,
) -> Optional[list]:
    """Requests to forward, or None when no candidate has a layer cost.

    ``whole_batch`` only weighs every growing request against none of them.
    Each request maps ``e`` and ``g`` from K to path mass and marginal gain,
    plus ``ell``, ``c``, ``item``, and ``growing``. ``J`` uses every request.
    The layer cost is charged only for the ``m`` requests that would continue.
    ``kappa`` is a prefix slope, or a function of ``m``. Each distinct slope
    is sorted once, and ``m`` uses that slope's own prefix. An empty list
    means stop. ``verify_times`` covers the grow action; ``stop_cap`` limits
    which of those tiers can serve as the stop baseline. Ties keep the larger
    K, then the larger group. ``on_grow`` receives the winning K and its
    requests only when growth wins.
    """
    rows = list(requests)
    growing = [row for row in rows if row.get("growing", True)]
    if not growing:
        return []
    price = float(theta)
    joint = {}
    gains = {}
    for k, spent in verify_times.items():
        if spent is None or int(k) not in VERIFY_KS:
            continue
        benefit = 0.0
        per_row = {}
        for row in rows:
            ratio = float(row["c"])
            benefit += ratio * float(row["e"].get(int(k), 0.0))
            per_row[id(row)] = ratio * float(row["g"].get(int(k), 0.0))
        joint[int(k)] = benefit - price * float(spent)
        gains[int(k)] = per_row
    if not joint:
        return None
    if stop_cap is None:
        stop_value = max(joint.values())
    else:
        stop_value = max((v for k, v in joint.items() if k <= stop_cap), default=None)
        if stop_value is None:
            return []
    if len(growing) == 1:
        row = growing[0]
        cost = layer_cost(1, int(row["ell"]))
        if cost is None:
            cost = fallback_layer_ms
        if cost is None:
            return None
        charge = price * float(cost)
        value, k = max(
            (base + gains[k][id(row)] - charge, k) for k, base in joint.items()
        )
        if value > stop_value:
            kept = [row["item"]]
            if on_grow is not None:
                on_grow(k, kept)
            return kept
        return []

    if whole_batch:
        # Every growing request or none: no subgroup order, so no slope or sort.
        cost = layer_cost(len(growing), sum(int(row["ell"]) for row in growing))
        if cost is None:
            cost = fallback_layer_ms
        if cost is None:
            return None
        return _keep_whole_group(
            growing, joint, gains, price * float(cost), stop_value, on_grow
        )

    slopes = [
        float((kappa(m) if callable(kappa) else kappa) or 0.0)
        for m in range(1, len(growing) + 1)
    ]
    costs = {}
    best = None
    for k, base in joint.items():
        orders = {}
        for m, slope in enumerate(slopes, start=1):
            ranked = orders.get(slope)
            if ranked is None:
                ranked = []
                for row in growing:
                    gain = float(gains[k].get(id(row), 0.0))
                    ell = int(row["ell"])
                    ranked.append(
                        (gain - price * slope * ell, gain, ell, row["item"])
                    )
                ranked.sort(key=lambda item: item[0], reverse=True)
                orders[slope] = ranked
            chosen = ranked[:m]
            running_gain = sum(item[1] for item in chosen)
            running_ell = sum(item[2] for item in chosen)
            cost_key = (m, running_ell)
            if cost_key not in costs:
                costs[cost_key] = layer_cost(*cost_key)
            cost = costs[cost_key]
            if cost is None:
                continue
            value = base + running_gain - price * float(cost)
            choice = (value, int(k), int(m))
            if best is None or choice > best[0]:
                best = (choice, [item[3] for item in chosen])
    if best is None:
        if fallback_layer_ms is not None:
            return _keep_whole_group(
                growing,
                joint,
                gains,
                price * float(fallback_layer_ms),
                stop_value,
                on_grow,
            )
        return None
    (value, k, _), kept = best
    if value > stop_value:
        if on_grow is not None:
            on_grow(k, kept)
        return kept
    return []


def _keep_whole_group(growing, joint, gains, charge, stop_value, on_grow) -> list:
    value, k = max(
        (base + sum(gains[k][id(row)] for row in growing) - charge, k)
        for k, base in joint.items()
    )
    if value > stop_value:
        kept = [row["item"] for row in growing]
        if on_grow is not None:
            on_grow(k, kept)
        return kept
    return []


def select_continuing(
    all_states,
    eligible,
    *,
    theta: float,
    verify_times: Dict[int, float],
    layer_cost,
    kappa: Optional[Union[float, Callable]],
    scores_for=None,
    whole_batch: bool = False,
    top1_p: Optional[float] = None,
    w_pgc_ratio: Optional[float] = None,
    fallback_layer_ms: Optional[float] = None,
    record_growth: Optional[Callable] = None,
    stop_cap: Optional[int] = None,
    w_cpg_gamma: Optional[float] = None,
    record_child_growth: Optional[Callable] = None,
) -> Optional[list]:
    """Requests to forward, or None when no candidate has a layer cost.

    Path mass at a tier is a prefix of the benefit order. When ``kappa``
    depends on how many requests continue, each count uses its own order.
    Tiers with no verify time are left out. ``w_cpg_gamma`` prices the next
    layer as sum(gamma*a - b)+ over the paired parents (W-CPG), and
    ``record_child_growth(state, k)`` gets the winning K for each grown tree.
    """
    growing_ids = {id(state) for state in eligible}
    timed = []
    for key, spent in verify_times.items():
        if spent is None or int(key) not in VERIFY_KS:
            continue
        timed.append(int(key))
    child = w_cpg_gamma is not None
    ratio = (
        gain_ratio()
        if top1_p is None and w_pgc_ratio is None and not child
        else None
    )
    scores_for = _score_paths if scores_for is None else scores_for
    requests = []
    paired_rows = {} if w_pgc_ratio is not None else None
    for state in all_states:
        _, ordered, latest = scores_for(state)
        key = id(state)
        growing = key in growing_ids
        if top1_p is not None or ((paired_rows is not None or child) and growing):
            latest = sorted(latest, reverse=True)
        prefix = []
        running = 0.0
        for value in ordered:
            running += value
            prefix.append(running)
        mass = {}
        gain = {}
        count = len(ordered)
        raw_by_k = {} if paired_rows is not None and growing else None
        for k in timed:
            mass[k] = prefix[min(k, count) - 1] if count else 0.0
            if paired_rows is not None:
                if raw_by_k is not None:
                    raw = _paired_marginal_for(ordered, latest, k, 1.0)
                    raw_by_k[k] = raw
                    gain[k] = w_pgc_ratio * raw
            elif child:
                if growing:
                    gain[k] = _paired_marginal_for(ordered, latest, k, w_cpg_gamma)
            elif not count:
                gain[k] = 0.0
            elif top1_p is not None:
                gain[k] = _paired_marginal_for(ordered, latest, k, top1_p)
            else:
                theta_k = ordered[k - 1] if count >= k else 0.0
                raw = sum(max(0.0, score - theta_k) for score in latest)
                gain[k] = raw * ratio
        if raw_by_k is not None:
            paired_rows[key] = (mass, raw_by_k)
        requests.append(
            {
                "e": mass,
                "g": gain,
                "ell": int(getattr(state, "prefix", 0) or 0),
                "c": accept_ratio(
                    str(getattr(state, "rid", "")), tree_mass_key(ordered)
                ),
                "item": state,
                "growing": growing,
            }
        )

    on_grow = None
    if record_growth is not None:

        def on_grow(k, kept):
            for state in kept:
                mass, raw_by_k = paired_rows[id(state)]
                record_growth(state, k, mass[k], raw_by_k[k], w_pgc_ratio)

    elif record_child_growth is not None:

        def on_grow(k, kept):
            for state in kept:
                record_child_growth(state, k)

    return keep_by_net_benefit(
        requests,
        theta=theta,
        verify_times=verify_times,
        layer_cost=layer_cost,
        kappa=kappa,
        whole_batch=whole_batch,
        fallback_layer_ms=fallback_layer_ms,
        on_grow=on_grow,
        stop_cap=stop_cap,
    )


def ingest_verify_samples(samples) -> None:
    """Parse samples carried on one ClearTree request.

    ``device_us`` is microseconds and is only logged. The verify table is
    filled from the Draft ledger's ``T_K``.
    """
    for sample in list(samples or []):
        if not isinstance(sample, (list, tuple)) or len(sample) != 4:
            continue
        batch, k, bucket, device_us = sample
        _warn_foreign_bucket(int(bucket))
        if device_us is None:
            continue
        logger.debug(
            "[CLEAR] verify_samples device_us b=%s k=%s bucket=%s device_us=%s",
            int(batch),
            int(k),
            int(bucket),
            int(device_us),
        )


def locked_k_from_env() -> Optional[int]:
    """Fixed verify count for a baseline run. Unset means the online rule."""
    raw = os.environ.get("SGLANG_CLEAR_LOCK_K", "").strip()
    if not raw:
        return None
    return int(raw)


def fixed_depth_from_env() -> Optional[int]:
    """``SGLANG_CLEAR_FIXED_DEPTH=<D>``: every tree grows to depth D, then stops.

    Draft only. D counts layers below the root, the same depth as
    ``e_rid.depth``; ``--clear-tree-max-depth D+1`` gave the same trees, but
    both roles must keep one max depth, so this switch leaves it alone. The
    tau and net-benefit stop rules are skipped; K still follows
    ``SGLANG_CLEAR_LOCK_K`` or the online rule. Prefit rounds keep their own
    depth. Unset is None. A value that is not an integer of at least 1 raises
    ``ValueError``; startup checks it once.
    """
    raw = os.environ.get("SGLANG_CLEAR_FIXED_DEPTH", "").strip()
    if not raw:
        return None
    value = int(raw)
    if value < 1:
        raise ValueError(f"SGLANG_CLEAR_FIXED_DEPTH must be >= 1, got {raw!r}.")
    return value


def effective_max_depth(scheduler, max_depth: int) -> int:
    """The bound round's ``max_depth``: D+1 under a fixed depth, else ``max_depth``.

    Row caps and lookahead KV reservation read it, so a fixed depth D sizes
    them as ``--clear-tree-max-depth D+1`` would. D is the bound plan's
    ``fixed_depth``, the value ``should_grow`` stops at, so the two cannot
    disagree; the environment is read only when no plan is bound. A prefit
    round keeps its own planned depth, so it keeps ``max_depth``. Call it
    after ``attach_round`` has bound this round's plan.
    """
    depth = int(max_depth)
    plan = getattr(scheduler, "_clear_round_plan", None) if scheduler is not None else None
    if plan is None:
        fixed = fixed_depth_from_env()
    elif getattr(plan, "prefit", None) is not None:
        return depth
    else:
        fixed = getattr(plan, "fixed_depth", None)
    if fixed is None:
        return depth
    return min(depth, int(fixed) + 1)


# Values of the two stop-rule ablation switches. Startup rejects any other
# value, so a typo or ``on`` cannot silently run the default rule.
SWITCH_ON = frozenset({"1", "true", "yes", "y"})
SWITCH_OFF = frozenset({"", "0", "false", "no", "n"})
STOP_RULE_SWITCHES = (
    "SGLANG_CLEAR_STOP_PRESET_K",
    "SGLANG_CLEAR_GROUP_SELECT",
    "SGLANG_CLEAR_W_PGC",
    "SGLANG_CLEAR_W_CPG",
)


def stop_at_preset_k() -> bool:
    """``SGLANG_CLEAR_STOP_PRESET_K=1``: judge continuation at the plan's K only.

    The plan's K is the covered flat tier. The final K is still chosen over
    every tier after growth stops. Ablation of the joint stop and K rule.
    Default off.
    """
    value = os.environ.get("SGLANG_CLEAR_STOP_PRESET_K", "")
    return value.strip().lower() in SWITCH_ON


REMOVED_WHOLE_BATCH_ENV = "SGLANG_CLEAR_GROW_WHOLE_BATCH"


def group_select() -> bool:
    """``SGLANG_CLEAR_GROUP_SELECT=1``: choose a subgroup of growing requests.

    By default every growing request continues, or none: a draft layer costs
    about the same for two requests as for four, so dropping one saves little
    and stops it for the rest of the round. This switch restores the ranked
    subgroup rule as an ablation. Default off.
    """
    value = os.environ.get("SGLANG_CLEAR_GROUP_SELECT", "")
    return value.strip().lower() in SWITCH_ON


def price_scale() -> float:
    """``SGLANG_CLEAR_PRICE_SCALE``: decisions use rho times the measured price.

    Unset is 1. Theta itself keeps its online update. A value that is not a
    finite number above 0 raises ``ValueError``; startup checks it once.
    """
    raw = os.environ.get("SGLANG_CLEAR_PRICE_SCALE", "").strip()
    if not raw:
        return 1.0
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"SGLANG_CLEAR_PRICE_SCALE must be > 0, got {raw!r}.")
    return value


def _scaled_price(price: Optional[float]) -> Optional[float]:
    """The plan's decision price: rho times the measured theta, or None."""
    return None if price is None else float(price) * price_scale()


def h_curve_enabled() -> bool:
    """Prefix curve for H. ``SGLANG_CLEAR_H_CURVE=0`` keeps the bucket mean."""
    raw = os.environ.get("SGLANG_CLEAR_H_CURVE", "").strip()
    return raw != "0"


def hold_config(header) -> tuple:
    """``(cuda, axis, padding)`` of a Target header's verify replay.

    Only a CUDA header has one. Its axis is ``graph_capture_bs`` (what the
    runner really captured): empty when the Target runs without graphs, None
    when the header does not carry the list, as an older Target's does. The
    launch flag ``cuda_graph_bs`` is not used: the runner can capture other
    sizes. Any other header gives ``(False, None, True)``.
    """
    if not (
        isinstance(header, dict)
        and str(header.get("backend") or "").strip().lower() == "cuda"
    ):
        return (False, None, True)
    padding = header.get("disable_cuda_graph_padding") is not True
    if header.get("disable_cuda_graph") is True:
        return (True, (), padding)  # every verify runs eager
    raw = header.get("graph_capture_bs")
    if not isinstance(raw, (list, tuple)) or not raw:
        return (True, None, padding)
    sizes = set()
    for item in raw:
        if type(item) is not int or item <= 0:
            return (True, None, padding)
        sizes.add(int(item))
    return (True, tuple(sorted(sizes)), padding)


def _graph_rows(config: tuple, batch: int) -> Optional[int]:
    """Rows of the graph ``batch`` replays under ``config``, None if it cannot.

    None is an eager batch (above every captured size, or not captured with
    padding off) or a CUDA header without its capture list.
    """
    cuda, axis, padding = config
    if not cuda or axis is None:
        return None
    size = max(int(batch), 1)
    if not padding:
        return size if size in axis else None
    for item in axis:
        if int(item) >= size:
            return int(item)
    return None


def set_hold_axis(header) -> bool:
    """Choose the H model from the Target header. True when it changed.

    A CUDA Target runs Triton verify attention over each request's own
    prefix, so H follows the prefix sum, not the longest prefix. Its x is the
    mean prefix per row of the captured graph the batch replays (b=3 replays
    the b=4 graph, so it divides by 4). Online, one level per batch is
    learned from every K and one offset per (batch, K) from that K only.
    ``SGLANG_CLEAR_H_CURVE=0`` only prices from the bucket cells; x and the
    graph map stay. A batch that runs eager has no H price. A CUDA header
    without its capture list keeps the bucket model on the largest prefix.
    Any other or missing header keeps the bucket model unchanged.

    A change clears the level and offsets here; ``clear_tree_fit`` rebuilds
    the H cells and anchors.
    """
    global _hold_cuda, _hold_axis, _hold_padding
    cuda, axis, padding = hold_config(header)
    if (cuda, axis, padding) == (_hold_cuda, _hold_axis, _hold_padding):
        return False
    _hold_cuda = cuda
    _hold_axis = axis
    _hold_padding = padding
    _hold_level.clear()
    _hold_cell.clear()
    _curve_cache.clear()
    if cuda and axis == ():
        label = "eager"  # no graphs: every batch is unpriced
    elif _cuda_graph_known():
        label = "mean_prefix"
    else:
        label = "largest_prefix"
    logger.info(
        "[CLEAR] hold axis=%s graph_batches=%s padding=%s curve=%s",
        label,
        "unknown" if cuda and axis is None else ([] if axis is None else list(axis)),
        padding,
        "on" if h_curve_enabled() else "off (SGLANG_CLEAR_H_CURVE=0)",
    )
    return True


def _live_config() -> tuple:
    return (_hold_cuda, _hold_axis, _hold_padding)


def _cuda_graph_known() -> bool:
    """A CUDA Target whose header lists its captured graphs."""
    return _hold_cuda and _hold_axis is not None


def _graph_model_on() -> bool:
    return _cuda_graph_known() and h_curve_enabled()


def hold_graph_batch(batch: int) -> Optional[int]:
    """The captured graph batch that ``batch`` replays, or None.

    None when it runs eager or the CUDA header does not list its graphs,
    and off a CUDA Target.
    """
    return _graph_rows(_live_config(), batch)


def _cuda_eager(batch: int) -> bool:
    """A CUDA batch known to verify eager: it gets no H price."""
    return _cuda_graph_known() and hold_graph_batch(batch) is None


def hold_epoch() -> int:
    return _hold_epoch


def bump_hold_epoch() -> int:
    """Start a new H version: rounds opened before it write no H."""
    global _hold_epoch
    _hold_epoch += 1
    return _hold_epoch


def _anchor_key(batch: int, k: int) -> tuple:
    """Whose anchors price (batch, K) on a CUDA Target.

    A batch prefit ran keeps its own anchors: they were sampled on the graph
    it replays, at the same x. Any other batch borrows its graph batch's.
    """
    own = (int(batch), int(k))
    if _hold_anchors.get(own):
        return own
    graph = hold_graph_batch(batch)
    if graph is None:
        return own
    return (int(graph), int(k))


def hold_graph_map(batches, header=None) -> Optional[dict]:
    """``{b: graph batch or None}`` on a CUDA Target, else None.

    None for a batch marks it eager. The whole map is None off CUDA and for
    a CUDA header without its capture list. ``header`` reads that header
    instead of the live one. The curve switch does not change it.
    """
    config = _live_config() if header is None else hold_config(header)
    if not config[0] or config[1] is None:
        return None
    return {str(int(batch)): _graph_rows(config, int(batch)) for batch in batches}


def hold_x(batch: int, prefixes) -> int:
    """The x of the H curve for one round.

    The bucket model uses the largest committed prefix. A CUDA batch that
    replays a known graph uses the prefix sum over that graph's rows, with
    the curve on or off, so every CUDA fit file holds this x. An eager batch
    and a CUDA header without its capture list keep the largest prefix.
    """
    values = [int(value) for value in (prefixes or ())]
    if not values:
        return 0
    graph = hold_graph_batch(batch)
    if graph is None:
        return max(values)
    return int(round(sum(values) / float(graph)))


def _decayed_mean(state, prior: float) -> tuple:
    """``(mean, prefit share)`` of one forgetting mean shrunk to 0.

    The prior counts ``prior`` samples at 0 and loses a factor of the forget
    rate with each of the term's own samples.
    """
    if not state:
        return 0.0, 1.0
    weight, total, count = state
    gamma = 1.0 - 1.0 / HOLD_MEMORY
    held = float(prior) * (gamma ** int(count))
    denom = float(weight) + held
    if denom <= 0.0:
        return 0.0, 1.0
    return float(total) / denom, held / denom


def hold_state(batch: int, k: int) -> Optional[dict]:
    """The CUDA model's online terms for one (batch, K), or None.

    None as well when (batch, K) has no anchors: its price is a cell mean.
    An eager batch has none either.
    """
    if (
        not _graph_model_on()
        or hold_graph_batch(batch) is None
        or not _hold_anchors.get(_anchor_key(batch, k))
    ):
        return None
    level = _decayed_mean(_hold_level.get(int(batch)), HOLD_LEVEL_PRIOR)[0]
    cell, share = _decayed_mean(_hold_cell.get((int(batch), int(k))), HOLD_CELL_PRIOR)
    return {"level": level, "cell": cell, "prefit_share": share}


def _cuda_base(points: Sequence[tuple], ell: float) -> Optional[float]:
    """The CUDA prefix curve: ``_interp_anchor``, flat left of the first anchor.

    A prefix shorter than every prefit sample keeps the first anchor's H:
    the left segment's slope would reach below zero for a short prefix.
    """
    if points and float(ell) < float(points[0][0]):
        return float(points[0][1])
    return _interp_anchor(points, ell)


def _graph_point(batch: int, k: int, x: int) -> Optional[tuple]:
    """``(H, weight)`` before the K monotone pass, or None without anchors."""
    anchors = _hold_anchors.get(_anchor_key(batch, k))
    if not anchors:
        return None
    level = _decayed_mean(_hold_level.get(int(batch)), HOLD_LEVEL_PRIOR)[0]
    cell = _hold_cell.get((int(batch), int(k)))
    offset = _decayed_mean(cell, HOLD_CELL_PRIOR)[0]
    weight = 1.0 + (float(cell[0]) if cell else 0.0)
    return _cuda_base(anchors, x) + level + offset, weight


def round_buckets(max_ell: int, buckets: Sequence[int]) -> Dict[int, int]:
    """``{K: KV bucket}`` of one round. A K without a bucket is left out."""
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        smallest_bucket,
    )

    found = {}
    for k in VERIFY_KS:
        bucket = smallest_bucket(int(max_ell) + int(k) + 1, buckets)
        if bucket is not None:
            found[int(k)] = int(bucket)
    return found


def _graph_hold_curve(batch: int, x: int, bucket_of: Dict[int, int]) -> Dict[int, float]:
    """CUDA H for one round of one batch: non-decreasing in K and >= 0.

    ``bucket_of`` is each K's own KV bucket this round. A K whose graph
    batch has prefit anchors is its curve at ``x`` plus the batch level and
    its offset. A K without them (a batch above every prefit batch, or a
    captured size prefit did not run) is its own bucket cell's mean, priced
    once that cell has a sample. A K without a bucket has no price. All of
    them go through one monotone pass, so every K of the round sees the same
    curve whatever order they are asked in; the pass runs on the raw values
    and the floor at 0 comes after it.
    """
    key = (int(batch), "graph")
    tag = (int(x), tuple(sorted((int(k), int(b)) for k, b in bucket_of.items())))
    cached = _curve_cache.get(key)
    if isinstance(cached, dict) and tag in cached:
        return cached[tag]
    points = []
    for k in VERIFY_KS:
        bucket = bucket_of.get(int(k))
        if bucket is None:
            continue
        found = _graph_point(batch, k, tag[0])
        if found is not None:
            points.append((int(k), found[0], found[1]))
            continue
        kept = _steady_verify_samples(_clock.get((int(batch), int(k), int(bucket))) or ())
        if kept:
            points.append((int(k), sum(kept) / float(len(kept)), float(len(kept))))
    fitted = {k: max(0.0, value) for k, value in _pava(points).items()}
    # One round shape per batch at a time: a round asks for it many times.
    _curve_cache[key] = {tag: fitted}
    return fitted


def _observe_graph_hold(batch: int, k: int, ms: float, x: int) -> None:
    """One CUDA H sample: update the batch level and this K's offset."""
    if hold_graph_batch(batch) is None:
        return
    anchors = _hold_anchors.get(_anchor_key(batch, k))
    if not anchors:
        return
    base = _cuda_base(anchors, int(x))
    level = _decayed_mean(_hold_level.get(int(batch)), HOLD_LEVEL_PRIOR)[0]
    offset = _decayed_mean(_hold_cell.get((int(batch), int(k))), HOLD_CELL_PRIOR)[0]
    predicted = base + level + offset
    # A sample above 1.5 times the price is clipped there, not dropped: a
    # dropped one never moves the price, so a lasting step up would lock out.
    # The price is the raw one, not the quote floored at 0; when online terms
    # pushed it to 0 or below, the curve itself (a measured H, so > 0) bounds
    # the sample instead.
    value = float(ms)
    ref = predicted if predicted > 0.0 else base
    if ref > 0.0 and value > 1.5 * ref:
        value = 1.5 * ref
    residual = value - base
    gamma = 1.0 - 1.0 / HOLD_MEMORY
    for state, value in (
        (_hold_level.setdefault(int(batch), [0.0, 0.0, 0]), residual),
        (_hold_cell.setdefault((int(batch), int(k)), [0.0, 0.0, 0]), residual - level),
    ):
        state[0] = gamma * float(state[0]) + 1.0
        state[1] = gamma * float(state[1]) + float(value)
        state[2] = int(state[2]) + 1
    _curve_cache.pop((int(batch), "graph"), None)


def observe_verify(
    batch: int,
    k: int,
    bucket: Optional[int],
    ms: float,
    ell: Optional[int] = None,
) -> None:
    """One H sample. Eager and over-bucket rows are not recorded.

    Each cell keeps the latest ``VERIFY_WINDOW`` samples. One sample is enough
    to use that cell. ``ell`` is the round's ``hold_x``; the Target device
    fit passes none. The name stays ``observe_verify`` so the Target device
    fit can keep calling it; that process does not choose K. With a CUDA
    Target the same sample also updates the batch level and the (batch, K)
    offset; the bucket cells stay for the prefit write and the K probes.
    """
    if int(k) not in VERIFY_KS or bucket is None or ms is None:
        return
    key = (int(batch), int(k), int(bucket))
    rows = _clock.setdefault(key, [])
    ells = _clock_ell.setdefault(key, [])
    res = _clock_res.setdefault(key, [])
    # A cell installed without prefixes gets placeholders, so all stay aligned.
    if len(ells) < len(rows):
        ells[:0] = [None] * (len(rows) - len(ells))
    if len(res) < len(rows):
        res[:0] = [None] * (len(rows) - len(res))
    rows.append(float(ms))
    ells.append(None if ell is None else int(ell))
    res.append(_residual(batch, k, ms, ell))
    if len(rows) > VERIFY_WINDOW:
        del rows[:-VERIFY_WINDOW]
    for parallel in (ells, res):
        if len(parallel) > len(rows):
            del parallel[: len(parallel) - len(rows)]
    _offset_cache.pop(key, None)
    _curve_cache.pop((int(batch), int(bucket)), None)
    _curve_cache.pop((int(batch), "graph"), None)  # cell means back K without anchors
    if ell is not None and _graph_model_on():
        _observe_graph_hold(int(batch), int(k), float(ms), int(ell))


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    mid = count // 2
    if count % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _steady_verify_samples(rows: Sequence[float]) -> list:
    """Drop samples above 1.5 times the median, then average the rest.

    Two samples use the smaller one as the median, so one spike cannot hide
    inside the comparison. A single sample is kept as it is.
    """
    return [value for value, _tag in _steady_pairs(rows, [None] * len(rows))]


def _steady_pairs(rows: Sequence[float], tags: Sequence) -> list:
    """``_steady_verify_samples`` that keeps each value's tag beside it."""
    kept = [(float(value), tag) for value, tag in zip(rows, tags)]
    if len(kept) < 2:
        return kept
    values = [value for value, _tag in kept]
    center = min(values) if len(values) == 2 else _median(values)
    filtered = [pair for pair in kept if pair[0] <= center * 1.5]
    return filtered or kept


def _pava(points: Sequence[tuple]) -> Dict[int, float]:
    """Weighted isotonic regression, non-decreasing in K.

    Each point is ``(k, value, weight)``. Adjacent violators merge into the
    weighted mean of the block.
    """
    stack = []
    for k, value, weight in points:
        stack.append([[int(k)], float(value), float(weight)])
        while len(stack) >= 2 and stack[-2][1] > stack[-1][1] + 1e-12:
            right = stack.pop()
            left = stack.pop()
            total = left[2] + right[2]
            if total <= 0:
                merged = right[1]
                total = 1.0
            else:
                merged = (left[1] * left[2] + right[1] * right[2]) / total
            stack.append([left[0] + right[0], merged, total])
    fitted = {}
    for ks, value, _weight in stack:
        for key in ks:
            fitted[int(key)] = float(value)
    return fitted


def _interp_anchor(points: Sequence[tuple], ell: float) -> Optional[float]:
    """H on the prefix curve through ``(ell, H)`` anchors sorted by ell.

    Inside the anchors this is linear interpolation. Past either end it uses
    that end's segment slope, floored at zero. One anchor is a constant.
    """
    if not points:
        return None
    if len(points) == 1:
        return float(points[0][1])
    x = float(ell)
    if x <= float(points[0][0]):
        (x0, y0), (x1, y1) = points[0], points[1]
        slope = (float(y1) - float(y0)) / (float(x1) - float(x0))
        return float(y0) - max(0.0, slope) * (float(x0) - x)
    if x >= float(points[-1][0]):
        (x0, y0), (x1, y1) = points[-2], points[-1]
        slope = (float(y1) - float(y0)) / (float(x1) - float(x0))
        return float(y1) + max(0.0, slope) * (x - float(x1))
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if float(x0) <= x <= float(x1):
            return float(y0) + (float(y1) - float(y0)) * (x - float(x0)) / (
                float(x1) - float(x0)
            )
    return None


def _build_anchors(rows) -> Dict[tuple, list]:
    """One ``(mean ell, steady H)`` anchor per installed cell, grouped by (b, K).

    Rows without a full ``ells`` list give no anchor. Anchors that share a
    prefix are averaged so interpolation never divides by zero.
    """
    grouped: Dict[tuple, Dict[float, list]] = {}
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        samples = row.get("samples_ms")
        ells = row.get("ells")
        if (
            not isinstance(samples, list)
            or not samples
            or not isinstance(ells, list)
            or len(ells) != len(samples)
            or any(value is None for value in ells)
        ):
            continue
        kept = _steady_pairs(samples, ells)
        hold = sum(value for value, _ell in kept) / float(len(kept))
        ell = sum(float(tag) for _value, tag in kept) / float(len(kept))
        key = (int(row["b"]), int(row["k"]))
        grouped.setdefault(key, {}).setdefault(round(ell, 6), []).append(hold)
    anchors = {}
    for key, by_ell in grouped.items():
        anchors[key] = [
            (float(ell), sum(values) / float(len(values)))
            for ell, values in sorted(by_ell.items())
        ]
    return anchors


def _residual(batch: int, k: int, ms: float, ell: Optional[int]) -> Optional[float]:
    """H minus the (b, K) curve at ``ell``, or None without anchors or ell."""
    if ell is None:
        return None
    anchors = _hold_anchors.get((int(batch), int(k)))
    if not anchors:
        return None
    base = _cuda_base if _graph_model_on() else _interp_anchor
    return float(ms) - base(anchors, ell)


def _cell_offset(batch: int, k: int, bucket: int) -> tuple:
    """Mean residual over this cell's steady samples that have one.

    The spike filter runs on the raw H, as for the cell mean. Returns
    ``(offset, weight)``. A cell with no such sample has offset 0 and weight
    1, so the curve alone prices it. Cached until the cell gets a sample.
    """
    key = (int(batch), int(k), int(bucket))
    cached = _offset_cache.get(key)
    if cached is not None:
        return cached
    rows = _clock.get(key) or []
    res = _clock_res.get(key) or []
    if len(res) < len(rows):
        res = [None] * (len(rows) - len(res)) + list(res)
    kept = [
        value
        for _ms, value in _steady_pairs(rows, res[-len(rows) :] if rows else [])
        if value is not None
    ]
    if kept:
        found = (sum(kept) / float(len(kept)), float(len(kept)))
    else:
        found = (0.0, 1.0)
    _offset_cache[key] = found
    return found


def _hold_curve(
    batch: int,
    bucket: int,
    ell: Optional[int] = None,
    bucket_of: Optional[Dict[int, int]] = None,
) -> Dict[int, float]:
    """Robust H for one (batch, bucket), forced non-decreasing in K.

    A K is priced only when its own cell has a sample. Without ``ell`` (or
    with the curve switched off) each K is its cell's robust mean. With
    ``ell``, a K that has prefit anchors is its prefix curve at ``ell`` plus
    the cell's online offset; a K without anchors keeps its cell mean.
    A CUDA Target with ``ell`` (its ``hold_x``) goes to
    ``_graph_hold_curve`` with each K's own bucket from ``bucket_of``
    (``round_buckets``); without it every K reads ``bucket``. A CUDA batch
    that runs eager has no price, with the curve on or off.
    """
    if _cuda_eager(batch):
        return {}
    if ell is not None and _graph_model_on():
        per_k = (
            {int(k): int(b) for k, b in bucket_of.items()}
            if bucket_of is not None
            else {int(k): int(bucket) for k in VERIFY_KS}
        )
        return _graph_hold_curve(int(batch), int(ell), per_k)
    use_curve = ell is not None and h_curve_enabled() and bool(_hold_anchors)
    tag = int(ell) if use_curve else None
    key = (int(batch), int(bucket))
    cached = _curve_cache.get(key)
    if isinstance(cached, dict) and tag in cached:
        return cached[tag]
    points = []
    for k in VERIFY_KS:
        rows = _clock.get((int(batch), int(k), int(bucket)))
        if not rows:
            continue
        anchors = _hold_anchors.get((int(batch), int(k))) if use_curve else None
        if anchors:
            offset, weight = _cell_offset(batch, k, bucket)
            points.append((int(k), _interp_anchor(anchors, tag) + offset, weight))
            continue
        kept = _steady_verify_samples(rows)
        if not kept:
            continue
        points.append((int(k), sum(kept) / float(len(kept)), float(len(kept))))
    fitted = _pava(points)
    entry = cached if isinstance(cached, dict) else {}
    if tag is not None:
        # One prefix per (batch, bucket): a round asks for one ell many times.
        for old in [item for item in entry if item is not None]:
            del entry[old]
    entry[tag] = fitted
    _curve_cache[key] = entry
    return fitted


def predict_hold_ms(
    batch: int,
    k: int,
    bucket: Optional[int],
    ell: Optional[int] = None,
    bucket_of: Optional[Dict[int, int]] = None,
) -> Optional[float]:
    """Isotonic H for this cell, or None when the K has no price.

    ``ell`` is the round's ``hold_x``: the largest committed prefix, or on a
    CUDA Target the mean prefix per captured graph row. ``bucket_of`` is
    the round's ``{K: bucket}`` (``round_buckets``); the CUDA curve prices
    every K of the round in one pass on it. The bucket model ignores it.
    """
    if bucket is None:
        return None
    return _hold_curve(int(batch), int(bucket), ell, bucket_of).get(int(k))


def _fit_q_line(points: Sequence[tuple]) -> tuple:
    """Intercept and slope for kept ``(k, ms)`` points. Ridge is ``Q_RIDGE``."""
    count = float(len(points))
    sum_k = 0.0
    sum_k2 = 0.0
    sum_y = 0.0
    sum_ky = 0.0
    for k, ms in points:
        value = float(k)
        measured = float(ms)
        sum_k += value
        sum_k2 += value * value
        sum_y += measured
        sum_ky += value * measured
    det = (count + Q_RIDGE[0]) * (sum_k2 + Q_RIDGE[1]) - sum_k * sum_k
    if abs(det) < 1e-12:
        return 0.0, 0.0
    intercept = ((sum_y * (sum_k2 + Q_RIDGE[1])) - (sum_k * sum_ky)) / det
    slope = (((count + Q_RIDGE[0]) * sum_ky) - (sum_k * sum_y)) / det
    return float(intercept), float(slope)


def _q_kept(batch: int) -> list:
    """Raw Q samples for one batch, filtered inside each K."""
    kept = []
    for k in VERIFY_KS:
        rows = _q_raw.get((int(batch), int(k)))
        if not rows:
            continue
        for ms in _steady_verify_samples(rows):
            kept.append((int(k), float(ms)))
    return kept


def observe_q(batch: int, k: int, ms: float) -> None:
    k = int(k)
    if k not in VERIFY_KS or ms is None:
        return
    batch = int(batch)
    window = _q_raw.setdefault((batch, k), deque(maxlen=Q_RES_WINDOW))
    window.append(float(ms))
    kept = _q_kept(batch)
    _, slope = _fit_q_line(kept)
    residuals = [sample_ms - slope * float(sample_k) for sample_k, sample_ms in kept]
    _q_coefficients[batch] = (_median(residuals), slope)


def predict_q_ms(batch: int, k: int) -> float:
    line = _q_coefficients.get(int(batch))
    if line is None:
        return 0.0
    residual_median, slope = line
    return float(residual_median + slope * int(k))


def predict_verify_ms(
    batch: int,
    k: int,
    bucket: Optional[int],
    ell: Optional[int] = None,
    bucket_of: Optional[Dict[int, int]] = None,
) -> Optional[float]:
    """H plus Q for this cell.

    A tier is usable only when its own ``(batch, K, bucket)`` H cell has a
    sample. An empty Q fit adds nothing, so a constant network delay that
    has not been seen yet does not change the ranking. ``ell`` is the
    round's ``hold_x``; ``bucket_of`` as in ``predict_hold_ms``.
    """
    hold = predict_hold_ms(batch, k, bucket, ell, bucket_of)
    if hold is None:
        return None
    return float(hold) + predict_q_ms(batch, k)


def replace_hold_cells(rows) -> None:
    """Install saved H samples and rebuild the prefix anchors from them.

    Later ``observe_verify`` calls extend the cells. Anchors stay fixed
    until the next install. Anchors are built first so each installed
    sample gets its residual.
    """
    _clock.clear()
    _clock_ell.clear()
    _clock_res.clear()
    _offset_cache.clear()
    _curve_cache.clear()
    _hold_level.clear()
    _hold_cell.clear()
    _hold_anchors.clear()
    _hold_anchors.update(_build_anchors(rows))
    _hold_prefit_n.clear()
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        samples = row.get("samples_ms")
        ells = row.get("ells")
        # Count only the rows ``_build_anchors`` turned into anchors.
        if (
            isinstance(samples, list)
            and samples
            and isinstance(ells, list)
            and len(ells) == len(samples)
            and all(value is not None for value in ells)
        ):
            key = (int(row["b"]), int(row["k"]))
            _hold_prefit_n[key] = _hold_prefit_n.get(key, 0) + len(samples)
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        samples = row.get("samples_ms")
        if not isinstance(samples, list) or not samples:
            continue
        key = (int(row["b"]), int(row["k"]), int(row["bucket"]))
        ells = row.get("ells")
        if not isinstance(ells, list) or len(ells) != len(samples):
            ells = [None] * len(samples)
        values = [float(value) for value in samples][-VERIFY_WINDOW:]
        prefixes = [None if value is None else int(value) for value in ells][
            -VERIFY_WINDOW:
        ]
        _clock[key] = values
        _clock_ell[key] = prefixes
        _clock_res[key] = [
            _residual(key[0], key[1], value, prefix)
            for value, prefix in zip(values, prefixes)
        ]
    logger.info(
        "[CLEAR] hold anchors installed cells=%d curves=%d curve=%s",
        len(_clock),
        len(_hold_anchors),
        "on" if h_curve_enabled() else "off",
    )


def export_hold_cells() -> list:
    """H cells in stable order, for the one prefit write."""
    rows = []
    for key in sorted(_clock):
        samples = _clock.get(key) or []
        if not samples:
            continue
        batch, k, bucket = key
        ells = list(_clock_ell.get(key) or [])
        if len(ells) < len(samples):
            ells = [None] * (len(samples) - len(ells)) + ells
        rows.append(
            {
                "b": int(batch),
                "k": int(k),
                "bucket": int(bucket),
                "samples_ms": [float(value) for value in samples],
                "ells": [
                    None if value is None else int(value)
                    for value in ells[-len(samples) :]
                ],
            }
        )
    return rows


def _observe_price_into(counts, tokens_ema, ms_ema, batch, tokens, ms) -> bool:
    """One EMA step. The first sample uses step 1; later steps stay at least 0.05."""
    if ms is None or float(ms) <= 0 or tokens is None or float(tokens) < 0:
        return False
    key = int(batch)
    if key < 1:
        return False
    count = int(counts.get(key, 0)) + 1
    step = max(PRICE_EMA_FLOOR, 1.0 / float(count))
    counts[key] = count
    tokens_ema[key] = (1.0 - step) * float(tokens_ema.get(key, 0.0)) + step * float(
        tokens
    )
    ms_ema[key] = (1.0 - step) * float(ms_ema.get(key, 0.0)) + step * float(ms)
    return True


def _raw_theta(counts, tokens_ema, ms_ema, batch: int) -> Optional[float]:
    key = int(batch)
    spent = float(ms_ema.get(key, 0.0))
    if int(counts.get(key, 0)) <= 0 or spent <= 0:
        return None
    return float(tokens_ema[key]) / spent


def _price_prior(counts, tokens_ema, ms_ema, batch: int) -> Optional[float]:
    """log Θ = α + β·log b from the other batch sizes. One neighbor scales by b/b′."""
    if int(batch) < 1:
        return None
    usable = []
    for key in counts:
        if int(key) == int(batch):
            continue
        raw = _raw_theta(counts, tokens_ema, ms_ema, int(key))
        if raw is None or raw <= 0:
            continue
        usable.append((int(key), float(raw)))
    if not usable:
        return None
    if len(usable) == 1:
        other_b, other_theta = usable[0]
        return other_theta * (float(batch) / float(other_b))
    xs = [math.log(float(other_b)) for other_b, _theta in usable]
    ys = [math.log(other_theta) for _other_b, other_theta in usable]
    mean_x = sum(xs) / float(len(xs))
    mean_y = sum(ys) / float(len(ys))
    var_x = sum((item - mean_x) ** 2 for item in xs)
    if var_x <= 0:
        return None
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = cov / var_x
    intercept = mean_y - slope * mean_x
    return math.exp(intercept + slope * math.log(float(batch)))


def _theta_from(counts, tokens_ema, ms_ema, batch: int) -> Optional[float]:
    raw = _raw_theta(counts, tokens_ema, ms_ema, batch)
    prior = _price_prior(counts, tokens_ema, ms_ema, batch)
    if raw is None and prior is None:
        return None
    if raw is None:
        return prior
    if prior is None:
        return raw
    count = float(counts.get(int(batch), 0))
    weight = count / (count + PRICE_PRIOR_N0)
    return weight * raw + (1.0 - weight) * prior


def observe_price(batch: int, tokens: float, ms: float) -> None:
    """One clean decode round updates this batch size's token and time EMAs."""
    _observe_price_into(_price_n, _price_tok, _price_ms, batch, tokens, ms)


def theta(batch: int) -> Optional[float]:
    """Pure-decode tokens per millisecond, blended with the other-batch prior."""
    return _theta_from(_price_n, _price_tok, _price_ms, int(batch))


def observe_seed(batch: int, ms: Optional[float]) -> None:
    """One clean round's receive-to-first-layer time. Same step rule as Θ."""
    if ms is None or float(ms) < 0.0:
        return
    key = int(batch)
    if key < 1:
        return
    count = int(_seed_n.get(key, 0)) + 1
    step = max(PRICE_EMA_FLOOR, 1.0 / float(count))
    _seed_n[key] = count
    _seed_ms[key] = (1.0 - step) * float(_seed_ms.get(key, 0.0)) + step * float(ms)


def seed_estimate(batch: int) -> Optional[float]:
    """Recent seed time for this batch size, or None before a clean round."""
    key = int(batch)
    if int(_seed_n.get(key, 0)) <= 0:
        return None
    return float(_seed_ms[key])


def compare_price(rounds, gaps) -> Dict[int, dict]:
    """Replay both price estimates. This does not change the SR protocol.

    Dropping a round uses only ``price_kept`` samples. Subtracting the period
    adds PREFILL and new-request rounds after removing the matched Target
    PREFILL, and adds a round that only followed idle. FINISH and ABORT stay
    out of both. Alignment is ``rpc_seq``, not the wall clock.
    """
    gap_wall = {}
    for gap in list(gaps or []):
        if not isinstance(gap, dict):
            continue
        seq = gap.get("rpc_seq")
        wall = gap.get("wall_us")
        if seq is None or wall is None:
            continue
        gap_wall[int(seq)] = gap_wall.get(int(seq), 0) + int(wall)
    dropped_n: Dict[int, int] = {}
    dropped_tok: Dict[int, float] = {}
    dropped_ms: Dict[int, float] = {}
    deducted_n: Dict[int, int] = {}
    deducted_tok: Dict[int, float] = {}
    deducted_ms: Dict[int, float] = {}
    seen = set()
    for record in list(rounds or []):
        if not isinstance(record, dict):
            continue
        tokens = record.get("price_tokens")
        spent = record.get("price_ms")
        if tokens is None or spent is None:
            continue
        batch = int(record.get("b", 0) or 0)
        if batch < 1:
            continue
        seen.add(batch)
        reasons = {str(item) for item in (record.get("exclude_reason") or [])}
        if record.get("price_kept"):
            _observe_price_into(
                dropped_n, dropped_tok, dropped_ms, batch, tokens, spent
            )
            _observe_price_into(
                deducted_n, deducted_tok, deducted_ms, batch, tokens, spent
            )
            continue
        if reasons.intersection(("finish", "abort")):
            continue
        if "prefill" in reasons or "new_rid" in reasons:
            matched = 0
            for seq in list(record.get("gap_rpc") or []):
                matched += int(gap_wall.get(int(seq), 0))
            adjusted = float(spent) - matched / 1000.0
            if adjusted <= 0:
                continue
            _observe_price_into(
                deducted_n, deducted_tok, deducted_ms, batch, tokens, adjusted
            )
            continue
        if "idle_start" in reasons:
            _observe_price_into(
                deducted_n, deducted_tok, deducted_ms, batch, tokens, spent
            )
    report = {}
    for batch in sorted(seen):
        discard = _theta_from(dropped_n, dropped_tok, dropped_ms, batch)
        deduct = _theta_from(deducted_n, deducted_tok, deducted_ms, batch)
        relative = None
        if discard not in (None, 0.0) and deduct is not None:
            relative = abs(float(discard) - float(deduct)) / abs(float(discard))
        report[int(batch)] = {
            "discard": discard,
            "deduct": deduct,
            "relative": relative,
        }
    return report


def accept_half_life() -> float:
    """Path mass after which an old accept weighs half. 0 keeps every round.

    ``SGLANG_CLEAR_ACCEPT_HALF_LIFE`` overrides the default; a value that is
    not a number keeps the default, and a value at or below 0 turns
    forgetting off.
    """
    raw = os.environ.get("SGLANG_CLEAR_ACCEPT_HALF_LIFE", "").strip()
    if not raw:
        return ACCEPT_HALF_LIFE
    try:
        value = float(raw)
    except ValueError:
        return ACCEPT_HALF_LIFE
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return value


def per_request_accept_enabled() -> bool:
    """``SGLANG_CLEAR_ACCEPT_PER_REQUEST=1`` shrinks each request toward the pool."""
    return os.environ.get("SGLANG_CLEAR_ACCEPT_PER_REQUEST", "").strip() == "1"


def accept_bin_width() -> float:
    """Tree-mass bin width of the accept ratio. 0 keeps one pooled ratio.

    ``SGLANG_CLEAR_ACCEPT_BIN_WIDTH`` overrides the default; a value that is
    not a number keeps the default, and a value at or below 0 turns the bins
    off.
    """
    raw = os.environ.get("SGLANG_CLEAR_ACCEPT_BIN_WIDTH", "").strip()
    if not raw:
        return ACCEPT_BIN_WIDTH
    try:
        value = float(raw)
    except ValueError:
        return ACCEPT_BIN_WIDTH
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return value


def accept_bins_active() -> bool:
    """True when ``accept_ratio`` reads a tree-mass bin for a given key."""
    return accept_bin_width() > 0 and not per_request_accept_enabled()


def tree_mass_key(ordered: Sequence[float]) -> float:
    """The mass a tree is binned by: its best nodes up to the largest verify tier.

    ``ordered`` is the tree's path scores in descending order. This is the
    largest ``mass_k`` the ledger logs for the tree.
    """
    cap = max(VERIFY_KS) if VERIFY_KS else len(ordered)
    return float(sum(float(value) for value in list(ordered)[: int(cap)]))


def _accept_bin(key: float, width: float) -> int:
    return int(math.floor(max(float(key), 0.0) / float(width)))


def observe_accept(
    rid: str, accepted: float, expected: float, key: Optional[float] = None
) -> None:
    """One settled round. ``expected`` is the path mass of the verified nodes.

    The pooled totals forget by path mass, so a batch round ages the pool as
    much as its mass says. Every tree-mass bin ages by the same factor, and
    the row then lands in the bin of ``key`` (``expected`` when None), so
    the bins sum to the totals. The request totals never forget; they only
    feed the per-request switch.
    """
    global _total_a, _total_e
    rid_key = str(rid)
    taken = max(float(accepted), 0.0)
    mass = max(float(expected), 0.0)
    if taken == 0.0 and mass == 0.0:
        return
    _sum_a[rid_key] = _sum_a.get(rid_key, 0.0) + taken
    _sum_e[rid_key] = _sum_e.get(rid_key, 0.0) + mass
    half_life = accept_half_life()
    if half_life > 0 and mass > 0:
        keep = 0.5 ** (mass / half_life)
        _total_a *= keep
        _total_e *= keep
        for index in _bin_a:
            _bin_a[index] *= keep
            _bin_e[index] *= keep
    _total_a += taken
    _total_e += mass
    width = accept_bin_width()
    if width > 0:
        index = _accept_bin(mass if key is None else key, width)
        _bin_a[index] = _bin_a.get(index, 0.0) + taken
        _bin_e[index] = _bin_e.get(index, 0.0) + mass


def pooled_accept_ratio() -> float:
    """Accepts over path mass across all requests, with a prior of 1.

    The prior weighs ``CALIBRATE_LAMBDA`` units of mass, so one early round
    with no accept does not drive the ratio to 0.
    """
    return (_total_a + CALIBRATE_LAMBDA) / (_total_e + CALIBRATE_LAMBDA)


def accept_ratio(rid: str, key: Optional[float] = None) -> float:
    """The accept ratio a request's path mass is scaled by.

    With a tree-mass ``key`` and the bins on, the ratio is the bin's pooled
    accepts over path mass, shrunk toward the pooled ratio with weight
    ``CALIBRATE_LAMBDA``; an empty bin gives the pooled ratio. Confident
    (high-mass) trees convert mass to accepts worse than uncertain ones, so
    one pooled ratio over-predicts the first and under-predicts the second
    (2026-11-28-b/c replay). Without a key, the pooled ratio.

    Measured per-request ratios differed by little more than sampling noise,
    and shrinking toward them predicted accepts worse than the pool. The
    per-request switch restores that shrink toward the pool and takes
    precedence over the bins.
    """
    global _bin_logged
    pooled = pooled_accept_ratio()
    if per_request_accept_enabled():
        rid_key = str(rid)
        taken = _sum_a.get(rid_key, 0.0)
        mass = _sum_e.get(rid_key, 0.0)
        return (taken + CALIBRATE_LAMBDA * pooled) / (mass + CALIBRATE_LAMBDA)
    if key is None:
        return pooled
    width = accept_bin_width()
    if width <= 0:
        return pooled
    if not _bin_logged:
        _bin_logged = True
        logger.info("[CLEAR] accept ratio binned by tree mass, width %s", width)
    index = _accept_bin(key, width)
    taken = _bin_a.get(index, 0.0)
    mass = _bin_e.get(index, 0.0)
    return (taken + CALIBRATE_LAMBDA * pooled) / (mass + CALIBRATE_LAMBDA)


def note_verified(
    rid: str,
    prefix: int,
    expected: float,
    depth: Optional[int] = None,
    key: Optional[float] = None,
) -> None:
    """Remember this round until the next packet reports how many tokens committed.

    ``depth`` is the written tree. Without it, a later prefix jump is not a
    target gap. ``key`` is the tree mass the accept ratio was looked up by;
    the settlement lands in that bin.
    """
    item = {"prefix": int(prefix), "e": float(expected)}
    if depth is not None:
        item["depth"] = int(depth)
    if key is not None:
        item["key"] = float(key)
    _pending[str(rid)] = item


def take_pending() -> Dict[str, dict]:
    """Detach the unsettled accept rows so a later close settles exactly these.

    The next round's ``note_verified`` then writes into an empty table.
    """
    taken = dict(_pending)
    _pending.clear()
    return taken


def defer_close_enabled() -> bool:
    """Close the previous round after the reply. ``SGLANG_CLEAR_DEFER_CLOSE=0`` keeps it at receive."""
    raw = os.environ.get("SGLANG_CLEAR_DEFER_CLOSE", "").strip()
    return raw != "0"


def target_gap_open(
    rids: Sequence[str],
    prefixes: Sequence[int],
    pending: Optional[Dict[str, dict]] = None,
) -> bool:
    """True when one noted request grew by more than its tree depth plus one.

    ``pending`` is a table from ``take_pending``; None reads the live one.
    """
    table = _pending if pending is None else pending
    found = {str(rid): int(prefix) for rid, prefix in zip(rids, prefixes)}
    for rid, item in table.items():
        if rid not in found or "depth" not in item:
            continue
        growth = int(found[rid]) - int(item["prefix"])
        if growth > int(item["depth"]) + 1:
            return True
    return False


def discard_pending(pending: Optional[Dict[str, dict]] = None) -> None:
    """Drop unsettled accept rows without writing them into c_i."""
    (_pending if pending is None else pending).clear()


def settle_verified(
    rids: Sequence[str],
    prefixes: Sequence[int],
    pending: Optional[Dict[str, dict]] = None,
) -> None:
    """Turn the pending path mass into an accept count. Missing requests drop.

    ``pending`` is a table from ``take_pending``; None settles the live one.
    """
    table = _pending if pending is None else pending
    found = {str(rid): int(prefix) for rid, prefix in zip(rids, prefixes)}
    for rid in list(table):
        item = table.pop(rid)
        if rid not in found:
            continue
        delta = int(found[rid]) - int(item["prefix"])
        observe_accept(rid, max(delta - 1, 0), float(item["e"]), key=item.get("key"))


def forget_request(rid: str) -> None:
    """Drop one request's accept totals. The pooled shrink target stays."""
    key = str(rid)
    _sum_a.pop(key, None)
    _sum_e.pop(key, None)
    _pending.pop(key, None)


def _warn_foreign_bucket(bucket: int) -> None:
    """One warning when a sample bucket is missing from the Draft list."""
    global _bucket_warned
    if _bucket_warned:
        return
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        runtime_kv_buckets,
    )

    if int(bucket) in {int(item) for item in runtime_kv_buckets()}:
        return
    _bucket_warned = True
    logger.warning(
        "[CLEAR] verify sample bucket %s is not in the Draft KV bucket list",
        int(bucket),
    )


def _tier_for_nodes(need: int, fitting: Sequence[int]) -> int:
    """Smallest tier that can hold ``need`` nodes, else the largest tier."""
    tiers = [int(k) for k in fitting]
    if not tiers:
        tiers = [int(k) for k in VERIFY_KS]
    enough = [k for k in tiers if k >= int(need)]
    if enough:
        return min(enough)
    return max(tiers)


def covering_k(width: int, max_depth: int, fitting: Sequence[int]) -> int:
    """Smallest tier that holds one full tree, else the largest fitting tier.

    A full tree has ``width * (max_depth - 1)`` nodes. The value rule does not
    look past this tier.
    """
    need = int(width) * max(int(max_depth) - 1, 0)
    return _tier_for_nodes(need, fitting)


def _round_max_depth(scheduler) -> Optional[int]:
    """This round's ``max_depth`` for the K cover; a fixed depth D lowers it to D+1."""
    args = getattr(scheduler, "server_args", None)
    depth = getattr(args, "clear_tree_max_depth", None)
    if depth is None:
        return None
    fixed = fixed_depth_from_env()
    if fixed is not None:
        return min(int(depth), int(fixed) + 1)
    return int(depth)


def _cover_for(width: int, max_depth: Optional[int], fitting: Sequence[int]) -> int:
    """Covering tier, or the largest fitting tier when depth is unknown."""
    tiers = [int(k) for k in fitting] or [int(k) for k in VERIFY_KS]
    if max_depth is None:
        return max(tiers)
    return covering_k(int(width), int(max_depth), tiers)


def _flat_locked_k(batch: int, max_ell: int, buckets: Sequence[int]) -> int:
    """Flat K when its bucket fits, else the largest K that fits."""
    preferred = int(flat_k(batch))
    fitting = [int(k) for k in fitting_ks(max_ell, buckets)]
    if preferred in fitting:
        return preferred
    return max(fitting)


def _covered_flat_k(
    batch: int, max_ell: int, buckets: Sequence[int], cover: int
) -> int:
    """Flat K inside ``cover``, else the largest fitting tier at or below it."""
    preferred = _flat_locked_k(batch, max_ell, buckets)
    fitting = [int(k) for k in fitting_ks(max_ell, buckets) if int(k) <= int(cover)]
    if int(preferred) in fitting:
        return int(preferred)
    if fitting:
        return max(fitting)
    return int(preferred)


def _probe_limit() -> int:
    """Probe rounds allowed so far: two per K tier, else one in EXPLORE_EVERY."""
    return max(PROBE_RUNS * len(VERIFY_KS), _rounds // EXPLORE_EVERY)


def _probe_rank(flat: int, k: int) -> tuple:
    """Log2 distance from the flat tier. A tie keeps the smaller K."""
    if int(flat) <= 0 or int(k) <= 0:
        return (0, int(k))
    return (abs(math.log2(float(k)) - math.log2(float(flat))), int(k))


def _take_probe(
    max_ell: int,
    buckets: Sequence[int],
    batch: int,
    cover: int,
    flat: int,
) -> Optional[int]:
    """Send the nearest K whose own cell still has fewer than two samples.

    The flat tier is not probed. Tiers above ``cover`` are not probed. A
    round that was excluded writes no sample, so the same cell is eligible
    again on the next round. On a CUDA Target a K with anchors at its graph
    batch is judged by ``_graph_probe_done`` instead of its KV bucket cell.
    A CUDA batch that runs eager is not probed: its samples are not kept.
    """
    global _probe_rounds
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        smallest_bucket,
    )

    if _cuda_eager(batch):
        return None
    ranked = sorted(
        (int(k) for k in VERIFY_KS if int(k) <= int(cover) and int(k) != int(flat)),
        key=lambda k: _probe_rank(flat, k),
    )
    for k in ranked:
        bucket = smallest_bucket(int(max_ell) + int(k) + 1, buckets)
        if bucket is None:
            continue
        done = _graph_probe_done(batch, k)
        if done is None:
            key = (int(batch), int(k), int(bucket))
            done = len(_clock.get(key, ())) >= PROBE_RUNS
        if done:
            continue
        _probe_rounds += 1
        return int(k)
    return None


def _graph_probe_done(batch: int, k: int) -> Optional[bool]:
    """CUDA probe rule for a K with anchors at its graph batch, else None.

    Its price needs no sample, so only a batch with its own anchors probes
    it, and only until prefit plus online samples reach ``PROBE_RUNS``: a
    prefit-covered (b, K) never probes. A batch that borrows a larger
    graph's anchors (b=3 on the b=4 graph) never probes it. A K
    without anchors keeps the bucket-cell rule, since its cell mean is its
    price.
    """
    if not _graph_model_on():
        return None
    owner = _anchor_key(batch, k)
    if not _hold_anchors.get(owner):
        return None
    if owner[0] != int(batch):
        return True
    cell = _hold_cell.get((int(batch), int(k)))
    online = int(cell[2]) if cell else 0
    return _hold_prefit_n.get((int(batch), int(k)), 0) + online >= PROBE_RUNS


def _note_members(reqs, token=None) -> None:
    """Keep the request sets of the latest three planned rounds.

    ``token`` is the packet's build token: a packet already recorded (its
    primary plan, then the batch-build fallback) counts once. Without a
    token every call records.
    """
    global _member_token
    if token is not None and token == _member_token:
        return
    _member_token = token
    _member_history.append(frozenset(str(getattr(req, "rid", "")) for req in reqs))
    del _member_history[:-3]


def _members_settled() -> bool:
    """True when the latest three planned rounds had the same requests.

    A round with a finish or a new request is excluded from H. Its request
    set differs from the round before, or the next round's does, so a CUDA
    probe waits two rounds after any change (2026-12-07-a: every excluded
    b=3 round, 4 of 289 clean ones).
    """
    return len(_member_history) == 3 and len(set(_member_history)) == 1


def fitting_ks(max_ell: int, buckets: Sequence[int]) -> list:
    """Captured K whose KV bucket exists. An empty result keeps the smallest K."""
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        smallest_bucket,
    )

    found = []
    for k in VERIFY_KS:
        if smallest_bucket(int(max_ell) + int(k) + 1, buckets) is not None:
            found.append(int(k))
    return found or [VERIFY_KS[0]]


class RoundPlan:
    """Stop and verify choice for the trees grown in this round."""

    # SMART comparison rule (clear_tree_smart.SmartRound), or None. A class
    # default too, so a plan built without __init__ reads None.
    smart = None
    w_pgc: Optional[WidthGain] = None
    # W-CPG: the gamma this whole round reads, or None when W-CPG is off.
    w_cpg_gamma: Optional[float] = None

    def __init__(
        self,
        *,
        width: int,
        k: int,
        use_tau: bool,
        locked_k: Optional[int],
        theta_value: Optional[float],
        layer_ms: Optional[float],
        max_ell: int,
        batch: int,
        buckets: Sequence[int],
        scheduler=None,
        hold_x: Optional[int] = None,
    ) -> None:
        self.width = int(width)
        self.k = int(k)
        self.use_tau = bool(use_tau)
        self.locked_k = None if locked_k is None else int(locked_k)
        self.theta_value = theta_value
        self.layer_ms = layer_ms
        self.max_ell = int(max_ell)
        # x of the H curve (``hold_x``); the bucket still comes from max_ell.
        self.hold_x = int(max_ell) if hold_x is None else int(hold_x)
        self.batch = int(batch)
        self.buckets = tuple(buckets)
        self._scheduler = scheduler
        self.cover_k = int(max(VERIFY_KS))
        self.fixed_depth = None
        self.prefit = None
        self._peers = []
        self._all = []
        self._at = None
        self._keep_ids = set()
        self._raw_gain: Dict[int, float] = {}
        # Log only: the gain ratio the layer decision read with each bound,
        # and per rid the (depth, raw, actual, ratio) rows the ratio observed.
        self._raw_gamma: Dict[int, float] = {}
        self._gain_obs: Dict[str, tuple] = {}
        self.top1_ema: Optional[Top1EMA] = None
        self.w_pgc_before: Optional[WidthGain] = None
        self._w_pgc_pending: Dict[int, tuple] = {}
        self._w_pgc_obs: list = []
        # W-CPG: (state, depth before growth, winning K) per grown tree.
        self._w_cpg_grown: list = []
        self._top1_trace: Optional[list] = None
        self._top1_k = 0
        self._top1_quoted_ks = ()
        self._score_cache: Dict[int, tuple] = {}
        self._frozen_k = None
        self._verify_quotes = None
        # Set only by clear_tree_smart.attach under SGLANG_CLEAR_SMART.
        self.smart = None

    @property
    def defer_finish(self) -> bool:
        """Cut every window after the round, so one K is used for all of them.

        A single request is cut where it stops, and single-request lookahead
        reads the window immediately. Group lookahead also defers and cuts once.
        Under the SMART rule every batch defers, so one tier covers all trees.
        """
        if self.smart is not None:
            return self.batch > 1
        return (
            self.batch > 1
            and not self.use_tau
            and self.locked_k is None
            and self.theta_value is not None
            and self.layer_ms is not None
        )

    def bind_states(self, states) -> None:
        """Every tree in the round, including one that later stops growing."""
        self._all = list(states)

    @policy_timed(stage="grow")
    def begin_layer(self, states) -> None:
        """The layer was just written. Judge these trees together."""
        self._peers = list(states)
        self._at = None
        self._keep_ids = set()
        # Stopped trees still contribute to J, but their layers no longer change.
        for state in self._peers:
            self._score_cache.pop(id(state), None)
        if self.smart is not None:
            # SMART judges in should_grow; ClearTree's gain bookkeeping would
            # only add to SMART's measured decision time.
            return
        if self.top1_ema is not None:
            self._top1_k = 0
            self._top1_quoted_ks = ()
        elif self.w_pgc is not None:
            self._note_w_pgc_layer(self._peers)
        elif self.w_cpg_gamma is None:
            self._note_layer_gain(self._peers)
        # W-CPG learns after the reply, from the final trees.

    def _record_w_cpg_growth(self, state, k) -> None:
        self._w_cpg_grown.append((state, int(state.depth), int(k)))

    def _record_w_pgc_growth(self, state, k, before, bound, ratio) -> None:
        self._w_pgc_pending[id(state)] = (int(state.depth), k, before, bound, ratio)

    def _note_w_pgc_layer(self, states) -> None:
        if not self._w_pgc_pending:
            return
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import FORGET

        actual, predicted, samples = self.w_pgc
        for state in states:
            pending = self._w_pgc_pending.pop(id(state), None)
            if pending is None:
                continue
            depth, k, before, bound, ratio = pending
            if int(state.depth) != depth + 1:
                continue
            _, ordered, _ = self._scores_for(state)
            after = 0.0
            for value in ordered[:k]:
                after += value
            delta = after - before
            actual = FORGET * actual + delta
            predicted = FORGET * predicted + bound
            samples += 1
            self._w_pgc_obs.append((str(state.rid), depth + 1, k, bound, delta, ratio))
        self._w_pgc_pending.clear()
        self.w_pgc = WidthGain(actual, predicted, samples)

    def observe_top1(self, state, top1) -> None:
        observation = self._update_top1(state, top1)
        if observation is not None:
            scores, start, cols, values, before = observation
            self._top1_trace.append(
                {
                    "rid": str(state.rid),
                    "depth": int(state.depth),
                    "k": self._top1_k,
                    "quoted_ks": self._top1_quoted_ks,
                    "path_scores": scores,
                    "layer_start": start,
                    "parents": [(col, values[col]) for col in cols],
                    "before": before,
                    "after": self.top1_ema,
                }
            )

    @policy_timed(stage="grow")
    def _update_top1(self, state, top1):
        if not self._top1_k:
            return None
        scores, ordered, latest = self._scores_for(state)
        cols = _top1_parent_cols(scores, ordered, latest, self._top1_k)
        values = top1.tolist() if cols else ()
        before = self.top1_ema
        p, samples = before
        for col in cols:
            p += (1 - TOP1_EMA_DECAY) * (values[col] - p)
        self.top1_ema = Top1EMA(p, samples + len(cols))
        if self._top1_trace is not None:
            return scores, len(scores) - len(latest), cols, values, before
        return None

    @property
    def learns_online(self) -> bool:
        return (
            self.top1_ema is not None
            or self.w_pgc is not None
            or self.w_cpg_gamma is not None
        )

    def stage_round_learning(self, rids) -> None:
        scheduler = self._scheduler
        if scheduler.tp_rank == 0:
            scheduler._clear_learning_pending = (
                scheduler._clear_build_token,
                scheduler._clear_replay_packet,
                tuple(rids),
                self,
            )

    def commit_round_learning(self) -> None:
        scheduler = self._scheduler
        ledger = getattr(scheduler, "_clear_ledger", None)
        rnd = getattr(ledger, "open", None)
        if self.w_cpg_gamma is not None:
            try:
                self._commit_w_cpg(rnd)
            except Exception as exc:
                # The post-reply work after settle must still run; the round
                # simply stays uncommitted and the width state is untouched.
                logger.warning("[CLEAR] W-CPG update skipped: %r", exc)
                if rnd is not None:
                    rnd.w_cpg = None
            return
        if self.w_pgc is not None:
            if not self._w_pgc_obs:
                return
            scheduler._clear_w_pgc[self.width] = self.w_pgc
            if rnd is not None:
                rnd.w_pgc = {
                    "width": self.width,
                    "before": self.w_pgc_before,
                    "after": self.w_pgc,
                    "observations": self._w_pgc_obs,
                }
            return
        scheduler._clear_top1_ema = self.top1_ema
        if rnd is not None:
            rnd.top1_ema_committed = True
            rnd.top1_ema = self.top1_ema
            trace = self._top1_trace
            if trace and trace[0]["before"].samples < self.top1_ema.samples:
                rnd.top1_ema_trace = trace
                self._scheduler._clear_top1_trace_left -= 1

    def _commit_w_cpg(self, rnd) -> None:
        """Fold this round's grown layers into the width state and solve once.

        Runs after the reply was sent. Layers go in depth order, then in batch
        order (the order of ``bind_states``), so the decay follows the build and
        does not depend on how a subgroup ranked its members. The fold works on
        a copy, so the stored state changes only when the whole round folds.
        """
        if not self._w_cpg_grown:
            return
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import FORGET

        scheduler = self._scheduler
        by_width = scheduler._clear_w_cpg
        stored = by_width.get(self.width)
        state_w = WidthPairs() if stored is None else stored.copy()
        gamma = float(self.w_cpg_gamma)
        rows = []
        traced = []
        scores_of = {}
        position = {id(state): i for i, state in enumerate(self._all)}
        unbound = len(position)
        order = sorted(
            range(len(self._w_cpg_grown)),
            key=lambda i: (
                self._w_cpg_grown[i][1],
                position.get(id(self._w_cpg_grown[i][0]), unbound),
                i,
            ),
        )
        before = state_w.summary()
        for index in order:
            state, depth, k = self._w_cpg_grown[index]
            scores = scores_of.get(id(state))
            if scores is None:
                scores = scores_of[id(state)] = _path_scores(state)
            width = len(scores) // int(state.depth) if scores else 0
            seen = _child_observation(scores, width, depth, k, gamma)
            if seen is None:
                continue
            delta, pairs, bound, predicted = seen
            state_w.observe(delta, pairs, FORGET)
            rid = str(getattr(state, "rid", ""))
            rows.append(
                [rid, depth + 1, k, bound, predicted, delta, gamma, len(pairs)]
            )
            traced.append([[a, b] for a, b in pairs])
        if not rows:
            return
        solved = state_w.solve()
        failed = not math.isfinite(solved)
        if not failed:
            state_w.gamma = min(1.0, solved)
        record = None
        if rnd is not None:
            record = {
                "width": self.width,
                "before": before,
                "after": state_w.summary(),
                "observations": rows,
            }
            if failed:
                record["solve_failed"] = True
            if getattr(scheduler, "_clear_w_cpg_trace_left", 0) > 0:
                record["pairs"] = traced
        # Everything that can fail is above: the stored state changes only here.
        by_width[self.width] = state_w
        scheduler._clear_w_cpg_gamma[self.width] = (state_w.gamma, state_w.n)
        if record is not None:
            if "pairs" in record:
                scheduler._clear_w_cpg_trace_left -= 1
            rnd.w_cpg = record

    def _scores_for(self, state):
        key = id(state)
        depth = int(getattr(state, "depth", 0) or 0)
        cached = self._score_cache.get(key)
        if cached is None or cached[0] is not state or cached[1] != depth:
            cached = (state, depth, _score_paths(state))
            self._score_cache[key] = cached
        return cached[2]

    def _note_layer_gain(self, states) -> None:
        """Compare the previous flat-K upper bound with this layer's mass.

        The stored prediction is the raw upper bound, before the ratio.
        Depth 1 only stores that bound for the next layer.
        """
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            FORGET,
        )

        k = int(flat_k(self.batch))
        stored = []
        for state in states:
            depth = int(getattr(state, "depth", 0) or 0)
            key = id(state)
            scores, ordered, latest = self._scores_for(state)
            if depth >= 2 and key in self._raw_gain:
                actual = (
                    float(sum(ordered[:k])) - _prefix_mass(scores[: -len(latest)], k)
                    if scores and latest
                    else 0.0
                )
                _observe_gain(self._raw_gain[key], actual, FORGET)
                rid = getattr(state, "rid", None)
                if rid is not None:
                    row = (
                        depth,
                        float(self._raw_gain[key]),
                        float(actual),
                        self._raw_gamma.get(key),
                    )
                    self._gain_obs[str(rid)] = self._gain_obs.get(str(rid), ()) + (
                        row,
                    )
            self._raw_gain[key] = _raw_marginal_for(ordered, latest, k)
            stored.append(key)
        # Read after this layer's observations: the value the decision reads.
        ratio = gain_ratio()
        for key in stored:
            self._raw_gamma[key] = ratio

    @policy_timed(stage="grow")
    def should_grow(self, state) -> bool:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import depth_rule

        if self.fixed_depth is not None:
            cap = min(int(self.fixed_depth), int(state.config.max_depth) - 1)
            return int(state.depth) < cap
        if self.smart is not None:
            return self.smart.should_grow(state)
        if int(state.depth) >= int(state.config.max_depth) - 1:
            return False
        if self.use_tau or self.theta_value is None or self.layer_ms is None:
            keep = int(self.k) if self.use_tau else None
            return depth_rule(state, keep)
        if self._at != int(state.depth):
            peers = list(self._peers or [state])
            eligible = [
                item
                for item in peers
                if int(item.depth) < int(item.config.max_depth) - 1
            ]
            self._keep_ids = {id(item) for item in self._choose_keep(eligible)}
            self._at = int(state.depth)
        return id(state) in self._keep_ids

    @policy_timed(stage="final_k")
    def verify_k(self, state) -> int:
        if self._frozen_k is not None:
            return int(self._frozen_k)
        if self.smart is not None:
            return self.smart.verify_k(self._all or self._peers or [state])
        if self.locked_k is not None:
            return int(self.locked_k)
        if self.use_tau:
            return int(self.k)
        return self._select(self._all or self._peers or [state])

    @policy_timed(stage="final_k")
    def freeze_k(self, states) -> int:
        """One verify count for every tree, chosen after growth has stopped."""
        if self.smart is not None:
            chosen = self.smart.verify_k(list(states))
        else:
            chosen = self._select(list(states))
        self._frozen_k = int(chosen)
        return int(self._frozen_k)

    def verify_nodes(self, state):
        """The SMART rule's kept nodes for ``finish``, or None for the top-K cut."""
        if self.smart is None:
            return None
        return self.smart.verify_nodes(state)

    def note(self, state, keep, verify=None) -> None:
        """Record path mass for the K already chosen for this cut.

        ``verify`` is the window ``finish`` cut. It only feeds the ``d_round``
        diagnostics (accepted-path ranks, mass per tier, the K quotes); the
        ranks and sums are computed when the round closes, not here.
        """
        rid = getattr(state, "rid", None)
        if rid is None:
            return
        stored = getattr(self._scheduler, "_clear_target_prefix", None) or {}
        key = str(rid)
        if key in stored:
            prefix = int(stored[key])
        elif getattr(state, "prefix", None) is not None:
            prefix = int(state.prefix)
        else:
            return
        scores, ordered, _ = self._scores_for(state)
        if self.smart is not None:
            # The SMART window is its kept set, not the top-K.
            mass = float(self.smart.window_mass(state))
        else:
            mass = float(sum(ordered[: int(keep)]))
        bin_key = tree_mass_key(ordered)
        note_verified(key, prefix, mass, int(state.depth), key=bin_key)
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            note_round_expect,
        )

        detail = self._expect_detail(state, scores, ordered, verify, keep=keep)
        if detail is not None:
            # Only rounds whose c came from a bin carry the key.
            detail["c_key"] = bin_key if accept_bins_active() else None
        note_round_expect(
            self._scheduler,
            key,
            accept_ratio(key, bin_key),
            mass,
            int(state.depth),
            detail=detail,
        )

    def _depth_cap(self, state) -> Optional[int]:
        """Depth no decision grows past: ``max_depth - 1``, or less under a fixed depth.

        A prefit round's planned depth is not clamped here, so its logs keep
        ``max_depth - 1`` as before. A plan without the attribute is the
        online depth, the same as an unset switch.
        """
        config = getattr(state, "config", None)
        max_depth = getattr(config, "max_depth", None)
        cap = None if max_depth is None else int(max_depth) - 1
        fixed = getattr(self, "fixed_depth", None)
        if fixed is None or getattr(self, "prefit", None) is not None:
            return cap
        fixed = int(fixed)
        return fixed if cap is None else min(cap, fixed)

    def _k_mode(self) -> str:
        """How this round's K was set. Only ``value`` chose K from J."""
        if getattr(self, "prefit", None) is not None:
            return "prefit"
        if getattr(self, "fallback", False):
            return "fallback"
        if getattr(self, "smart", None) is not None:
            return "smart"
        if getattr(self, "k_probe", False):
            return "probe"
        if locked_k_from_env() is not None:
            return "locked"
        if self.use_tau or self.locked_k is not None or self.theta_value is None:
            return "tau"
        return "value"

    def _expect_detail(
        self, state, scores, ordered, verify, keep=None
    ) -> Optional[dict]:
        """References for the post-close diagnostics, or None with the ledger off.

        Nothing is sorted or summed here. The K quotes are the entries the
        decisions already put on this round's table; missing tiers are not
        priced, so the table is not touched. ``keep`` is this tree's verify
        tier and ``gain_ratio`` the value its last stop decision read; the
        close prices the last and the next layer with them (``gain_last``,
        ``gain_next``). ``depth_cap`` is the depth no decision grows past.
        """
        if verify is None:
            return None
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            ledger_enabled,
        )

        if not ledger_enabled():
            return None
        try:
            mode = self._k_mode()
            quotes = None
            cover = None
            if mode == "value":
                table = self._verify_quotes or {}
                cover = int(self._actual_cover(self._all or [state]))
                quotes = {
                    int(k): float(v)
                    for k, v in table.items()
                    if v is not None and int(k) <= cover
                }
            config = getattr(state, "config", None)
            depth_cap = self._depth_cap(state)
            detail = {
                "scores": scores,
                "ordered": ordered,
                "width": int(getattr(config, "width", 0) or 0),
                "depth": int(getattr(state, "depth", 0) or 0),
                "keep": None if keep is None else int(keep),
                "gain_ratio": None if self.learns_online else float(gain_ratio()),
                "gain_obs": [
                    list(row)
                    for row in self._gain_obs.get(str(getattr(state, "rid", "")), ())
                ],
                "depth_cap": depth_cap,
                "verify": verify,
                "tree": getattr(state, "host_tree", None),
                "k_mode": mode,
                "k_cover": cover,
                "quotes": quotes,
                "theta": self.theta_value,
            }
            if self.smart is not None:
                detail["smart"] = self.smart.detail(state)
            elif getattr(self, "smart_wait", None) is not None:
                # A SMART run's round that fell back to tau, and why.
                detail["smart_wait"] = str(self.smart_wait)
            return detail
        except Exception:
            return None

    def _choose_keep(self, eligible) -> list:
        preset = int(self.k) if stop_at_preset_k() else None
        states = self._all or eligible
        stop_cap = grow_cap = int(self.cover_k)
        stop_nodes = grow_nodes = grow_cap
        if preset is None and eligible:
            stop_nodes = max(s.depth * s.config.width for s in states)
            # All growing trees share the current layer's depth and width.
            grow_nodes = max(
                stop_nodes, max((s.depth + 1) * s.config.width for s in eligible)
            )
        times = {}
        for k in VERIFY_KS:
            if k > self.cover_k:
                break
            if stop_nodes <= k < stop_cap:
                stop_cap = k
            if preset is None or k == preset:
                spent = self._quoted(k)
                if spent is not None:
                    times[k] = float(spent)
            if k >= grow_nodes:
                grow_cap = k
                break
        top1_p = None
        if self.top1_ema is not None:
            top1_p = self.top1_ema.p
            self._top1_k = max(times, default=0)
            if self._top1_trace is not None:
                self._top1_quoted_ks = tuple(times)
        w_pgc = self.w_pgc
        if w_pgc is not None:
            self._w_pgc_pending.clear()
        w_cpg = self.w_cpg_gamma
        learned = w_pgc is not None or w_cpg is not None
        kept = select_continuing(
            states,
            eligible,
            theta=float(self.theta_value),
            verify_times=times,
            layer_cost=self._layer_cost,
            kappa=self._kappa(),
            scores_for=self._scores_for,
            whole_batch=not group_select(),
            top1_p=top1_p,
            w_pgc_ratio=None if w_pgc is None else w_pgc.ratio(),
            fallback_layer_ms=self.layer_ms if learned else None,
            record_growth=None if w_pgc is None else self._record_w_pgc_growth,
            stop_cap=stop_cap if times and next(reversed(times)) > stop_cap else None,
            w_cpg_gamma=w_cpg,
            record_child_growth=None if w_cpg is None else self._record_w_cpg_growth,
        )
        if learned:
            return kept or []
        if kept is None:
            if self._continue(eligible, stop_cap=stop_cap, grow_cap=grow_cap):
                return list(eligible)
            return []
        return list(kept)

    def _layer_cost(self, active: int, sum_ell: int) -> Optional[float]:
        if self._scheduler is None:
            return None
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            predict_layer_ms,
        )

        base = predict_layer_ms(self._scheduler, self.width, int(active), int(sum_ell))
        if base is None:
            return None
        return float(base)

    def _kappa(self):
        if self._scheduler is None:
            return None
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            layer_sum_ell_slope,
        )

        scheduler = self._scheduler
        width = self.width

        def slope(active: int):
            base = layer_sum_ell_slope(scheduler, width, int(active))
            if base is None:
                return None
            return float(base)

        return slope

    def _time(self, k: int) -> Optional[float]:
        """Live H+Q. Replay after the reply reads this, not the round table."""
        return _time_for(self.batch, self.max_ell, int(k), self.buckets, self.hold_x)

    def _quoted(self, k: int) -> Optional[float]:
        """This round's H+Q. A plan without a table still reads the live price."""
        table = self._verify_quotes
        key = int(k)
        if table is None:
            return self._time(key)
        return _remember_quote(
            table, self.batch, self.max_ell, key, self.buckets, self.hold_x
        )

    def _actual_cover(self, states) -> int:
        """Smallest tier that holds the largest tree built in this round."""
        nodes = 0
        for state in states:
            depth = int(getattr(state, "depth", 0) or 0)
            cfg = getattr(state, "config", None)
            width = int(getattr(cfg, "width", self.width) or self.width)
            nodes = max(nodes, depth * width)
        fitting = [int(k) for k in VERIFY_KS if int(k) <= int(self.cover_k)]
        if nodes <= 0 or not fitting:
            return int(self.cover_k)
        return _tier_for_nodes(nodes, fitting)

    def _select(self, states) -> int:
        values = self._values(
            states, include_gain=False, limit=self._actual_cover(states)
        )
        if not values:
            return int(self.k)
        return select_k(values)

    def _continue(self, states, *, stop_cap: int, grow_cap: int) -> bool:
        only = int(self.k) if stop_at_preset_k() else None
        current = self._values(states, include_gain=False, limit=stop_cap, only=only)
        nxt = self._values(states, include_gain=True, limit=grow_cap, only=only)
        if not current or not nxt or self.theta_value is None or self.layer_ms is None:
            return False
        stop_value = max(current.values())
        next_value = max(nxt.values()) - float(self.theta_value) * float(self.layer_ms)
        return layer_should_continue(stop_value, next_value)

    def _values(
        self,
        states,
        *,
        include_gain: bool,
        limit: Optional[int] = None,
        only: Optional[int] = None,
    ) -> Dict[int, float]:
        """J per tier up to ``limit``; ``only`` keeps that one tier."""
        if self.theta_value is None:
            return {}
        cap = int(self.cover_k if limit is None else limit)
        values = {}
        rows = None
        top1_p = self.top1_ema.p if include_gain and self.top1_ema else None
        gain_scale = gain_ratio() if include_gain and top1_p is None else None
        for k in VERIFY_KS:
            if int(k) > cap:
                continue
            if only is not None and int(k) != int(only):
                continue
            spent = self._quoted(k)
            if spent is None:
                continue
            if rows is None:
                rows = []
                for state in states:
                    scored = self._scores_for(state)
                    ratio = accept_ratio(
                        str(getattr(state, "rid", "")), tree_mass_key(scored[1])
                    )
                    _, ordered, latest = scored
                    if top1_p is not None:
                        latest = sorted(latest, reverse=True)
                    rows.append((ratio, ordered, latest))
            benefit = 0.0
            for ratio, ordered, latest in rows:
                benefit += ratio * float(sum(ordered[:k]))
                if top1_p is not None:
                    benefit += ratio * _paired_marginal_for(ordered, latest, k, top1_p)
                elif gain_scale is not None:
                    benefit += ratio * (_raw_marginal_for(ordered, latest, k) * gain_scale)
            values[int(k)] = benefit - float(self.theta_value) * float(spent)
        return values


def _draft_prefix(req) -> int:
    """Draft KV length. Layer cost uses this, not the Target prefix."""
    return len(getattr(req, "origin_input_ids", None) or []) + len(
        getattr(req, "output_ids", None) or []
    )


def _plan_prefix(scheduler, req, draft_len: int) -> int:
    """Target committed length when this packet stored one, else the Draft length."""
    stored = getattr(scheduler, "_clear_target_prefix", None) or {}
    rid = str(getattr(req, "rid", ""))
    if rid in stored:
        return int(stored[rid])
    return int(draft_len)


def make_round(scheduler, reqs) -> RoundPlan:
    """Choose W and the probe or value rule for these requests."""
    global _rounds
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        LAYER_MIN_SAMPLES,
        layer_sample_count,
        ledger_enabled,
        predict_layer_ms,
        runtime_kv_buckets,
    )

    reqs = list(reqs)
    batch = max(len(reqs), 1)
    drafts = [_draft_prefix(req) for req in reqs]
    prefixes = [_plan_prefix(scheduler, req, draft) for req, draft in zip(reqs, drafts)]
    max_ell = max(prefixes) if prefixes else 0
    curve_x = hold_x(batch, prefixes)
    buckets = runtime_kv_buckets()
    _rounds += 1
    _note_members(reqs, getattr(scheduler, "_clear_build_token", None))
    planned = _prefit_round(scheduler, reqs, max_ell, buckets, batch, curve_x)
    if planned is not None:
        return planned
    quotes: Dict[int, Optional[float]] = {}

    def quoted(k: int) -> Optional[float]:
        return _remember_quote(quotes, batch, max_ell, int(k), buckets, curve_x)

    greedy = _requests_greedy(reqs)
    ledger_on = ledger_enabled()
    locked_env = locked_k_from_env()
    fitting = fitting_ks(max_ell, buckets)
    max_depth = _round_max_depth(scheduler)
    from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import (
        round_tag,
        width_kv_bucket,
        wpair_rule,
    )

    # Width state is keyed by batch bucket and the KV bucket of max_ell.
    width_kv = width_kv_bucket(max_ell, buckets)
    # A K-probe round is not eligible, so its tree stays on the served width.
    # Only the served width's covering tier bounds K probes. A superset build
    # needs the wider width's own layer sample and flat-tier verify time.
    served = persistent_width(batch, width_kv)
    probe_cover = _cover_for(served, max_depth, fitting)
    served_flat = _covered_flat_k(
        batch, max_ell, buckets, _cover_for(served, max_depth, fitting)
    )
    flat_ready = quoted(served_flat) is not None
    from sglang.srt.speculative.clear_tree_remote import clear_tree_smart

    smart_on = clear_tree_smart.smart_enabled()
    probe = None
    if (
        locked_env is None
        and ledger_on
        and greedy
        and flat_ready
        and _probe_rounds < _probe_limit()
        # A CUDA Target does not probe right after a finish or a new request.
        and (not _graph_model_on() or _members_settled())
        # SMART chooses its own window, so it never spends a K probe.
        and not smart_on
    ):
        probe = _take_probe(max_ell, buckets, batch, probe_cover, served_flat)
    price = theta(batch)
    # A frozen served width never departs, pairs or switches.
    eligible = (
        probe is None
        and locked_env is None
        and greedy
        and ledger_on
        and not served_width_frozen()
    )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
        _cached_build_width,
    )

    sum_ell = sum(drafts)

    def wider_priced(candidate):
        """Theta, this prefix sum's layer time and the flat-tier verify time."""
        if price is None:
            return False
        if predict_layer_ms(scheduler, int(candidate), batch, sum_ell) is None:
            return False
        cover_k = _cover_for(int(candidate), max_depth, fitting)
        flat = _covered_flat_k(batch, max_ell, buckets, cover_k)
        return quoted(flat) is not None

    def superset_ready(candidate):
        # Fewer than four layer samples still builds, to fill the fit.
        if layer_sample_count(scheduler, int(candidate), batch) < LAYER_MIN_SAMPLES:
            return True
        return wider_priced(candidate)

    width, kind = _cached_build_width(
        scheduler,
        batch,
        ledger_on=ledger_on,
        eligible=eligible,
        sum_ell=sum_ell,
        ready=superset_ready,
        kv=width_kv,
    )
    layer_ms = predict_layer_ms(scheduler, width, batch, sum(drafts))
    cover = _cover_for(width, max_depth, fitting)
    flat_tier = _covered_flat_k(batch, max_ell, buckets, cover)
    ready = quoted(flat_tier) is not None
    use_tau = (
        locked_env is not None
        or not ledger_on
        or not greedy
        or probe is not None
        or price is None
        or layer_ms is None
        or not ready
    )
    if locked_env is not None:
        chosen = int(locked_env)
        locked = chosen
    elif probe is not None:
        chosen = int(probe)
        locked = chosen
    else:
        chosen = int(flat_tier)
        locked = chosen if use_tau else None
    plan = RoundPlan(
        width=width,
        k=chosen,
        use_tau=use_tau,
        locked_k=locked,
        # The decision price; theta() keeps the measured rate.
        theta_value=_scaled_price(price),
        layer_ms=layer_ms,
        max_ell=max_ell,
        batch=batch,
        buckets=buckets,
        scheduler=scheduler,
        hold_x=curve_x,
    )
    plan.cover_k = int(cover)
    plan.flat_k = int(flat_tier)
    # Diagnostics only: a K probe fixes K, so its round is not a J choice.
    plan.k_probe = probe is not None
    if locked is None:
        plan._verify_quotes = quotes
    plan.replay_kind = kind
    plan.replay_eligible = bool(eligible and not use_tau and kind != "probe_w")
    plan.width_kv = width_kv
    # Only the default rule on an eligible round uses these. An ordinary
    # round's down sample counts only when the wider width is priced too; the
    # widest tier has no wider width.
    plan.wider_priced = False
    plan.wpair_tag = None
    if plan.replay_eligible and wpair_rule() == "simple":
        next_wider = _next_wider(served)
        plan.wider_priced = bool(
            next_wider is None or wider_priced(int(next_wider))
        )
        plan.wpair_tag = round_tag(batch_bucket(batch), width_kv)
    plan.fixed_depth = fixed_depth_from_env()
    plan.fallback = False
    if not use_tau and not smart_on and plan.fixed_depth is None:
        plan.top1_ema = getattr(scheduler, "_clear_top1_ema", None)
        by_width = getattr(scheduler, "_clear_w_pgc", None)
        if by_width is not None:
            plan.w_pgc = plan.w_pgc_before = by_width.get(plan.width, WidthGain())
        child = getattr(scheduler, "_clear_w_cpg_gamma", None)
        if child is not None:
            gamma, _ = child.get(plan.width, (1.0, 0))
            plan.w_cpg_gamma = 1.0 if _gain_pinned() else float(gamma)
    if smart_on:
        clear_tree_smart.attach(
            plan,
            scheduler,
            greedy=greedy,
            max_ell=max_ell,
            fitting=fitting,
            sum_ell=sum_ell,
        )
    return plan


def _prefit_round(
    scheduler, reqs, max_ell, buckets, batch, curve_x: Optional[int] = None
) -> Optional[RoundPlan]:
    """A locked prefit plan, or None when this packet is ordinary traffic.

    ``curve_x`` is the round's ``hold_x``, so its quotes use the same x as
    the ledger's H prediction.
    """
    from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import prefit_plan

    info = prefit_plan(scheduler, reqs, batch, max_ell, buckets)
    if not info:
        return None
    use_tau = bool(info.get("use_tau"))
    if use_tau:
        width = int(info.get("width") or flat_width(batch))
        chosen = int(info.get("k") or flat_k(batch))
        depth = None
    else:
        width = int(info["width"])
        chosen = int(info["k"])
        depth = info.get("depth")
    plan = RoundPlan(
        width=width,
        k=chosen,
        use_tau=use_tau,
        locked_k=chosen,
        # Locked rounds never price a choice; scaled so d_round.theta is rho*theta.
        theta_value=_scaled_price(theta(batch)),
        layer_ms=None,
        max_ell=max_ell,
        batch=batch,
        buckets=buckets,
        scheduler=scheduler,
        hold_x=curve_x,
    )
    plan.cover_k = int(max(VERIFY_KS))
    plan.flat_k = int(flat_k(batch))
    from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import (
        width_kv_bucket,
    )

    plan.width_kv = width_kv_bucket(max_ell, buckets)
    plan.fixed_depth = None if depth is None else int(depth)
    plan.prefit = info
    plan.replay_kind = "prefit"
    plan.replay_eligible = False
    plan.fallback = False
    return plan


def make_fallback_round(scheduler, reqs) -> RoundPlan:
    """Tau and the flat K for the whole packet. No extra round or probe."""
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        runtime_kv_buckets,
    )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
        persistent_width,
    )

    reqs = list(reqs)
    batch = max(len(reqs), 1)
    drafts = [_draft_prefix(req) for req in reqs]
    prefixes = [_plan_prefix(scheduler, req, draft) for req, draft in zip(reqs, drafts)]
    max_ell = max(prefixes) if prefixes else 0
    buckets = runtime_kv_buckets()
    chosen = _flat_locked_k(batch, max_ell, buckets)
    from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import (
        width_kv_bucket,
    )

    width_kv = width_kv_bucket(max_ell, buckets)
    width = persistent_width(batch, width_kv)
    plan = RoundPlan(
        width=width,
        k=chosen,
        use_tau=True,
        locked_k=chosen,
        # Locked rounds never price a choice; scaled so d_round.theta is rho*theta.
        theta_value=_scaled_price(theta(batch)),
        layer_ms=None,
        max_ell=max_ell,
        batch=batch,
        buckets=buckets,
        scheduler=scheduler,
        hold_x=hold_x(batch, prefixes),
    )
    plan.cover_k = _cover_for(
        plan.width, _round_max_depth(scheduler), fitting_ks(max_ell, buckets)
    )
    plan.flat_k = _covered_flat_k(batch, max_ell, buckets, plan.cover_k)
    plan.replay_kind = "ordinary"
    plan.replay_eligible = False
    plan.width_kv = width_kv
    plan.fixed_depth = fixed_depth_from_env()
    plan.fallback = True
    return plan


def _bind_round(scheduler, plan, reqs, *, partial=False) -> None:
    """Publish the plan. Prefixes stored here stay on the Draft length."""
    scheduler._clear_round_plan = plan
    scheduler._clear_round_rids = [getattr(req, "rid", "") for req in reqs]
    scheduler._clear_round_prefixes = [_draft_prefix(req) for req in reqs]
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import bind_ledger

    ledger = bind_ledger(scheduler)
    rnd = getattr(ledger, "open", None)
    if rnd is not None:
        if plan.prefit is not None:
            rnd.prefit = plan.prefit
        if plan.top1_ema is not None:
            rnd.policy_estimator = "top1_ema"
            if getattr(scheduler, "_clear_top1_trace_left", 0):
                plan._top1_trace = []
        elif plan.w_pgc is not None:
            rnd.policy_estimator = "w_pgc"
        elif plan.w_cpg_gamma is not None:
            rnd.policy_estimator = "w_cpg"
        else:
            rnd.top1_ema_committed = False
            rnd.top1_ema = rnd.top1_ema_trace = rnd.w_pgc = rnd.w_cpg = None
            if rnd.draft_fallback != "partial_tau":
                use_value_stop = (
                    not plan.use_tau
                    and plan.fixed_depth is None
                    and plan.smart is None
                    and plan.theta_value is not None
                    and plan.layer_ms is not None
                )
                if partial and rnd.policy_estimator in (
                    "top1_ema",
                    "gamma",
                    "w_pgc",
                    "w_cpg",
                ):
                    rnd.policy_estimator = "mixed"
                else:
                    rnd.policy_estimator = "gamma" if use_value_stop else "none"


def settle_round_learning_reply(scheduler, batch, reply, reply_completed) -> None:
    token, packet, rids, plan = scheduler._clear_learning_pending
    scheduler._clear_learning_pending = None
    if (
        token != scheduler._clear_build_token
        or packet != (batch.session_id, batch.rpc_seq)
        or plan is not scheduler._clear_round_plan
    ):
        return
    if reply_completed:
        sent = {
            row.rid
            for row in reply.reqs
            if getattr(row.status, "value", row.status) == "ok" and row.draft_tokens
        }
        if sent.issuperset(rids):
            whole_packet = plan.w_pgc is not None or plan.w_cpg_gamma is not None
            if whole_packet and set(rids) != {row.rid for row in batch.reqs}:
                return
            plan.commit_round_learning()
            return
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        mark_draft_failure,
    )

    mark_draft_failure(scheduler, "draft_reply_failed")


@policy_timed(stage="plan")
def install_fallback_plan(scheduler, reqs, *, partial=False) -> RoundPlan:
    """One degraded plan for every per-request rebuild of this packet."""
    token = getattr(scheduler, "_clear_build_token", None)
    # The primary plan normally recorded this packet already; this covers a
    # batch build that failed before planning.
    _note_members(reqs, token)
    plan = make_fallback_round(scheduler, reqs)
    scheduler._clear_plan_fallback = True
    scheduler._clear_fallback_plan = (token, plan)
    _bind_round(scheduler, plan, reqs, partial=partial)
    _mark_fallback(scheduler, "partial_tau" if partial else "full_tau")
    return plan


@policy_timed(stage="plan")
def attach_round(scheduler, reqs) -> RoundPlan:
    """Store the round plan where the grow loop can see it.

    The second attach for one ``_clear_build_token`` is the batch-build
    fallback: tau, K locked to the packet's flat tier, and no extra round or probe.
    """
    token = getattr(scheduler, "_clear_build_token", None)
    fallback = False
    if getattr(scheduler, "_clear_plan_fallback", False):
        cached = getattr(scheduler, "_clear_fallback_plan", None)
        if isinstance(cached, tuple) and cached[0] == token:
            plan = cached[1]
        else:
            plan = make_fallback_round(scheduler, reqs)
            scheduler._clear_fallback_plan = (token, plan)
        fallback = True
    else:
        cached = getattr(scheduler, "_clear_primary_plan", None)
        if isinstance(cached, tuple) and cached[0] == token:
            plan = make_fallback_round(scheduler, reqs)
            scheduler._clear_plan_fallback = True
            scheduler._clear_fallback_plan = (token, plan)
            fallback = True
        else:
            plan = make_round(scheduler, reqs)
            scheduler._clear_primary_plan = (token, plan)
    _bind_round(scheduler, plan, reqs)
    if fallback:
        _mark_fallback(scheduler, "full_tau")
    return plan


def remember_choice(scheduler, k: int, width: int) -> None:
    """The open ledger round should record the K and W that were actually used."""
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import bind_ledger

    ledger = bind_ledger(scheduler)
    if ledger is None or ledger.open is None:
        return
    ledger.open.k = int(k)
    ledger.open.w = int(width)
    plan = getattr(scheduler, "_clear_round_plan", None)
    kind = getattr(plan, "replay_kind", None)
    ledger.open.w_kind = None if kind is None else str(kind)
    width_kv = getattr(plan, "width_kv", None)
    ledger.open.width_kv = None if width_kv is None else int(width_kv)


def _time_for(batch, max_ell, k, buckets, x=None) -> Optional[float]:
    """H+Q for one K. The buckets follow max_ell; ``x`` is the curve's x.

    Every price of a round goes through here: the round table, the live
    price the replay reads, and (for H) the ledger's close prediction. The
    CUDA curve prices H for all K of the round at once (``round_buckets``),
    so the K asked first cannot see another curve than the K asked last.
    """
    bucket_of = round_buckets(int(max_ell), buckets)
    return predict_verify_ms(
        batch,
        int(k),
        bucket_of.get(int(k)),
        int(max_ell) if x is None else int(x),
        bucket_of=bucket_of,
    )


def _remember_quote(table, batch, max_ell, k, buckets, x=None) -> Optional[float]:
    """Fill one K on this round's table, including a missing price."""
    key = int(k)
    if key not in table:
        table[key] = _time_for(batch, max_ell, key, buckets, x)
    return table[key]


def _path_scores(state) -> list:
    if int(getattr(state, "depth", 0) or 0) < 1:
        return []
    flat = state.weight[: int(state.depth)].reshape(-1)
    return [float(value) for value in flat.tolist()]


def _prefix_mass(scores: Sequence[float], k: int) -> float:
    ordered = sorted((float(value) for value in scores), reverse=True)
    return float(sum(ordered[: int(k)]))


def _score_paths(state) -> tuple:
    scores = _path_scores(state)
    width = len(scores) // int(state.depth) if scores else 0
    return scores, sorted(scores, reverse=True), scores[-width:] if width else []


def _raw_marginal_for(ordered, latest, k: int) -> float:
    if not ordered:
        return 0.0
    theta_k = ordered[k - 1] if len(ordered) >= k else 0.0
    return float(sum(max(0.0, score - theta_k) for score in latest))


def _top1_parent_cols(scores, ordered, latest, k: int) -> list[int] | range:
    if k >= len(scores):
        return range(len(latest))
    cutoff = ordered[k - 1]
    if ordered[k] < cutoff:
        return [col for col, score in enumerate(latest) if score >= cutoff]

    first_tie = k - 1
    while first_tie and ordered[first_tie - 1] == cutoff:
        first_tie -= 1
    # The stable full-tree order gives older layers first claim on cutoff ties.
    ties_left = k - first_tie - scores[: len(scores) - len(latest)].count(cutoff)
    cols = []
    for col, score in enumerate(latest):
        if score > cutoff:
            cols.append(col)
        elif score == cutoff and ties_left > 0:
            cols.append(col)
            ties_left -= 1
    return cols


def _paired_marginal_for(ordered, latest, k: int, p: float) -> float:
    """sum(p*a_j - b_j)+ over newest-layer parents paired with the window floors.

    p=1 is the W-PGC bound, p=gamma the W-CPG gain, p=top-1 the Top-1 EMA gain.
    """
    missing = max(0, k - len(ordered))
    gain = 0.0
    # With p <= 1, scores outside the old top K cannot clear any floor.
    for i, score in enumerate(latest[:k]):
        floor = 0.0 if i < missing else ordered[k - 1 - i]
        diff = p * score - floor
        if diff <= 0:
            break
        gain += diff
    return gain


def _child_observation(scores, width: int, depth: int, k: int, gamma: float):
    """Rebuild one grown layer from the final tree's path scores.

    Layers at or below ``depth`` are the tree the decision saw, and one more
    layer is the tree just after it grew: written scores never change. Returns
    (delta mass at k, pairs with a > b, U, predicted gain), or None when the
    tree does not hold layer ``depth + 1`` or a score it reads is not finite.
    """
    if width <= 0 or depth < 1 or len(scores) < (depth + 1) * width:
        return None
    if not all(math.isfinite(value) for value in scores[: (depth + 1) * width]):
        # A NaN would reach the bin index; skip the layer instead.
        return None
    prev = scores[: depth * width]
    ordered = sorted(prev, reverse=True)
    latest = sorted(scores[(depth - 1) * width : depth * width], reverse=True)
    grown = sorted(scores[: (depth + 1) * width], reverse=True)
    delta = float(sum(grown[:k])) - float(sum(ordered[:k]))
    missing = max(0, k - len(ordered))
    pairs = []
    bound = 0.0
    for i, a in enumerate(latest[:k]):
        b = 0.0 if i < missing else ordered[k - 1 - i]
        if a <= b:
            break
        pairs.append((a, b))
        bound += a - b
    predicted = _paired_marginal_for(ordered, latest, k, gamma)
    return max(0.0, delta), pairs, bound, predicted


def _raw_marginal(state, k: int) -> float:
    """Upper bound on the newest layer, before the gain ratio."""
    _, ordered, latest = _score_paths(state)
    return _raw_marginal_for(ordered, latest, int(k))


def _observe_gain(predicted: float, actual: float, forget: float) -> None:
    global _gain_pred, _gain_actual
    _gain_pred = _gain_pred * float(forget) + float(predicted)
    _gain_actual = _gain_actual * float(forget) + float(actual)


_ROUND_LEARNING_FIELDS = (
    "_raw_gain",
    "_raw_gamma",
    "_gain_obs",
    "top1_ema",
    "_top1_trace",
    "w_pgc",
    "_w_pgc_pending",
    "_w_pgc_obs",
    "w_cpg_gamma",
    "_w_cpg_grown",
    "_frozen_k",
    "_verify_quotes",
)
_ROUND_SCRATCH_FIELDS = (
    ("_score_cache", dict),
    ("_peers", list),
    ("_keep_ids", set),
    ("_at", lambda: None),
    ("_top1_k", int),
    ("_top1_quoted_ks", tuple),
)


def snapshot_round_learning(plan):
    """What a lookahead attempt can change before it is abandoned.

    The gain calibration is global and survives the round; the plan's
    per-layer notes are keyed by ``id(state)`` and must not leak into the
    rebuilt trees, which can reuse those ids.
    """
    fields = None
    if plan is not None:
        fields = {}
        for name in _ROUND_LEARNING_FIELDS:
            value = getattr(plan, name, None)
            if isinstance(value, (dict, list)):
                value = value.copy()
            fields[name] = value
    return {"gain": (_gain_pred, _gain_actual), "plan": fields}


def restore_round_learning(plan, snapshot) -> None:
    """Undo an abandoned attempt: gain calibration and the plan's in-round state."""
    global _gain_pred, _gain_actual
    if not isinstance(snapshot, dict):
        return
    _gain_pred, _gain_actual = snapshot["gain"]
    fields = snapshot.get("plan")
    if plan is None or fields is None:
        return
    for name, value in fields.items():
        setattr(plan, name, value.copy() if isinstance(value, (dict, list)) else value)
    for name, empty in _ROUND_SCRATCH_FIELDS:
        setattr(plan, name, empty())
    smart = getattr(plan, "smart", None)
    if smart is not None:
        smart.reset()


def _gain_pinned() -> bool:
    global _gain_pin_logged
    pinned = os.environ.get("SGLANG_CLEAR_GAIN_RATIO", "").strip() == "1"
    if pinned and not _gain_pin_logged:
        _gain_pin_logged = True
        logger.info("[CLEAR] continuation gain ratio pinned at 1.0")
    return pinned


def gain_ratio() -> float:
    """How much of the upper bound the next layer has actually kept.

    No observations leave the bound unchanged. The ratio never exceeds 1.
    ``SGLANG_CLEAR_GAIN_RATIO=1`` pins the continuation decision at 1 and
    logs that once; any other value keeps the calibrated ratio.
    """
    if _gain_pinned() or (_gain_pred == 0.0 and _gain_actual == 0.0):
        return 1.0
    raw = (_gain_actual + CALIBRATE_LAMBDA) / (_gain_pred + CALIBRATE_LAMBDA)
    return min(1.0, float(raw))


def _marginal_gain(state, k: int) -> float:
    """How much of the newest layer still clears the current K-th score."""
    return _raw_marginal(state, k) * gain_ratio()


def _mark_fallback(scheduler, kind) -> None:
    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
        mark_round_fallback,
    )

    mark_round_fallback(scheduler, kind)


def _requests_greedy(reqs) -> bool:
    """A round is greedy when every request would commit the top token.

    ``SamplingParams`` rewrites temperature 0 into temperature 1 and top_k 1.
    A missing temperature, a literal 0, or that top_k all count. Any other
    temperature leaves the flat table.
    """
    for req in reqs:
        params = getattr(req, "sampling_params", None)
        if params is None:
            continue
        top_k = getattr(params, "top_k", None)
        if top_k is not None and int(top_k) == 1:
            continue
        temperature = getattr(params, "temperature", None)
        if temperature is None or float(temperature) == 0.0:
            continue
        return False
    return True


_REPLAY_EXPORTS = frozenset(
    {
        "choose_build_width",
        "truncate_columns",
    }
)


def __getattr__(name):
    if name not in _REPLAY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay

    value = getattr(replay, name)
    globals()[name] = value
    return value
