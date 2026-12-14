"""CPU checks for the SMART comparison rule on the ClearTree engine.

``SGLANG_CLEAR_SMART`` replaces the stop and verify rule on the Draft only.
These tests cover the rule's arithmetic, the explicit verify set in
``finish``, the hooks in ``RoundPlan`` and ``make_round``, and the startup
checks. With the switch unset, ClearTree must behave as before.
"""

import json
import math
import os
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.clear_tree_remote import clear_tree_ledger as ledger_module
from sglang.srt.speculative.clear_tree_remote import clear_tree_policy as policy
from sglang.srt.speculative.clear_tree_remote import clear_tree_smart as smart
from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width_mod
from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
    _check_served_width_env,
    ablation_switch_line,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
    ClearTreeConfig,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import (
    ClearTreeState,
    finish,
    step_after_layer,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
    RoundPlan,
    make_round,
    observe_price,
    observe_verify,
    reset_policy,
)
from sglang.test.ci.ci_register import register_cpu_ci

try:
    from sglang.test.test_utils import CustomTestCase
except Exception:
    CustomTestCase = unittest.TestCase

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

_ENV = (
    "SGLANG_CLEAR_LEDGER",
    "SGLANG_CLEAR_SMART",
    "SGLANG_CLEAR_SMART_BUDGET",
    "SGLANG_CLEAR_SMART_ALPHA",
    "SGLANG_CLEAR_TOP1_EMA_P_INIT",
    "SGLANG_CLEAR_W_PGC",
    "SGLANG_CLEAR_W_CPG",
    "SGLANG_CLEAR_W_CPG_TRACE_ROUNDS",
    "SGLANG_CLEAR_FREEZE_W",
    "SGLANG_CLEAR_INIT_W",
    "SGLANG_CLEAR_FIXED_DEPTH",
    "SGLANG_CLEAR_LOCK_K",
    "SGLANG_CLEAR_STOP_PRESET_K",
    "SGLANG_CLEAR_GROUP_SELECT",
    "SGLANG_CLEAR_GROW_WHOLE_BATCH",
    "SGLANG_CLEAR_PRICE_SCALE",
    "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
    "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
    "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
)
_BUCKETS = (256, 512, 1024, 2048, 4096)
# C_verify(n) = expm1(0.1 n), so dC_verify(n) = 0.1 exp(0.1 n); lambda = 1.
_CURVE = smart.VerifyCurve(gamma=1.0, delta=0.1, rho=1.0, rmse=0.0)


def _tree(depth=2, max_depth=5):
    """Width 2. Row 0: 0.6, 0.2. Row 1: 0.36 under col 0, 0.10 under col 1."""
    state = ClearTreeState.create(ClearTreeConfig(width=2, tau=0.5, max_depth=max_depth))
    rows = [([0.6, 0.2], [0, 1], [11, 12]), ([0.36, 0.10], [0, 1], [21, 22])]
    for row, (weight, parent, token) in enumerate(rows[:depth]):
        state.weight[row] = torch.tensor(weight)
        state.parents[row] = torch.tensor(parent)
        state.tokens[row] = torch.tensor(token)
    state.depth = depth
    return state


def _round(alpha=0.8, budget=8, tiers=(2, 4, 8)):
    return smart.SmartRound(
        lam=1.0,
        curve=_CURVE,
        alpha=alpha,
        budget=budget,
        budget_verify=budget,
        tiers=tiers,
        layer_ms=2.0,
    )


def _plan(batch=1):
    return RoundPlan(
        width=2,
        k=4,
        use_tau=True,
        locked_k=4,
        theta_value=None,
        layer_ms=None,
        max_ell=10,
        batch=batch,
        buckets=_BUCKETS,
    )


class _EnvCase(CustomTestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in _ENV:
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)
        smart.reset_smart_cache()
        self.addCleanup(smart.reset_smart_cache)


class TestSmartArithmetic(CustomTestCase):
    def test_curve_fit_recovers_the_shape_and_intercept(self):
        truth = smart.VerifyCurve(gamma=1.0, delta=0.1, rho=1.0, rmse=0.0, eta=40.0)
        points = [(n, smart.c_verify(truth, n)) for n in (3, 5, 9, 17, 33)]
        fitted = smart.fit_verify_curve(points)
        self.assertIsNotNone(fitted)
        self.assertAlmostEqual(fitted.eta, 40.0, delta=1.0)
        for n, y in points:
            self.assertAlmostEqual(smart.c_verify(fitted, n) / y, 1.0, delta=0.01)
        for n in (5, 9, 17):
            self.assertAlmostEqual(
                smart.dc_verify(fitted, n) / smart.dc_verify(truth, n), 1.0, delta=0.05
            )

    def test_fixed_cost_hold_keeps_the_real_slope(self):
        # Hold time 44 + 0.25 K ms: the marginal verify cost is 0.25 ms per node.
        points = [(k + 1, 44.0 + 0.25 * k) for k in (2, 4, 8, 16, 32, 64)]
        fitted = smart.fit_verify_curve(points)
        self.assertGreater(fitted.eta, 40.0)
        for n in (2, 9, 33):
            self.assertAlmostEqual(smart.dc_verify(fitted, n), 0.25, delta=0.02)

    def test_flat_hold_has_no_marginal_cost(self):
        fitted = smart.fit_verify_curve([(k + 1, 44.0) for k in (2, 4, 8, 16)])
        self.assertIsNotNone(fitted)
        self.assertEqual(fitted.gamma, 0.0)
        self.assertAlmostEqual(fitted.eta, 44.0)
        self.assertEqual(smart.dc_verify(fitted, 9), 0.0)

    def test_curve_fit_needs_three_points(self):
        self.assertIsNone(smart.fit_verify_curve([(3, 40.0), (5, 41.0)]))

    def test_derivative_matches_a_difference(self):
        step = 1e-4
        slope = (smart.c_verify(_CURVE, 5 + step) - smart.c_verify(_CURVE, 5)) / step
        self.assertAlmostEqual(smart.dc_verify(_CURVE, 5), slope, places=3)

    def test_tree_terms_average_the_leaf_paths(self):
        weights = [[0.6, 0.2], [0.36, 0.10]]
        parents = [[0, 1], [0, 1]]
        self.assertEqual(smart.tree_terms(weights, parents, 2, []), (0.0, 1))
        mean_l, paths = smart.tree_terms(weights, parents, 2, [0, 1, 2])
        # Leaves 1 (0.2) and 2 (0.6 + 0.36).
        self.assertEqual(paths, 2)
        self.assertAlmostEqual(mean_l, (0.2 + 0.96) / 2)

    def test_first_layer_keeps_every_node(self):
        weights = [[0.6, 0.2]]
        kept, layer, info = smart.smart_layer(
            weights, [[0, 1]], 2, 0, [], None,
            lam=1.0, curve=_CURVE, alpha=0.8, budget=8,
        )
        self.assertEqual(layer, [0, 1])
        self.assertEqual(kept, {0, 1})
        self.assertEqual(info["ratio"], 0.0)

    def test_second_layer_matches_the_hand_value(self):
        weights = [[0.6, 0.2], [0.36, 0.10]]
        parents = [[0, 1], [0, 1]]
        kept, layer, info = smart.smart_layer(
            weights, parents, 2, 1, {0, 1}, [0, 1],
            lam=1.0, curve=_CURVE, alpha=0.8, budget=8,
        )
        c_spec = 3.0 + math.expm1(0.3)
        ratio = 0.4 / c_spec
        d_spec = 1.0 + 0.1 * math.exp(0.3)
        self.assertAlmostEqual(info["L"], 0.4)
        self.assertEqual(info["paths"], 2)
        self.assertAlmostEqual(info["ratio"], ratio)
        self.assertAlmostEqual(info["dc_spec"], d_spec)
        # 0.8 * 0.18 / d_spec > ratio > 0.8 * 0.05 / d_spec.
        self.assertEqual(layer, [2])
        self.assertEqual(kept, {0, 1, 2})

    def test_smaller_alpha_keeps_less(self):
        weights = [[0.6, 0.2], [0.36, 0.10]]
        parents = [[0, 1], [0, 1]]
        _, layer, _ = smart.smart_layer(
            weights, parents, 2, 1, {0, 1}, [0, 1],
            lam=1.0, curve=_CURVE, alpha=0.7, budget=8,
        )
        self.assertEqual(layer, [])

    def test_child_of_a_pruned_node_is_not_a_candidate(self):
        weights = [[0.6, 0.2], [0.36, 0.19]]
        parents = [[0, 1], [0, 1]]
        _, layer, info = smart.smart_layer(
            weights, parents, 2, 1, {0}, [0],
            lam=1.0, curve=_CURVE, alpha=1.0, budget=8,
        )
        self.assertEqual(info["candidates"], 1)
        self.assertNotIn(3, layer)

    def test_overflowing_costs_log_as_null(self):
        steep = smart.VerifyCurve(gamma=1.0, delta=100.0, rho=2.0, rmse=0.0)
        _, layer, info = smart.smart_layer(
            [[0.6, 0.2], [0.36, 0.10]], [[0, 1], [0, 1]], 2, 1, {0, 1}, [0, 1],
            lam=1.0, curve=steep, alpha=0.8, budget=8,
        )
        self.assertEqual(layer, [])
        self.assertIsNone(info["dc_spec"])
        json.dumps(info, allow_nan=False)

    def test_budget_cuts_by_path_weight(self):
        kept, layer, info = smart.smart_layer(
            [[0.2, 0.6]], [[0, 1]], 2, 0, [], None,
            lam=1.0, curve=_CURVE, alpha=0.8, budget=1,
        )
        self.assertEqual(layer, [1])
        self.assertTrue(info["cut"])


def _scored_tree(rng, width, depth, factors):
    """Each child scores its parent times a factor of at most 1."""
    state = ClearTreeState.create(
        ClearTreeConfig(width=width, tau=0.5, max_depth=depth + 1)
    )
    above = [1.0] * width
    for row in range(depth):
        parents = [rng.randrange(width) for _ in range(width)]
        above = [above[parent] * rng.choice(factors) for parent in parents]
        state.weight[row] = torch.tensor(above)
        state.parents[row] = torch.tensor(parents)
        state.tokens[row] = torch.tensor([rng.randrange(1000) for _ in range(width)])
    state.depth = depth
    return state


def _tensor_cut(state, keep):
    """The window from tensor sorts by column, depth, then score.

    Returns tokens, depths, cols, parents, and positions as lists.
    """
    width, depth = state.config.width, state.depth
    index = torch.arange(depth * width)
    rows = torch.div(index, width, rounding_mode="floor")
    scores = state.weight[:depth].reshape(-1)
    order = torch.argsort(index % width, stable=True)
    order = order[torch.argsort(rows[order], stable=True)]
    order = order[torch.argsort(scores[order], descending=True, stable=True)]
    kept = sorted(order[:keep].tolist())
    pad = [0] * (keep - len(kept))
    parents = []
    for flat in kept:
        row, col = flat // width, flat % width
        above = (row - 1) * width + int(state.parents[row, col])
        parents.append(-1 if row == 0 else kept.index(above))
    depths = [flat // width for flat in kept] + pad
    return [
        [int(state.tokens[flat // width, flat % width]) for flat in kept] + pad,
        depths,
        [flat % width for flat in kept] + pad,
        parents + [-2] * len(pad),
        [value + 1 for value in depths],
    ]


class TestFinishNodes(CustomTestCase):
    def test_cut_matches_the_tensor_order(self):
        rng = random.Random(0)
        # Powers of two and zero give exact ties inside and across layers.
        for factors in ((1.0, 0.5, 0.25, 0.0), (0.93, 0.71, 0.4, 0.13, 0.02)):
            for width in (2, 4, 8, 16):
                for depth in range(1, 10):
                    for keep in (1, 2, 4, 8, 16, 32, 64):
                        with self.subTest(
                            factors=factors, width=width, depth=depth, keep=keep
                        ):
                            state = _scored_tree(rng, width, depth, factors)
                            want = _tensor_cut(state, keep)
                            verify = finish(state, keep)
                            got = [
                                verify.tokens,
                                verify.depths,
                                verify.cols,
                                verify.parents,
                                verify.positions,
                            ]
                            self.assertEqual([x.tolist() for x in got], want)
                            self.assertEqual({x.dtype for x in got}, {torch.long})
                            self.assertEqual(
                                state.host_tree,
                                (
                                    state.tokens[:depth].tolist(),
                                    state.parents[:depth].tolist(),
                                ),
                            )
                            self.assertTrue(state.finished)

    def test_equal_scores_keep_the_shallower_then_the_lower_column(self):
        state = _tree()
        state.weight[0] = torch.tensor([0.5, 0.25])
        state.weight[1] = torch.tensor([0.25, 0.25])
        verify = finish(state, 2)
        self.assertEqual(verify.tokens.tolist(), [11, 12])
        state = _tree()
        state.weight[0] = torch.tensor([0.5, 0.25])
        state.weight[1] = torch.tensor([0.25, 0.25])
        verify = finish(state, 3)
        self.assertEqual(verify.tokens.tolist(), [11, 12, 21])

    def test_top_k_that_misses_a_parent_raises(self):
        state = _tree()
        # The child of column 1 outscores its parent.
        state.weight[1] = torch.tensor([0.1, 0.5])
        with self.assertRaisesRegex(RuntimeError, "not ancestor-closed"):
            finish(state, 2)
        self.assertFalse(state.finished)

    def test_top_k_rejects_non_finite_path_scores(self):
        for score in (math.nan, math.inf, -math.inf):
            with self.subTest(score=score):
                state = _tree()
                state.weight[1] = torch.tensor([score, score])
                with self.assertRaisesRegex(
                    RuntimeError, "verify path scores must be finite"
                ):
                    finish(state, 2)
                self.assertFalse(state.finished)

    def test_cut_rejects_out_of_range_parent_columns(self):
        for row, parent_col in ((1, 2), (2, -1)):
            for explicit in (False, True):
                with self.subTest(row=row, parent_col=parent_col, explicit=explicit):
                    state = _scored_tree(random.Random(0), 2, row + 1, (0.5,))
                    state.parents[row, 0] = parent_col
                    keep = state.depth * state.config.width
                    nodes = list(range(keep)) if explicit else None
                    with self.assertRaisesRegex(
                        RuntimeError, rf"parent column {parent_col} out of range"
                    ):
                        finish(state, keep, nodes=nodes)
                    self.assertFalse(state.finished)

    def test_default_cut_is_the_top_k(self):
        verify = finish(_tree(), 3)
        # Top three: 0.6 (0), 0.36 (2), 0.2 (1); layer-major order.
        self.assertEqual(verify.tokens.tolist(), [11, 12, 21])
        self.assertEqual(verify.parents.tolist(), [-1, -1, 0])

    def test_explicit_nodes_are_verified_and_padded(self):
        verify = finish(_tree(), 4, nodes=[2, 0])
        self.assertEqual(verify.tokens.tolist(), [11, 21, 0, 0])
        self.assertEqual(verify.parents.tolist(), [-1, 0, -2, -2])

    def test_explicit_nodes_must_be_ancestor_closed(self):
        with self.assertRaises(RuntimeError):
            finish(_tree(), 4, nodes=[2])

    def test_explicit_nodes_must_fit_the_tier(self):
        with self.assertRaises(ValueError):
            finish(_tree(), 2, nodes=[0, 1, 2])


class TestRoundPlanHooks(_EnvCase):
    def test_default_plan_has_no_smart_and_no_explicit_nodes(self):
        plan = _plan()
        self.assertIsNone(plan.smart)
        self.assertIsNone(plan.verify_nodes(_tree()))
        self.assertEqual(plan._k_mode(), "tau")

    def test_smart_plan_grows_cuts_and_names_its_mode(self):
        plan = _plan(batch=2)
        plan.smart = _round()
        grown = _tree(depth=2)
        stopped = _tree(depth=2)
        self.assertTrue(plan.defer_finish)
        self.assertEqual(plan._k_mode(), "smart")
        # Row 1 keeps node 2, so the tree may grow; kept = {0, 1, 2}.
        self.assertTrue(plan.should_grow(grown))
        self.assertEqual(plan.verify_nodes(grown), [0, 1, 2])
        self.assertEqual(plan.freeze_k([grown, stopped]), 4)

    def test_single_request_cut_uses_the_kept_set(self):
        plan = _plan(batch=1)
        plan.smart = _round(alpha=0.7)
        state = _tree(depth=2)
        state.decider = plan
        step = step_after_layer(state)
        self.assertTrue(step.is_final)
        # alpha 0.7 keeps nothing on row 1: verify rows 0 only, tier 2.
        self.assertEqual(step.verify.parents.tolist(), [-1, -1])
        self.assertEqual(plan._frozen_k, 2)

    def test_begin_layer_skips_cleartree_gain_bookkeeping(self):
        plan = _plan()
        plan.smart = _round()
        with patch.object(policy.RoundPlan, "_note_layer_gain") as note:
            plan.begin_layer([_tree(depth=1)])
        note.assert_not_called()
        default = _plan()
        with patch.object(policy.RoundPlan, "_note_layer_gain") as note:
            default.begin_layer([_tree(depth=1)])
        note.assert_called_once()

    def test_first_layer_keeps_its_best_node_when_none_pass(self):
        plan = _plan()
        plan.smart = _round()
        state = _tree(depth=1)
        state.weight[0] = torch.tensor([0.0, 0.0])
        self.assertFalse(plan.should_grow(state))
        self.assertEqual(plan.verify_nodes(state), [0])
        self.assertTrue(plan.smart.detail(state)["last"]["forced"])

    def test_candidates_are_counted_per_row(self):
        plan = _plan()
        plan.smart = _round()
        state = _tree(depth=2)
        plan.should_grow(state)
        self.assertEqual(plan.smart.detail(state)["candidates"], [2, 2])

    def test_budget_stops_growth(self):
        plan = _plan()
        plan.smart = _round(budget=2)
        state = _tree(depth=1)
        self.assertFalse(plan.should_grow(state))

    def test_abandoned_attempt_clears_the_kept_sets(self):
        plan = _plan()
        plan.smart = _round()
        state = _tree(depth=2)
        plan.should_grow(state)
        snapshot = policy.snapshot_round_learning(plan)
        policy.restore_round_learning(plan, snapshot)
        self.assertEqual(plan.smart._kept, {})


def _value_round(sched, batch=1):
    reqs = [
        SimpleNamespace(rid=str(i), origin_input_ids=[1] * 10, output_ids=[])
        for i in range(batch)
    ]
    for k in (2, 4, 8, 16, 32, 64):
        observe_verify(batch, k, 256, 10.0)
        observe_verify(batch, k, 256, 10.0)
    for _ in range(3):
        observe_verify(batch, 8, 256, 10.0)
    observe_price(batch, 2.0, 1.0)
    with patch(
        "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
        return_value=True,
    ), patch(
        "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
        return_value=1.0,
    ):
        return make_round(sched, reqs)


class TestMakeRound(_EnvCase):
    def _smart_env(self):
        os.environ["SGLANG_CLEAR_SMART"] = "1"
        os.environ["SGLANG_CLEAR_SMART_BUDGET"] = "16"
        os.environ["SGLANG_CLEAR_FREEZE_W"] = "1"

    def test_switch_off_leaves_the_round_alone(self):
        plan = _value_round(SimpleNamespace(_clear_ledger=False))
        self.assertIsNone(plan.smart)
        self.assertFalse(plan.use_tau)
        self.assertNotEqual(plan._k_mode(), "smart")

    def test_without_costs_the_round_waits_on_tau(self):
        self._smart_env()
        plan = _value_round(SimpleNamespace(_clear_ledger=False))
        self.assertIsNone(plan.smart)
        self.assertTrue(plan.use_tau)
        self.assertEqual(plan.locked_k, plan.flat_k)
        self.assertEqual(plan.smart_wait, "fit_not_ready")
        self.assertEqual(plan._k_mode(), "tau")

    def test_with_costs_the_round_is_smart(self):
        self._smart_env()
        costs = ((0.5, _CURVE, 2.0, 1), None)
        with patch.object(smart, "offline_costs", return_value=costs):
            plan = _value_round(SimpleNamespace(_clear_ledger=False))
        self.assertIsNotNone(plan.smart)
        self.assertIsNone(plan.locked_k)
        self.assertFalse(plan.k_probe)
        self.assertEqual(plan.smart.budget, 16)
        self.assertEqual(plan._k_mode(), "smart")

    def test_budget_is_split_across_the_batch(self):
        self._smart_env()
        costs = ((0.5, _CURVE, 2.0, 1), None)
        with patch.object(smart, "offline_costs", return_value=costs):
            plan = _value_round(SimpleNamespace(_clear_ledger=False), batch=4)
        self.assertEqual(plan.smart.budget, 4)

    def test_budget_keeps_one_node_per_tree(self):
        self._smart_env()
        os.environ["SGLANG_CLEAR_SMART_BUDGET"] = "2"
        costs = ((0.5, _CURVE, 2.0, 1), None)
        with patch.object(smart, "offline_costs", return_value=costs):
            plan = _value_round(SimpleNamespace(_clear_ledger=False), batch=4)
        self.assertEqual(plan.smart.budget, 1)


class TestOfflineCosts(_EnvCase):
    def test_costs_come_from_the_stashed_prefit_rows(self):
        rows = [
            {"b": 1, "k": k, "bucket": 256, "samples_ms": [40.0 + k / 4.0], "ells": [None]}
            for k in (2, 4, 8, 16)
        ]
        sched = SimpleNamespace(
            _clear_fit_ready=True,
            _clear_fit_files={"greedy": {"h": rows, "layers": []}},
        )
        model = SimpleNamespace(predict=lambda features: 4.0, span_allows=lambda f: True)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger._scan_layer_models",
            return_value=model,
        ):
            costs, reason = smart.offline_costs(
                sched, width=4, batch=1, max_ell=10, sum_ell=10,
                buckets=_BUCKETS, fitting=[2, 4, 8, 16],
            )
        self.assertIsNone(reason)
        lam, curve, layer_ms, hold_batch = costs
        self.assertEqual(hold_batch, 1)
        self.assertEqual(lam, 1.0)
        self.assertEqual(layer_ms, 4.0)
        self.assertGreater(smart.c_verify(curve, 17), smart.c_verify(curve, 3))

    def _sched(self, **attrs):
        rows = [
            {"b": 1, "k": k, "bucket": 256, "samples_ms": [40.0 + k / 4.0], "ells": [None]}
            for k in (2, 4, 8, 16)
        ]
        base = dict(
            _clear_fit_ready=True,
            _clear_fit_files={"greedy": {"h": rows, "layers": []}},
        )
        base.update(attrs)
        return SimpleNamespace(**base)

    def _costs(self, sched, span=True):
        model = SimpleNamespace(predict=lambda features: 4.0, span_allows=lambda f: span)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger._scan_layer_models",
            return_value=model,
        ):
            return smart.offline_costs(
                sched, width=4, batch=1, max_ell=10, sum_ell=10,
                buckets=_BUCKETS, fitting=[2, 4, 8, 16],
            )

    def test_rpd_target_waits(self):
        costs, reason = self._costs(
            self._sched(_clear_target_header={"verify_mode": "rpd"})
        )
        self.assertIsNone(costs)
        self.assertEqual(reason, "rpd_target")

    def test_greedy_target_header_is_used(self):
        costs, reason = self._costs(
            self._sched(_clear_target_header={"verify_mode": "greedy"})
        )
        self.assertIsNone(reason)
        self.assertIsNotNone(costs)

    def test_prefix_outside_the_layer_span_waits(self):
        costs, reason = self._costs(self._sched(), span=False)
        self.assertIsNone(costs)
        self.assertEqual(reason, "no_layer_cost")

    def _live_costs(self, live_span, file_span=True):
        file_model = SimpleNamespace(predict=lambda f: 4.0, span_allows=lambda f: file_span)
        live_model = SimpleNamespace(predict=lambda f: 9.0, span_allows=lambda f: live_span)
        live_models = {(4, "graph", 1): live_model}
        sched = self._sched(_clear_ledger=SimpleNamespace(layer_models=live_models))

        def scan(models, width, g, ready):
            return live_model if models is live_models else file_model

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger._scan_layer_models",
            side_effect=scan,
        ):
            return smart.offline_costs(
                sched, width=4, batch=1, max_ell=10, sum_ell=10,
                buckets=_BUCKETS, fitting=[2, 4, 8, 16],
            )

    def test_live_ledger_cell_prices_the_layer(self):
        costs, reason = self._live_costs(live_span=True, file_span=False)
        self.assertIsNone(reason)
        # Span and coefficients both come from the live cell.
        self.assertEqual(costs[2], 9.0)

    def test_live_cell_out_of_span_waits_without_extrapolating(self):
        costs, reason = self._live_costs(live_span=False, file_span=True)
        self.assertIsNone(costs)
        self.assertEqual(reason, "no_layer_cost")

    def _attach(self, costs):
        os.environ["SGLANG_CLEAR_SMART_BUDGET"] = "16"
        plan = _plan()
        plan.flat_k = 4
        with patch.object(smart, "offline_costs", return_value=costs):
            smart.attach(plan, None, greedy=True, max_ell=10, fitting=[2, 4, 8], sum_ell=10)
        return plan

    def _batch_sched(self):
        rows = [
            {"b": b, "k": k, "bucket": 256, "samples_ms": [40.0 + b + k / 4.0], "ells": [None]}
            for b in (1, 2, 4)
            for k in (2, 4, 8, 16)
        ]
        return SimpleNamespace(
            _clear_fit_ready=True,
            _clear_fit_files={"greedy": {"h": rows, "layers": []}},
        )

    def _batch_costs(self, batch):
        model = SimpleNamespace(predict=lambda f: 4.0, span_allows=lambda f: True)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger._scan_layer_models",
            return_value=model,
        ):
            return smart.offline_costs(
                self._batch_sched(), width=4, batch=batch, max_ell=10, sum_ell=10,
                buckets=_BUCKETS, fitting=[2, 4, 8, 16],
            )

    def test_unmeasured_batch_uses_the_next_measured_one(self):
        three, reason = self._batch_costs(3)
        four, _ = self._batch_costs(4)
        self.assertIsNone(reason)
        self.assertEqual(three[3], 4)
        self.assertEqual(three[1], four[1])

    def test_batch_above_prefit_waits(self):
        costs, reason = self._batch_costs(5)
        self.assertIsNone(costs)
        self.assertEqual(reason, "no_batch_cell")

    def test_active_round_clears_tau(self):
        plan = _plan()
        self.assertTrue(plan.use_tau)
        plan = self._attach(((0.5, _CURVE, 2.0, 1), None))
        self.assertFalse(plan.use_tau)
        self.assertIsNone(plan.locked_k)
        self.assertEqual(plan.smart.hold_batch, 1)

    def test_waits_are_counted_across_active_spells(self):
        self._attach((None, "fit_not_ready"))
        self.assertEqual(smart._wait_counts, {"fit_not_ready": 1})
        plan = self._attach(((0.5, _CURVE, 2.0, 1), None))
        self.assertIsNotNone(plan.smart)
        plan = self._attach((None, "fit_not_ready"))
        self.assertEqual(plan.smart_wait, "fit_not_ready")
        self.assertEqual(smart._wait_counts, {"fit_not_ready": 2})

    def test_wait_log_is_rate_limited(self):
        with self.assertLogs(smart.logger.name, level="INFO") as logs:
            for _ in range(5):
                smart._log_wait("no_verify_curve")
        waits = [line for line in logs.output if "smart rule waits" in line]
        # 1st, 2nd and 4th only.
        self.assertEqual(len(waits), 3)

    def test_wait_reason_reaches_the_round_detail(self):
        plan = _plan()
        plan.smart_wait = "no_layer_cost"
        state = _tree(depth=1)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ):
            detail = plan._expect_detail(state, [0.6, 0.2], [0.6, 0.2], object(), keep=4)
        self.assertEqual(detail["smart_wait"], "no_layer_cost")
        self.assertNotIn("smart", detail)

    def test_e_rid_drops_the_top_k_gain_prices(self):
        detail = {"ordered": [0.5, 0.2], "depth": 1, "smart": {"kept": 2}}
        row = ledger_module._rid_detail(detail, 1, None, ratio=1.0)
        self.assertEqual(row["smart"], {"kept": 2, "last": None, "candidates": None})
        self.assertIsNone(row["gain_last"])
        self.assertIsNone(row["gain_next"])

    def test_not_ready_without_a_loaded_fit(self):
        costs, reason = smart.offline_costs(
            SimpleNamespace(), width=4, batch=1, max_ell=10, sum_ell=10,
            buckets=_BUCKETS, fitting=[2, 4],
        )
        self.assertIsNone(costs)
        self.assertEqual(reason, "fit_not_ready")


class TestStartupChecks(_EnvCase):
    def _check(self):
        _check_served_width_env([2, 4, 8, 16], width_mod, 10)

    def _on(self):
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        os.environ["SGLANG_CLEAR_SMART"] = "1"
        os.environ["SGLANG_CLEAR_SMART_BUDGET"] = "32"
        os.environ["SGLANG_CLEAR_FREEZE_W"] = "1"

    def test_default_is_untouched(self):
        self._check()
        self.assertIn("stop=joint", ablation_switch_line())
        self.assertIn("group=whole_batch", ablation_switch_line())
        self.assertIsNone(smart.smart_rule_line())

    def test_valid_settings_start(self):
        self._on()
        self._check()
        os.environ["SGLANG_CLEAR_SMART_ALPHA"] = "1"
        self._check()
        self.assertIn("stop=smart", ablation_switch_line())
        self.assertIn("group=per_tree", ablation_switch_line())
        self.assertIn("budget=32", smart.smart_rule_line())

    def test_top1_ema_requires_a_probability_when_set(self):
        name = "SGLANG_CLEAR_TOP1_EMA_P_INIT"
        for value in ("", "true", "nan", "inf", "0", "-0.1", "1.01"):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                with self.assertRaisesRegex(ValueError, name):
                    self._check()
        for value in ("0.8", "1"):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                self._check()

    def test_w_pgc_is_mutually_exclusive_with_top1_ema(self):
        name = "SGLANG_CLEAR_W_PGC"
        with patch.dict(os.environ, {name: "on"}):
            with self.assertRaisesRegex(ValueError, name):
                self._check()
        with patch.dict(os.environ, {name: "1", "SGLANG_CLEAR_LEDGER": "1"}):
            self._check()
            with patch.dict(os.environ, {"SGLANG_CLEAR_TOP1_EMA_P_INIT": "0.8"}):
                with self.assertRaisesRegex(ValueError, name):
                    self._check()

    def test_w_pgc_requires_value_stopping(self):
        os.environ["SGLANG_CLEAR_W_PGC"] = "1"
        with self.assertRaisesRegex(ValueError, "SGLANG_CLEAR_LEDGER"):
            self._check()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        for name, value in (
            ("SGLANG_CLEAR_LOCK_K", "8"),
            ("SGLANG_CLEAR_FIXED_DEPTH", "4"),
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: value}):
                with self.assertRaisesRegex(ValueError, name):
                    self._check()
        with patch.dict(os.environ, {"SGLANG_CLEAR_STOP_PRESET_K": "1"}):
            self._check()
        self._on()
        with self.assertRaisesRegex(ValueError, "SGLANG_CLEAR_SMART"):
            self._check()

    def test_w_cpg_excludes_w_pgc_and_top1_ema(self):
        name = "SGLANG_CLEAR_W_CPG"
        with patch.dict(os.environ, {name: "on"}):
            with self.assertRaisesRegex(ValueError, name):
                self._check()
        with patch.dict(os.environ, {name: "1", "SGLANG_CLEAR_LEDGER": "1"}):
            self._check()
            for other, value in (
                ("SGLANG_CLEAR_W_PGC", "1"),
                ("SGLANG_CLEAR_TOP1_EMA_P_INIT", "0.8"),
            ):
                with self.subTest(other=other), patch.dict(os.environ, {other: value}):
                    with self.assertRaisesRegex(ValueError, name):
                        self._check()
            with patch.dict(os.environ, {"SGLANG_CLEAR_W_PGC": "0"}):
                self._check()

    def test_w_cpg_requires_value_stopping(self):
        os.environ["SGLANG_CLEAR_W_CPG"] = "1"
        with self.assertRaisesRegex(ValueError, "SGLANG_CLEAR_LEDGER"):
            self._check()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        for name, value in (
            ("SGLANG_CLEAR_LOCK_K", "8"),
            ("SGLANG_CLEAR_FIXED_DEPTH", "4"),
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: value}):
                with self.assertRaisesRegex(ValueError, name):
                    self._check()
        with patch.dict(os.environ, {"SGLANG_CLEAR_STOP_PRESET_K": "1"}):
            self._check()
        self._on()
        with self.assertRaisesRegex(ValueError, "SGLANG_CLEAR_SMART"):
            self._check()

    def test_w_cpg_trace_requires_a_nonnegative_round_budget(self):
        name = "SGLANG_CLEAR_W_CPG_TRACE_ROUNDS"
        for value in ("", "-1", "1.5"):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                with self.assertRaisesRegex(ValueError, name):
                    self._check()
        for value in ("0", "2"):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                self._check()

    def test_top1_ema_trace_requires_a_nonnegative_round_budget(self):
        name = "SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS"
        for value in ("", "-1", "1.5"):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                with self.assertRaisesRegex(ValueError, name):
                    self._check()
        for value in ("0", "2"):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                self._check()

    def test_fewer_than_three_verify_tiers_are_rejected(self):
        self._on()
        with patch.object(width_mod, "VERIFY_KS", [8, 16]):
            with self.assertRaises(ValueError):
                smart.check_smart_env()

    def test_bad_settings_are_rejected(self):
        cases = [
            {"SGLANG_CLEAR_SMART": "on"},
            {"SGLANG_CLEAR_SMART_BUDGET": "32"},
            {"SGLANG_CLEAR_SMART_ALPHA": "0.5"},
            {"SGLANG_CLEAR_SMART": "1", "SGLANG_CLEAR_FREEZE_W": "1",
             "SGLANG_CLEAR_LEDGER": "1"},
            {"SGLANG_CLEAR_SMART": "1", "SGLANG_CLEAR_SMART_BUDGET": "32",
             "SGLANG_CLEAR_LEDGER": "1"},
            # Everything else valid, but the ledger is off.
            {"SGLANG_CLEAR_SMART": "1", "SGLANG_CLEAR_SMART_BUDGET": "32",
             "SGLANG_CLEAR_FREEZE_W": "1"},
        ]
        for extra in (
            {"SGLANG_CLEAR_SMART_BUDGET": "0"},
            {"SGLANG_CLEAR_SMART_BUDGET": "x"},
            {"SGLANG_CLEAR_SMART_ALPHA": "0"},
            {"SGLANG_CLEAR_SMART_ALPHA": "1.5"},
            {"SGLANG_CLEAR_SMART_ALPHA": "x"},
            {"SGLANG_CLEAR_FIXED_DEPTH": "5"},
            {"SGLANG_CLEAR_LOCK_K": "16"},
            {"SGLANG_CLEAR_STOP_PRESET_K": "1"},
            {"SGLANG_CLEAR_GROUP_SELECT": "1"},
            {"SGLANG_CLEAR_PRICE_SCALE": "2"},
        ):
            case = {
                "SGLANG_CLEAR_LEDGER": "1",
                "SGLANG_CLEAR_SMART": "1",
                "SGLANG_CLEAR_SMART_BUDGET": "32",
                "SGLANG_CLEAR_FREEZE_W": "1",
            }
            case.update(extra)
            cases.append(case)
        for case in cases:
            with self.subTest(case=case), patch.dict(os.environ, case):
                with self.assertRaises(ValueError):
                    self._check()


if __name__ == "__main__":
    unittest.main()
