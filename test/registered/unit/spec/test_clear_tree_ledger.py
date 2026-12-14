"""CPU checks for the CLEAR_TREE_REMOTE shadow ledger.

The ledger must not change width or tau. These tests stay on the pure
accounting object.
"""

import contextlib
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.clear_tree_remote.clear_tree_layout import (
    align_draft_row,
    build_tree_from_parents,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
    ClearTreeConfig,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
    _cut_deferred,
    grow_active_layers,
)
from sglang.srt.speculative.clear_tree_remote import clear_tree_policy as policy
from sglang.srt.speculative.clear_tree_remote import clear_tree_ledger as ledger_module
from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay
from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
    RoundPlan,
    accept_ratio,
    attach_round,
    choose_build_width,
    flat_width,
    _marginal_gain,
    _raw_marginal,
    gain_ratio,
    ingest_verify_samples,
    install_fallback_plan,
    compare_price,
    keep_by_net_benefit,
    layer_should_continue,
    make_round,
    note_verified,
    on_external_event,
    observe_accept,
    observe_price,
    observe_verify,
    persistent_width,
    predict_verify_ms,
    request_terms,
    reset_gain_calibration,
    reset_policy,
    select_continuing,
    seed_estimate,
    settle_verified,
    theta,
    truncate_columns,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
    _freeze_layer_rows,
    _schedule_ms,
    _select_replay_k,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import (
    ClearTreeState,
    acceptance_mass,
    depth_rule,
    step_after_layer,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
    assign_persistent_width,
    batch_bucket,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
    apply_clear_tree_settings,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
    ClearAction,
    ClearBatchRequest,
    ClearDraftRequest,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_transport import (
    _pack_request,
    _unpack_request,
)
from sglang.srt.speculative.standalone_remote.sr_protocol import (
    SRAction,
    SRBatchRequest,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
    LAYER_MIN_SAMPLES,
    LAYER_RIDGE,
    LAYER_SPIKE_RATIO,
    VERIFY_MIN_SAMPLES,
    VERIFY_TIMING_FIELDS,
    ClearLedger,
    VerifyWallTimer,
    _new_layer_model,
    attach_layer_slope_priors,
    clip_layer_sample,
    predict_layer_ms,
    note_packet,
    push_verify_sample,
    restore_verify_samples,
    take_verify_samples,
    FORGET,
    ForgettingRegressor,
    consume_verify_device,
    emit_verify_device,
    graph_bucket,
    layer_graph_bs,
    layer_sum_ell_slope,
    note_target_prefill,
    read_verify_host_us,
    reset_target_verify_model,
    runtime_kv_buckets,
    smallest_bucket,
    target_verify_record,
    target_verify_samples,
)
from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
    SRRoundMetrics,
)
from sglang.srt.speculative.tree_attn_fallback import select_tree_kv_bucket
from sglang.test.ci.ci_register import register_cpu_ci

try:
    from sglang.test.test_utils import CustomTestCase
except Exception:
    CustomTestCase = unittest.TestCase

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

_LEDGER_ENV = (
    "SGLANG_CLEAR_LEDGER",
    "SGLANG_CLEAR_TARGET_BACKEND",
    "SGLANG_CLEAR_NPU_KV_BUCKETS",
    "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
    "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
    "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
)


def _step(ledger, rids, prefix, rpc, now, width=8, recv_queued=False):
    return ledger.on_packet(
        "step",
        rids,
        "sess",
        rpc,
        prefix,
        width,
        now=now,
        recv_queued=recv_queued,
    )


def _pin_verify_ks(test, ks=(8, 16, 32)):
    """Keep one probe scenario on the previous verify tiers, then restore."""
    from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
        install_candidates,
    )

    install_candidates(None, ks)
    test.addCleanup(lambda: install_candidates(None, None))


@contextlib.contextmanager
def _default_width_env():
    """The default width rule and KV buckets, whatever the shell exports."""
    with patch.dict(os.environ):
        for name in ("SGLANG_CLEAR_WPAIR_RULE", "SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"):
            os.environ.pop(name, None)
        yield


class ClearTreeLedgerTest(CustomTestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in _LEDGER_ENV}
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        os.environ.pop("SGLANG_CLEAR_ACCEPT_HALF_LIFE", None)
        os.environ.pop("SGLANG_CLEAR_ACCEPT_PER_REQUEST", None)
        os.environ.pop("SGLANG_CLEAR_ACCEPT_BIN_WIDTH", None)
        reset_target_verify_model()
        reset_policy()
        reset_gain_calibration()

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_time_ledger_and_floor(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 10.0)
        ledger.mark_stop(10.0)
        ledger.mark_send(10.25)
        ledger.mark_post(10.30)
        record = _step(ledger, ["a"], [32], 2, 10.40, recv_queued=True)

        self.assertEqual(record["t_k_us"], 400000)
        self.assertTrue(record["draft_floor"])
        self.assertFalse(record["excluded"])
        self.assertEqual(ledger.verify_samples, 0)

    def test_floor_follows_receive_queue_not_idle_or_post_time(self):
        for recv_queued in (False, True):
            for post_time in (None, 1.2):
                with self.subTest(recv_queued=recv_queued, post_time=post_time):
                    ledger = ClearLedger(active_rids=["a"])
                    _step(ledger, ["a"], [8], 1, 1.0)
                    ledger.mark_stop(1.0)
                    ledger.mark_send(1.1)
                    if post_time is not None:
                        ledger.mark_post(post_time)
                    ledger.note_idle()
                    record = _step(
                        ledger,
                        ["a"],
                        [8],
                        2,
                        1.5,
                        recv_queued=recv_queued,
                    )
                    self.assertEqual(record["draft_floor"], recv_queued)
                    self.assertFalse(record["excluded"])
                    self.assertEqual(ledger.verify_samples, int(not recv_queued))
                    self.assertEqual(record["post_ms"], 0.0)
                    self.assertEqual(record["policy_ms"], 0.0)
                    self.assertAlmostEqual(
                        record["wait_ms"], 0.0 if post_time is None else 300.0
                    )

    def test_round_logs_are_deferred_ordered_and_flushed_once(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        ledger.queue_layer(
            {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 8,
                "host_us": 1000,
                "gpu_us": 1000,
                "path": "graph",
                "post_reply": False,
            }
        )
        ledger.mark_stop(1.1)
        ledger.mark_send(1.2)
        with patch.object(ledger_module, "_emit") as emit:
            closed = _step(ledger, ["a"], [9], 2, 1.5)
            emit.assert_not_called()
            self.assertEqual(
                [kind for kind, _record in ledger.pending_logs],
                ["d_round", "d_layer"],
            )
            replay_record = {"rounds": 1}
            ledger.queue_log("d_replay", replay_record)
            ledger.flush_logs()
            self.assertEqual(
                [call.args[0] for call in emit.call_args_list],
                ["d_round", "d_layer", "d_replay"],
            )
            self.assertIs(emit.call_args_list[0].args[1], closed)
            self.assertIs(emit.call_args_list[-1].args[1], replay_record)
            self.assertFalse(ledger.pending_logs)
            ledger.flush_logs()
            self.assertEqual(emit.call_count, 3)
        self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 1)

    def test_idle_flushes_logs_without_dropping_open_round(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        opened = ledger.open
        record = {"rpc_seq": 0}
        ledger.queue_log("d_round", record)
        with patch.object(ledger_module, "_emit") as emit:
            ledger.note_idle()
            ledger.note_idle()
        emit.assert_called_once_with("d_round", record)
        self.assertFalse(ledger.pending_logs)
        self.assertIs(ledger.open, opened)
        self.assertEqual(ledger.active_rids, {"a"})

    def test_flush_continues_after_a_diagnostic_failure(self):
        ledger = ClearLedger()
        ledger.queue_log("d_round", {"rpc_seq": 1})
        ledger.queue_log("d_replay", {"rounds": 1})
        with patch.object(
            ledger_module, "_emit", side_effect=[RuntimeError("log failed"), None]
        ) as emit:
            ledger.flush_logs()
            ledger.flush_logs()
        self.assertEqual(emit.call_count, 2)
        self.assertFalse(ledger.pending_logs)

    def test_nested_policy_timing_and_post_accounting(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        scheduler = SimpleNamespace(_clear_ledger=ledger)
        owner = SimpleNamespace(_scheduler=scheduler)

        @ledger_module.policy_timed
        def inner(_owner):
            return 7

        @ledger_module.policy_timed
        def outer(_scheduler):
            return inner(owner)

        with patch.object(
            ledger_module.time, "perf_counter", side_effect=[2.0, 2.005, 3.0, 3.002]
        ) as clock:
            self.assertEqual(outer(scheduler), 7)
            self.assertEqual(inner(owner), 7)
        self.assertEqual(clock.call_count, 4)
        self.assertEqual(scheduler._clear_policy_depth, 0)
        self.assertAlmostEqual(ledger.open.policy_ms, 7.0)
        ledger_module.add_post_ms(scheduler, 2.0)
        ledger_module.add_post_ms(scheduler, 3.0)
        ledger_module.add_post_ms(scheduler, -100.0)
        ledger.mark_stop(1.1)
        ledger.mark_send(1.2)
        ledger.mark_post(1.3)
        record = _step(ledger, ["a"], [9], 2, 1.5)
        self.assertAlmostEqual(record["policy_ms"], 7.0)
        self.assertAlmostEqual(record["post_ms"], 5.0)
        self.assertAlmostEqual(record["wait_ms"], 200.0)
        self.assertEqual(ledger.open.policy_ms, 0.0)
        self.assertEqual(ledger.open.post_ms, 0.0)

    def test_disabled_policy_timing_keeps_controller_behavior_without_clock(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        scheduler = SimpleNamespace(_clear_ledger=ledger)

        @ledger_module.policy_timed
        def controller(_scheduler):
            return "kept"

        with patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "0"}), patch.object(
            ledger_module.time, "perf_counter"
        ) as clock:
            self.assertEqual(controller(scheduler), "kept")
        clock.assert_not_called()
        self.assertEqual(ledger.open.policy_ms, 0.0)

    def test_policy_timing_restores_depth_after_failure(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        scheduler = SimpleNamespace(_clear_ledger=ledger)

        @ledger_module.policy_timed
        def fail(_scheduler):
            raise ValueError("controller failed")

        with patch.object(ledger_module.time, "perf_counter", side_effect=[2.0, 2.004]):
            with self.assertRaisesRegex(ValueError, "controller failed"):
                fail(scheduler)
        self.assertEqual(scheduler._clear_policy_depth, 0)
        self.assertAlmostEqual(ledger.open.policy_ms, 4.0)

    def test_price_uses_open_to_recv_minus_prefill(self):
        reset_policy()
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [10], 1, 10.0)
        ledger.add_draft_prefill(0.02)
        ledger.mark_stop(10.10)
        ledger.mark_send(10.12)
        ledger.mark_post(10.13)
        closed = _step(ledger, ["a"], [14], 2, 10.40)
        self.assertTrue(closed["price_kept"])
        self.assertEqual(closed["price_tokens"], 4)
        self.assertAlmostEqual(closed["price_ms"], 380.0)
        self.assertAlmostEqual(theta(1), 4.0 / 380.0)

        ledger.mark_stop(10.50)
        ledger.mark_send(10.55)
        ledger.mark_post(10.56)
        ledger.note_idle()
        later = _step(ledger, ["a"], [40], 3, 11.40)
        self.assertTrue(later["price_kept"])
        self.assertFalse(later["excluded"])
        self.assertAlmostEqual(theta(1), 15.0 / 690.0)

    def test_wait_is_not_an_empty_server(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.0)
        ledger.mark_post(1.01)
        ledger.note_idle()
        record = _step(ledger, ["a"], [8], 2, 1.05)

        self.assertFalse(record["draft_floor"])
        self.assertFalse(record["excluded"])
        self.assertEqual(ledger.verify_samples, 1)
        self.assertEqual(ledger.active_rids, {"a"})

    def test_three_exclusions(self):
        fresh = ClearLedger()
        _step(fresh, ["a"], [4], 1, 1.0)
        fresh.mark_stop(1.0)
        fresh.mark_send(1.1)
        fresh.mark_post(1.2)
        fresh.note_idle()
        before = theta(1)
        idle = _step(fresh, ["a"], [4], 2, 1.4)
        self.assertIn("idle_start", idle["exclude_reason"])
        self.assertEqual(fresh.verify_samples, 0)
        self.assertFalse(idle["price_kept"])
        self.assertEqual(idle["price_tokens"], 0)
        self.assertAlmostEqual(idle["price_ms"], 400.0)
        self.assertEqual(idle["gap_rpc"], [])
        self.assertEqual(theta(1), before)

        prefill = ClearLedger(active_rids=["a"])
        _step(prefill, ["a"], [4], 1, 1.0)
        prefill.mark_stop(1.0)
        prefill.mark_send(1.1)
        prefill.mark_post(1.2)
        self.assertIsNone(
            prefill.on_packet("prefill", ["b"], "sess", 2, [9], 8, now=1.3)
        )
        prefill.note_idle()
        held = _step(prefill, ["a"], [4], 3, 1.5)
        self.assertIn("prefill", held["exclude_reason"])
        self.assertEqual(prefill.verify_samples, 0)
        self.assertFalse(held["price_kept"])
        self.assertEqual(held["price_tokens"], 0)
        self.assertAlmostEqual(held["price_ms"], 500.0)
        self.assertEqual(held["gap_rpc"], [2])
        self.assertEqual(theta(1), before)

        grown = ClearLedger(active_rids=["a"])
        _step(grown, ["a"], [4], 1, 1.0)
        grown.mark_stop(1.0)
        grown.mark_send(1.1)
        grown.mark_post(1.2)
        grown.note_idle()
        added = _step(grown, ["a", "b"], [4, 8], 2, 1.5)
        self.assertIn("new_rid", added["exclude_reason"])
        self.assertEqual(grown.verify_samples, 0)
        self.assertFalse(added["price_kept"])
        self.assertEqual(added["price_tokens"], 0)
        self.assertAlmostEqual(added["price_ms"], 500.0)
        self.assertEqual(added["gap_rpc"], [])
        self.assertEqual(theta(1), before)

    def test_target_prefill_log_stays_off_the_step(self):
        record = note_target_prefill("sess", 7, ["a"], 10000)
        self.assertEqual(
            record,
            {
                "action": "prefill",
                "session_id": "sess",
                "rpc_seq": 7,
                "rids": ["a"],
                "wall_us": 10000,
            },
        )
        self.assertIsNone(note_target_prefill("sess", 8, ["a"], 10000, 1))

    def test_bonus_hit_skips_layer_regression(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 1.0)
        ledger.note_bonus_hit("a")
        ledger.queue_layer(
            {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 16,
                "host_us": 1000,
                "gpu_us": 4000,
                "path": "graph",
                "post_reply": False,
            }
        )
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.note_idle()
        record = _step(ledger, ["a"], [16], 2, 1.4)

        self.assertEqual(record["bonus_hit_rids"], ["a"])
        self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 1)

    def test_layer_line_and_graph_bucket(self):
        self.assertEqual(graph_bucket(1), 1)
        self.assertEqual(graph_bucket(3), 4)
        self.assertEqual(graph_bucket(4), 4)

        reg = ForgettingRegressor(3, 4)
        points = [(1, 1), (2, 1), (1, 2), (2, 3), (4, 1), (1, 4), (3, 3), (2, 2)]
        for x1, x2 in points:
            reg.update([1.0, float(x1), float(x2)], 1.0 + 2.0 * x1 + 3.0 * x2)
        pred = reg.predict([1.0, 5.0, 5.0])
        self.assertIsNotNone(pred)
        self.assertAlmostEqual(pred, 1.0 + 10.0 + 15.0, places=3)

    def test_verify_prediction_waits_for_six_samples(self):
        ledger = ClearLedger(active_rids=["a"])
        closed = []
        for index in range(VERIFY_MIN_SAMPLES + 1):
            if index == 0:
                _step(ledger, ["a"], [20], 1, 0.0)
            ledger.mark_stop(float(index))
            ledger.mark_send(float(index))
            ledger.mark_post(float(index) + 0.002)
            ledger.note_idle()
            nxt = index + 1
            closed.append(
                _step(ledger, ["a"], [20 + nxt], nxt + 1, float(index) + 0.01)
            )
        self.assertIsNone(closed[VERIFY_MIN_SAMPLES - 1]["verify_pred_ms"])
        self.assertIsNotNone(closed[VERIFY_MIN_SAMPLES]["verify_pred_ms"])
        self.assertEqual(ledger.verify_samples, VERIFY_MIN_SAMPLES + 1)

    def test_npu_draft_keeps_t_k_out_of_the_verify_model(self):
        ledger = ClearLedger(backend="npu", active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.0)
        ledger.mark_post(1.01)
        ledger.note_idle()
        record = _step(ledger, ["a"], [8], 2, 1.05)

        self.assertFalse(record["draft_floor"])
        self.assertFalse(record["excluded"])
        self.assertEqual(record["t_k_us"], 50000)
        self.assertEqual(record["kv_bucket"], 256)
        self.assertFalse(record["over_bucket"])
        self.assertFalse(record["verify_fit"])
        self.assertIsNone(record["verify_pred_ms"])
        self.assertEqual(ledger.verify_samples, 0)
        self.assertIsNone(ledger.verify_model)

    def test_target_device_us_fits_graph_rounds_only(self):
        closed = []
        for index in range(VERIFY_MIN_SAMPLES + 1):
            closed.append(
                target_verify_record(
                    rank=0,
                    batch_size=1,
                    k=4,
                    seq_lens=[20 + index],
                    ran_graph=True,
                    kv_bucket=256,
                    device_us=33000,
                    verify_id=index + 1,
                )
            )
        self.assertIsNone(closed[VERIFY_MIN_SAMPLES - 1]["verify_pred_ms"])
        self.assertTrue(closed[VERIFY_MIN_SAMPLES - 1]["verify_fit"])
        self.assertIsNotNone(closed[VERIFY_MIN_SAMPLES]["verify_pred_ms"])
        self.assertAlmostEqual(
            closed[VERIFY_MIN_SAMPLES]["verify_pred_ms"], 33.0, places=2
        )
        self.assertEqual(target_verify_samples(), VERIFY_MIN_SAMPLES + 1)

        before = target_verify_samples()
        eager = target_verify_record(
            rank=0,
            batch_size=1,
            k=4,
            seq_lens=[40],
            ran_graph=False,
            kv_bucket=256,
            device_us=33000,
        )
        over = target_verify_record(
            rank=0,
            batch_size=1,
            k=4,
            seq_lens=[5000],
            ran_graph=True,
            kv_bucket=None,
            device_us=60000,
        )
        pending = target_verify_record(
            rank=0,
            batch_size=1,
            k=4,
            seq_lens=[80],
            ran_graph=True,
            kv_bucket=256,
        )
        self.assertEqual(eager["path"], "eager")
        self.assertFalse(eager["verify_fit"])
        self.assertEqual(over["path"], "eager")
        self.assertFalse(over["verify_fit"])
        self.assertFalse(pending["verify_fit"])
        self.assertIsNone(pending["device_us"])
        self.assertEqual(target_verify_samples(), before)

    def test_target_verify_over_bucket_is_eager(self):
        buckets = (256, 512)
        self.assertEqual(
            smallest_bucket(100, buckets), select_tree_kv_bucket(100, buckets)
        )
        self.assertEqual(
            smallest_bucket(300, buckets), select_tree_kv_bucket(300, buckets)
        )
        self.assertIsNone(smallest_bucket(900, buckets))
        self.assertIsNone(select_tree_kv_bucket(900, buckets))

        inside = target_verify_record(
            rank=0,
            batch_size=2,
            k=8,
            seq_lens=[100, 200],
            ran_graph=True,
            kv_bucket=256,
        )
        self.assertEqual(inside["path"], "graph")
        self.assertFalse(inside["over_bucket"])
        self.assertIsNone(inside["verify_host_us"])
        self.assertIsNone(inside["device_us"])

        timed = target_verify_record(
            rank=0,
            batch_size=1,
            k=4,
            seq_lens=[300],
            ran_graph=True,
            kv_bucket=512,
            verify_host_us=1234,
            device_us=1100,
            verify_id=7,
            rpc_seq=9,
        )
        self.assertEqual(timed["verify_host_us"], 1234)
        self.assertEqual(timed["device_us"], 1100)
        self.assertEqual(timed["sum_ell"], 300)
        self.assertEqual(timed["verify_id"], 7)
        self.assertEqual(timed["rpc_seq"], 9)

        outside = target_verify_record(
            rank=0,
            batch_size=1,
            k=8,
            seq_lens=[4000],
            ran_graph=True,
            kv_bucket=None,
        )
        self.assertEqual(outside["path"], "eager")
        self.assertTrue(outside["over_bucket"])
        self.assertIsNone(
            target_verify_record(
                rank=1,
                batch_size=1,
                k=8,
                seq_lens=[1],
                ran_graph=True,
                kv_bucket=256,
            )
        )

    def test_target_verify_timing_fields(self):
        plain = target_verify_record(
            rank=0, batch_size=1, k=4, seq_lens=[30], ran_graph=True, kv_bucket=256
        )
        for name in VERIFY_TIMING_FIELDS:
            self.assertIn(name, plain)
            self.assertIsNone(plain[name])
        timed = target_verify_record(
            rank=0,
            batch_size=4,
            k=16,
            seq_lens=[30, 40, 50, 60],
            ran_graph=True,
            kv_bucket=256,
            timing={
                "verify_wall_us": 47000,
                "accept_ready_us": 45500.7,
                "rpd_build_us": 0,
                "rpd_stats_us": -1,
                "rpd_select_us": float("nan"),
                "rpd_mask_us": True,
                "extra_us": 5,
            },
        )
        self.assertEqual(timed["verify_wall_us"], 47000)
        self.assertEqual(timed["accept_ready_us"], 45500)
        self.assertEqual(timed["rpd_build_us"], 0)
        self.assertIsNone(timed["rpd_stats_us"])
        self.assertIsNone(timed["rpd_select_us"])
        self.assertIsNone(timed["rpd_mask_us"])
        self.assertNotIn("extra_us", timed)
        self.assertIsNone(
            target_verify_record(
                rank=0,
                batch_size=1,
                k=4,
                seq_lens=[30],
                ran_graph=True,
                kv_bucket=256,
                timing="bad",
            )["verify_wall_us"]
        )

    def test_verify_wall_timer_stamps_the_accept_ready_hook(self):
        calls = []

        def hook(batch):
            calls.append(batch)
            return "sent"

        batch = SimpleNamespace(sr_accept_ready_hook=hook)
        timer = VerifyWallTimer(batch)
        self.assertIsNot(batch.sr_accept_ready_hook, hook)
        self.assertEqual(batch.sr_accept_ready_hook(batch), "sent")
        first = timer.ready
        batch.sr_accept_ready_hook(batch)
        self.assertEqual(calls, [batch, batch])
        self.assertEqual(timer.ready, first)
        timer.stop()
        self.assertIs(batch.sr_accept_ready_hook, hook)
        fields = timer.fields()
        self.assertGreaterEqual(fields["accept_ready_us"], 0)
        self.assertGreaterEqual(fields["verify_wall_us"], fields["accept_ready_us"])

        # No hook: nothing is installed and accept_ready_us stays null.
        bare = SimpleNamespace()
        timer = VerifyWallTimer(bare)
        timer.stop()
        self.assertFalse(hasattr(bare, "sr_accept_ready_hook"))
        self.assertIsNone(timer.fields()["accept_ready_us"])
        self.assertIsNotNone(timer.fields()["verify_wall_us"])

        # A hook the scheduler replaced during verify is left alone.
        batch = SimpleNamespace(sr_accept_ready_hook=hook)
        timer = VerifyWallTimer(batch)
        batch.sr_accept_ready_hook = None
        timer.stop()
        self.assertIsNone(batch.sr_accept_ready_hook)
        self.assertIsNone(timer.fields()["accept_ready_us"])

    def test_verify_host_us_reads_the_existing_counter(self):
        metrics = SimpleNamespace(_round_host={"verify_forward": 0.00125})
        self.assertEqual(read_verify_host_us(metrics), 1250)
        self.assertIsNone(read_verify_host_us(SimpleNamespace(_round_host={})))

    def test_ledger_device_event_is_every_round_and_polled_without_sync(self):
        start, end = Mock(), Mock()
        end.query.side_effect = [False, True]
        start.elapsed_time.return_value = 1.5
        metrics = SRRoundMetrics(
            "Target", SimpleNamespace(Event=Mock(side_effect=[start, end]))
        )
        metrics._clear_ledger_device = True
        metrics._clear_device_emit = emit_verify_device
        self.assertNotEqual(metrics.rounds, 15)
        with metrics.round():
            with metrics.phase("verify_forward", device=True):
                pass
        self.assertFalse(metrics.pending)
        self.assertEqual(len(metrics._clear_device_open), 1)
        meta = {"verify_id": 3, "rpc_seq": 8, "sum_ell": 400, "kv_bucket": 512}
        self.assertIsNone(consume_verify_device(metrics, meta))
        self.assertFalse(metrics._clear_device_open)
        self.assertEqual(len(metrics._clear_device_pending), 1)
        logged = []

        def capture(fmt, kind, payload):
            logged.append((kind, payload))

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.logger.info",
            side_effect=capture,
        ):
            metrics.poll()
        self.assertFalse(metrics._clear_device_pending)
        self.assertFalse(metrics.device_samples)
        end.synchronize.assert_not_called()
        kind, payload = logged[0]
        self.assertEqual(kind, "t_verify_device")
        self.assertIn('"device_us":1500', payload)
        self.assertIn('"sum_ell":400', payload)
        self.assertIn('"kv_bucket":512', payload)
        self.assertIn('"rpc_seq":8', payload)
        self.assertIn('"verify_fit":false', payload)
        self.assertEqual(target_verify_samples(), 0)

    def test_late_device_event_fits_without_sync(self):
        start, end = Mock(), Mock()
        end.query.side_effect = [False, True]
        start.elapsed_time.return_value = 39.0
        metrics = SRRoundMetrics(
            "Target", SimpleNamespace(Event=Mock(side_effect=[start, end]))
        )
        metrics._clear_ledger_device = True
        metrics._clear_device_emit = emit_verify_device
        with metrics.round():
            with metrics.phase("verify_forward", device=True):
                pass
        meta = {
            "verify_id": 4,
            "rpc_seq": 9,
            "sum_ell": 200,
            "kv_bucket": 256,
            "b": 1,
            "k": 16,
            "ran_graph": True,
        }
        self.assertIsNone(consume_verify_device(metrics, meta))
        logged = []

        def capture(fmt, kind, payload):
            logged.append((kind, payload))

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.logger.info",
            side_effect=capture,
        ):
            metrics.poll()
        end.synchronize.assert_not_called()
        self.assertEqual(target_verify_samples(), 1)
        kind, payload = logged[0]
        self.assertEqual(kind, "t_verify_device")
        self.assertIn('"device_us":39000', payload)
        self.assertIn('"verify_fit":true', payload)


class TestFlatWidthOnlineK(CustomTestCase):
    def setUp(self):
        # Tests here set the accept-ratio switches; restore the environment
        # after each one so the next test starts from the defaults.
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
            "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
            "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
        ):
            os.environ.pop(name, None)
        reset_policy()

    def test_price_ema_floor_leaves_the_cumulative_ratio(self):
        for _ in range(20):
            observe_price(1, 10.0, 10.0)
        self.assertAlmostEqual(theta(1), 1.0)
        observe_price(1, 0.0, 10.0)
        self.assertAlmostEqual(theta(1), 0.95)
        self.assertNotAlmostEqual(theta(1), 200.0 / 210.0)

    def test_unseen_batch_uses_the_other_batch_prior(self):
        observe_price(1, 10.0, 10.0)
        self.assertAlmostEqual(theta(2), 2.0)
        sched = SimpleNamespace(_clear_ledger=False)
        reqs = [
            SimpleNamespace(rid="a", origin_input_ids=[1], output_ids=[]),
            SimpleNamespace(rid="b", origin_input_ids=[1], output_ids=[]),
        ]
        plan = make_round(sched, reqs)
        self.assertAlmostEqual(plan.theta_value, 2.0)
        observe_price(4, 20.0, 40.0)
        self.assertAlmostEqual(theta(2), 2.0**-0.5)

    def test_subtracting_prefill_differs_from_dropping_the_round(self):
        report = compare_price(
            [
                {
                    "b": 1,
                    "price_tokens": 10,
                    "price_ms": 10.0,
                    "price_kept": True,
                    "exclude_reason": [],
                    "gap_rpc": [],
                },
                {
                    "b": 1,
                    "price_tokens": 2,
                    "price_ms": 20.0,
                    "price_kept": False,
                    "exclude_reason": ["prefill"],
                    "gap_rpc": [7],
                },
                {
                    "b": 1,
                    "price_tokens": 100,
                    "price_ms": 10.0,
                    "price_kept": False,
                    "exclude_reason": ["finish"],
                    "gap_rpc": [8],
                },
                {
                    "b": 1,
                    "price_tokens": 4,
                    "price_ms": 10.0,
                    "price_kept": False,
                    "exclude_reason": ["idle_start"],
                    "gap_rpc": [],
                },
            ],
            [{"rpc_seq": 7, "wall_us": 10000, "action": "prefill"}],
        )
        self.assertAlmostEqual(report[1]["discard"], 1.0)
        self.assertAlmostEqual(report[1]["deduct"], 16.0 / 30.0)
        self.assertAlmostEqual(report[1]["relative"], 14.0 / 30.0)

    def test_flat_width(self):
        self.assertEqual(flat_width(1), 8)
        self.assertEqual(flat_width(2), 4)
        self.assertEqual(flat_width(8), 4)

    def test_layer_forward_drops_one_request(self):
        width = 4
        vocab = 8
        config = ClearTreeConfig(width=width, tau=0.4, max_depth=8)
        cached = [0, 0]
        calls = []

        class _DropSecond:
            def begin_layer(self, states):
                self.peers = list(states)

            def should_grow(self, state):
                if int(state.depth) >= int(state.config.max_depth) - 1:
                    return False
                if int(state.depth) <= 1:
                    return True
                if int(state.depth) >= 3:
                    return False
                return state is self.peers[0]

            def verify_k(self, state):
                return width

            def note(self, state, keep, verify=None):
                return None

        def forward_active(steps, indices):
            calls.append(list(indices))
            for index in indices:
                cached[index] += width
            rows = torch.full((len(indices), width, vocab), -8.0)
            for rank in range(min(width + 1, vocab)):
                rows[:, :, rank] = float(6 - rank)
            return rows

        tail = torch.full((vocab,), -8.0)
        for rank in range(min(width + 1, vocab)):
            tail[rank] = float(6 - rank)
        scheduler = SimpleNamespace(
            _clear_round_plan=_DropSecond(),
            _clear_round_rids=["a", "b"],
            _clear_round_prefixes=[4, 9],
        )
        windows = grow_active_layers(
            config, [tail.clone(), tail.clone()], forward_active, scheduler
        )
        self.assertEqual(calls[0], [0, 1])
        self.assertEqual(calls[1], [0])
        stopped = cached[1]
        self.assertEqual(stopped, width)
        self.assertGreater(cached[0], stopped)
        self.assertEqual(len(windows), 2)
        self.assertTrue(windows[0][0])
        self.assertTrue(windows[1][0])

    def test_each_layer_shape_is_priced_once_across_k(self):
        times = {8: 1.0, 16: 1.0, 32: 1.0}
        rows = [
            {
                "item": name,
                "e": dict.fromkeys(times, 1.0),
                "g": dict.fromkeys(times, gain),
                "c": 1.0,
                "ell": prefix,
            }
            for name, gain, prefix in (("good", 2.0, 4), ("poor", 0.0, 8))
        ]
        for active in (1, 2):
            with self.subTest(active=active):
                cost = Mock(side_effect=lambda m, _ell: 0.1 if m == 1 else None)
                slope = Mock(return_value=0.0)
                kept = keep_by_net_benefit(
                    rows[:active],
                    theta=1.0,
                    verify_times=times,
                    layer_cost=cost,
                    kappa=slope,
                )
                self.assertEqual(kept, ["good"])
                expected = [(1, 4)] if active == 1 else [(1, 4), (2, 12)]
                self.assertEqual([call.args for call in cost.call_args_list], expected)
                self.assertEqual(slope.call_count, 0 if active == 1 else 2)

    def test_round_reuses_scores_until_the_next_layer(self):
        state = _rows_state([[0.5, 0.25], [0.125, 0.0625]], "live", 4)
        state.depth = 1
        plan = _value_plan()
        plan._time = lambda _k: 1.0
        plan._layer_cost = lambda _active, _ell: 0.1
        plan.bind_states([state])
        with patch.object(policy, "_path_scores", wraps=policy._path_scores) as scores:
            plan.begin_layer([state])
            plan.should_grow(state)
            self.assertEqual(plan._values([state], include_gain=False)[8], -0.25)
            keep = plan.verify_k(state)
            plan.note(state, keep)
            scores.assert_called_once_with(state)

            state.depth = 2
            plan.begin_layer([state])
            plan.should_grow(state)
            self.assertEqual(plan._values([state], include_gain=False)[8], -0.0625)
            self.assertEqual(scores.call_count, 2)

    def test_only_the_positive_net_request_continues(self):
        good = _rows_state([[0.5, 0, 0, 0, 0, 0, 0, 0]], "good", 1)
        poor = _rows_state([[0.05, 0, 0, 0, 0, 0, 0, 0]], "poor", 100)
        kept = select_continuing(
            [good, poor],
            [good, poor],
            theta=1.0,
            verify_times={8: 1.0, 16: 1.0, 32: 1.0},
            layer_cost=lambda active, _ell: 0.05 if int(active) == 1 else 0.5,
            kappa=0.1,
        )
        self.assertEqual([item.rid for item in kept], ["good"])

    def test_a_step_in_layer_cost_can_keep_fewer_requests(self):
        first = _rows_state([[0.5, 0, 0, 0, 0, 0, 0, 0]], "first", 4)
        second = _rows_state([[0.4, 0, 0, 0, 0, 0, 0, 0]], "second", 4)
        times = {8: 1.0, 16: 1.0, 32: 1.0}
        flat = select_continuing(
            [first, second],
            [first, second],
            theta=1.0,
            verify_times=times,
            layer_cost=lambda _active, _ell: 0.01,
            kappa=0.0,
        )
        stepped = select_continuing(
            [first, second],
            [first, second],
            theta=1.0,
            verify_times=times,
            layer_cost=lambda active, _ell: 0.01 if int(active) == 1 else 10.0,
            kappa=0.0,
        )
        self.assertEqual({item.rid for item in flat}, {"first", "second"})
        self.assertEqual([item.rid for item in stepped], ["first"])

    def test_a_stopped_request_still_changes_later_j(self):
        live = _rows_state(
            [
                [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                [0.6, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            "live",
            4,
        )
        stopped = _rows_state([[0.125] * 8] * 4, "stopped", 4)
        times = {8: 0.0, 16: 3.0, 32: 3.0}
        alone = select_continuing(
            [live],
            [live],
            theta=1.0,
            verify_times=times,
            layer_cost=lambda _active, _ell: 0.3,
            kappa=0.0,
        )
        joint = select_continuing(
            [stopped, live],
            [live],
            theta=1.0,
            verify_times=times,
            layer_cost=lambda _active, _ell: 0.3,
            kappa=0.0,
        )
        self.assertEqual(alone, [])
        self.assertEqual([item.rid for item in joint], ["live"])
        mass, _gain = request_terms(stopped, 32)
        self.assertGreater(mass, request_terms(stopped, 8)[0])

    def test_deferred_windows_share_one_k(self):
        width = 4
        vocab = 8
        config = ClearTreeConfig(width=width, tau=0.4, max_depth=8)
        plan = RoundPlan(
            width=width,
            k=8,
            use_tau=False,
            locked_k=None,
            theta_value=1.0,
            layer_ms=1.0,
            max_ell=10,
            batch=2,
            buckets=(256,),
        )

        def choose(eligible):
            if not eligible or int(eligible[0].depth) >= 3:
                return []
            if int(eligible[0].depth) <= 1:
                return list(eligible)
            return [eligible[0]]

        plan._choose_keep = choose
        plan._select = lambda states: 8

        def forward_active(steps, indices):
            rows = torch.full((len(indices), width, vocab), -8.0)
            for rank in range(min(width + 1, vocab)):
                rows[:, :, rank] = float(6 - rank)
            return rows

        tail = torch.full((vocab,), -8.0)
        for rank in range(min(width + 1, vocab)):
            tail[rank] = float(6 - rank)
        scheduler = SimpleNamespace(
            _clear_round_plan=plan,
            _clear_round_rids=["a", "b"],
            _clear_round_prefixes=[4, 9],
        )
        windows = grow_active_layers(
            config, [tail.clone(), tail.clone()], forward_active, scheduler
        )
        self.assertEqual(plan._frozen_k, 8)
        self.assertEqual(len(windows[0][0]), 8)
        self.assertEqual(len(windows[1][0]), 8)
        self.assertEqual(len(windows[0][1]), 8)
        self.assertEqual(len(windows[1][1]), 8)

    def test_single_request_matches_the_whole_batch(self):
        state = _score_state([0.4, 0.2, 0.1, 0.05])
        for k in (8, 16, 32):
            observe_verify(1, k, 256, 10.0)
        for _ in range(3):
            observe_verify(1, 8, 256, 10.0)
        for layer_ms in (0.0, 1000.0):
            plan = _value_plan()
            plan.layer_ms = layer_ms
            plan.bind_states([state])
            plan.begin_layer([state])
            current = plan._values([state], include_gain=False)
            nxt = plan._values([state], include_gain=True)
            old = layer_should_continue(
                max(current.values()),
                max(nxt.values()) - float(plan.theta_value) * float(layer_ms),
            )
            self.assertEqual(plan.should_grow(state), old)
            plan._at = None
            plan._layer_cost = lambda _active, _ell: float(layer_ms)
            plan._kappa = lambda: 0.0
            self.assertEqual(plan.should_grow(state), old)

    def test_equal_verify_time_keeps_the_largest_k(self):
        reset_policy()
        weight = torch.zeros(4, 8)
        weight[0, :4] = torch.tensor([0.4, 0.2, 0.1, 0.05])
        state = SimpleNamespace(
            depth=4,
            weight=weight,
            rid="r",
            prefix=4,
            config=SimpleNamespace(max_depth=8, tau=0.4, width=8),
        )
        for k in (8, 16, 32):
            observe_verify(1, k, 256, 10.0)
        for _ in range(3):
            observe_verify(1, 8, 256, 10.0)
        plan = _value_plan()
        plan.begin_layer([state])
        self.assertEqual(plan.verify_k(state), 32)

    def test_slower_long_graph_can_pick_a_shorter_k(self):
        state = _score_state([0.4, 0.2, 0.1, 0.05])
        observe_verify(1, 8, 256, 10.0)
        observe_verify(1, 16, 256, 40.0)
        observe_verify(1, 32, 256, 50.0)
        for _ in range(3):
            observe_verify(1, 8, 256, 10.0)
        plan = _value_plan()
        plan.begin_layer([state])
        self.assertEqual(plan.verify_k(state), 8)

    def test_short_sample_and_probe_stay_on_tau(self):
        _pin_verify_ks(self)
        reset_policy()
        sched = SimpleNamespace(_clear_ledger=False)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        locked = [make_round(sched, [req]).locked_k for _ in range(6)]
        self.assertEqual(locked, [16, 16, 16, 16, 16, 16])
        warmed = make_round(sched, [req])
        self.assertTrue(warmed.use_tau)
        self.assertEqual(warmed.locked_k, 16)
        self.assertEqual(policy._probe_rounds, 0)

    def test_new_batch_restarts_probes_at_k8(self):
        _pin_verify_ks(self)
        reset_policy()
        sched = SimpleNamespace(_clear_ledger=False)
        one = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        two = [
            one,
            SimpleNamespace(rid="b", origin_input_ids=[1] * 10, output_ids=[]),
        ]
        locked = [make_round(sched, [one]).locked_k for _ in range(6)]
        self.assertEqual(locked, [16, 16, 16, 16, 16, 16])
        again = make_round(sched, two)
        self.assertTrue(again.use_tau)
        self.assertEqual(again.locked_k, 8)
        self.assertEqual(policy._probe_rounds, 0)

    def test_missing_tier_stays_on_tau_until_every_k_is_timed(self):
        _pin_verify_ks(self)
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        sched = SimpleNamespace(_clear_ledger=False)
        reqs = [
            SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[]),
            SimpleNamespace(rid="b", origin_input_ids=[1] * 10, output_ids=[]),
        ]
        for k in (16, 32):
            observe_verify(2, k, 256, 10.0)
        for _ in range(4):
            observe_verify(2, 16, 256, 10.0)
        observe_price(2, 2.0, 1.0)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            for _ in range(10):
                make_round(sched, reqs)
            held = make_round(sched, reqs)
        self.assertTrue(held.use_tau)
        self.assertEqual(held.locked_k, 8)
        self.assertEqual(policy._probe_rounds, 0)
        observe_verify(2, 8, 256, 10.0)
        observe_verify(2, 8, 256, 10.0)
        observe_verify(2, 32, 256, 10.0)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            left = make_round(sched, reqs)
        self.assertFalse(left.use_tau)
        self.assertIsNone(left.locked_k)

    def test_flat_mass_selects_k8_when_it_is_not_slower(self):
        state = _score_state([0.4, 0.2, 0.1, 0.05])
        observe_verify(2, 8, 256, 10.0)
        observe_verify(2, 16, 256, 12.0)
        observe_verify(2, 32, 256, 14.0)
        for _ in range(3):
            observe_verify(2, 8, 256, 10.0)
        plan = _value_plan()
        plan.batch = 2
        plan.begin_layer([state])
        values = plan._values([state], include_gain=False)
        self.assertEqual(set(values), {8, 16, 32})
        self.assertGreater(values[8], values[16])
        self.assertGreater(values[8], values[32])
        self.assertEqual(plan.verify_k(state), 8)

    def test_ready_sample_leaves_tau(self):
        reset_policy()
        sched = SimpleNamespace(_clear_ledger=False)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        for k in (2, 4, 8, 16, 32, 64):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        for _ in range(3):
            observe_verify(1, 8, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(sched, [req])
        self.assertFalse(plan.use_tau)
        self.assertIsNone(plan.locked_k)
        self.assertEqual(plan.width, 4)
        self.assertEqual(plan.replay_kind, "probe_w")
        self.assertFalse(plan.replay_eligible)

    def _ready_round_under(self, header):
        """Same ready sample as above; replay switched b=1 to W=4 earlier."""
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )

        reset_policy()
        width_mod.reset_persistent_widths()
        self.addCleanup(width_mod.reset_persistent_widths)
        sched = SimpleNamespace(_clear_ledger=False)
        if header is not None:
            sched._clear_target_header = header
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        for k in (2, 4, 8, 16, 32, 64):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        for _ in range(3):
            observe_verify(1, 8, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        for kv in (None, -1, *ledger_module.runtime_kv_buckets()):
            width_mod.assign_persistent_width(1, 4, kv)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(sched, [req])
            fallback = policy.make_fallback_round(sched, [req])
        return plan, fallback

    def test_target_rpd_runs_online_w_and_k(self):
        # The pooled c absorbs RPD (2026-11-26-b), and replay, pairing and K
        # probes price accepts by c times path mass, so an RPD Target gets
        # the same plan as a greedy one.
        self.assertNotEqual(policy.flat_width(1), 4)
        fields = ("width", "k", "use_tau", "locked_k", "replay_kind", "replay_eligible")
        greedy, greedy_fallback = self._ready_round_under(None)
        for header in ({"verify_mode": "rpd"}, {"verify_mode": "greedy"}):
            with self.subTest(header=header):
                plan, fallback = self._ready_round_under(header)
                self.assertFalse(plan.use_tau)
                self.assertIsNone(plan.locked_k)
                self.assertEqual(
                    {name: getattr(plan, name) for name in fields},
                    {name: getattr(greedy, name) for name in fields},
                )
                # The batch-build fallback serves the switched width too.
                self.assertTrue(fallback.fallback)
                self.assertEqual(fallback.width, 4)
                self.assertEqual(fallback.width, greedy_fallback.width)
        self.assertFalse(hasattr(policy, "_target_rpd"))

    def test_verify_mode_change_drops_pooled_state(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )

        self.addCleanup(width_mod.reset_persistent_widths)
        greedy = {"tp": 2, "model": "m"}
        rpd = dict(greedy, verify_mode="rpd")
        rpd2 = dict(rpd, rpd_tau=0.2)
        rpd4 = dict(rpd, rpd_tau=0.4)
        cases = (
            # (previous header, next header, dropped, H kept)
            (greedy, rpd, True, False),
            (rpd, dict(greedy, verify_mode="auto"), True, False),
            # Another Target in the same mode keeps the pooled state.
            (greedy, dict(greedy, tp=4), False, False),
            (rpd, dict(rpd, tp=4), False, False),
            # The same header, and the first header ever, keep it too.
            (greedy, dict(greedy), False, True),
            (None, rpd, False, False),
            # Another tau drops the pooled state; tau is not in the fit
            # identity, so the header still matches and H stays.
            (rpd2, rpd4, True, True),
            (rpd4, dict(rpd4), False, True),
            (rpd4, dict(rpd4, tp=4), False, False),
            # An older RPD Target without tau counts as another regime once.
            (rpd, rpd4, True, True),
            # A greedy header's null tau is not a regime.
            (dict(greedy, rpd_tau=None), greedy, False, True),
        )
        for before, after, dropped, h_kept in cases:
            with self.subTest(before=before, after=after):
                reset_policy()
                observe_accept("a", 1.0, 4.0)
                observe_price(1, 2.0, 1.0)
                for kv in (None, -1, *ledger_module.runtime_kv_buckets()):
                    width_mod.assign_persistent_width(1, 4, kv)
                policy._clock[(1, 16, 256)] = [12.5]
                sched = SimpleNamespace(_clear_ledger=None)
                if before is not None:
                    sched._clear_target_header = dict(before)
                on_external_event(sched, SimpleNamespace(target_info=dict(after)))
                self.assertEqual((1, 16, 256) in policy._clock, h_kept)
                if dropped:
                    self.assertEqual(accept_ratio("a"), 1.0)
                    self.assertIsNone(theta(1))
                    self.assertEqual(persistent_width(1, None), policy.flat_width(1))
                else:
                    self.assertAlmostEqual(accept_ratio("a"), 4.0 / 7.0)
                    self.assertIsNotNone(theta(1))
                    self.assertEqual(persistent_width(1, None), 4)

    def test_accept_ratio_is_the_pool_for_every_request(self):
        self.assertEqual(accept_ratio("a"), 1.0)
        observe_accept("a", 1.0, 4.0)
        # Prior of 1 with weight 3: (1 + 3) / (4 + 3).
        self.assertAlmostEqual(accept_ratio("a"), 4.0 / 7.0)
        self.assertAlmostEqual(accept_ratio("b"), 4.0 / 7.0)
        self.assertAlmostEqual(policy.pooled_accept_ratio(), 4.0 / 7.0)

    def test_first_round_without_accepts_keeps_the_pool_above_zero(self):
        observe_accept("a", 0.0, 0.5)
        self.assertAlmostEqual(accept_ratio("a"), 3.0 / 3.5)

    def test_per_request_switch_shrinks_toward_the_pool(self):
        os.environ["SGLANG_CLEAR_ACCEPT_PER_REQUEST"] = "1"
        observe_accept("a", 1.0, 4.0)
        pooled = 4.0 / 7.0
        self.assertAlmostEqual(accept_ratio("a"), (1.0 + 3.0 * pooled) / 7.0)
        self.assertAlmostEqual(accept_ratio("b"), pooled)
        os.environ["SGLANG_CLEAR_ACCEPT_PER_REQUEST"] = "0"
        self.assertAlmostEqual(accept_ratio("a"), pooled)

    def test_pool_forgets_by_path_mass(self):
        os.environ["SGLANG_CLEAR_ACCEPT_HALF_LIFE"] = "4"
        observe_accept("a", 4.0, 4.0)
        observe_accept("b", 0.0, 4.0)
        # The old (4, 4) halves before (0, 4) is added: (2 + 3) / (6 + 3).
        self.assertAlmostEqual(policy.pooled_accept_ratio(), 5.0 / 9.0)
        # Request totals do not forget; they only feed the per-request switch.
        self.assertAlmostEqual(policy._sum_a["a"], 4.0)
        self.assertAlmostEqual(policy._sum_e["a"], 4.0)

    def test_pool_ages_by_mass_not_by_round_count(self):
        os.environ["SGLANG_CLEAR_ACCEPT_HALF_LIFE"] = "8"
        observe_accept("a", 8.0, 8.0)
        observe_accept("b", 0.0, 4.0)
        observe_accept("b", 0.0, 4.0)
        two_rounds = (policy._total_a, policy._total_e)
        reset_policy()
        observe_accept("a", 8.0, 8.0)
        observe_accept("c", 0.0, 8.0)
        self.assertAlmostEqual(policy._total_a, two_rounds[0])
        self.assertAlmostEqual(policy._total_a, 4.0)
        self.assertGreater(policy._total_e, 0.0)

    def test_zero_half_life_keeps_every_round(self):
        os.environ["SGLANG_CLEAR_ACCEPT_HALF_LIFE"] = "0"
        observe_accept("a", 4.0, 4.0)
        observe_accept("b", 0.0, 4.0)
        self.assertAlmostEqual(policy.pooled_accept_ratio(), 7.0 / 11.0)

    def test_accept_half_life_parsing(self):
        self.assertEqual(policy.accept_half_life(), policy.ACCEPT_HALF_LIFE)
        self.assertEqual(policy.ACCEPT_HALF_LIFE, 1000.0)
        for raw, want in (
            ("250", 250.0),
            ("0", 0.0),
            ("-5", 0.0),
            ("inf", 0.0),
            ("abc", policy.ACCEPT_HALF_LIFE),
            ("  ", policy.ACCEPT_HALF_LIFE),
        ):
            os.environ["SGLANG_CLEAR_ACCEPT_HALF_LIFE"] = raw
            self.assertEqual(policy.accept_half_life(), want, raw)

    def test_accept_bin_width_parsing(self):
        self.assertEqual(policy.accept_bin_width(), policy.ACCEPT_BIN_WIDTH)
        self.assertEqual(policy.ACCEPT_BIN_WIDTH, 1.5)
        for raw, want in (
            ("2", 2.0),
            ("0", 0.0),
            ("-1", 0.0),
            ("inf", 0.0),
            ("abc", policy.ACCEPT_BIN_WIDTH),
            ("  ", policy.ACCEPT_BIN_WIDTH),
        ):
            os.environ["SGLANG_CLEAR_ACCEPT_BIN_WIDTH"] = raw
            self.assertEqual(policy.accept_bin_width(), want, raw)

    def test_empty_bin_is_the_pool_and_a_filled_bin_shrinks_toward_it(self):
        self.assertEqual(accept_ratio("x", 4.0), 1.0)
        # Mass 4 lands in bin floor(4 / 1.5) = 2.
        observe_accept("a", 1.0, 4.0)
        pooled = 4.0 / 7.0
        self.assertEqual(set(policy._bin_e), {2})
        # Bin 0 is empty: the pooled ratio.
        self.assertAlmostEqual(accept_ratio("x", 0.5), pooled)
        # Bin 2 [3, 4.5): its own accepts, shrunk toward the pool.
        self.assertAlmostEqual(accept_ratio("x", 4.2), (1.0 + 3.0 * pooled) / 7.0)
        # Without a key the pool is unchanged.
        self.assertAlmostEqual(accept_ratio("x"), pooled)

    def test_bins_age_with_the_pool_and_sum_to_it(self):
        os.environ["SGLANG_CLEAR_ACCEPT_HALF_LIFE"] = "4"
        observe_accept("a", 4.0, 4.0)
        observe_accept("b", 0.0, 1.0)
        observe_accept("c", 2.0, 2.0)
        self.assertEqual(set(policy._bin_e), {0, 1, 2})
        self.assertAlmostEqual(sum(policy._bin_a.values()), policy._total_a)
        self.assertAlmostEqual(sum(policy._bin_e.values()), policy._total_e)
        # The bin-2 row aged by the later masses 1 and 2, like the pool.
        self.assertAlmostEqual(policy._bin_a[2], 4.0 * 0.5 ** (3.0 / 4.0))

    def test_settlement_lands_in_the_looked_up_bin(self):
        # Looked up at tree mass 4 (bin 2); only 1.0 of it was verified.
        note_verified("a", 100, 1.0, depth=3, key=4.0)
        settle_verified(["a"], [103])
        self.assertEqual(policy._bin_a, {2: 2.0})
        self.assertEqual(policy._bin_e, {2: 1.0})

    def test_bin_width_zero_keeps_one_pool(self):
        os.environ["SGLANG_CLEAR_ACCEPT_BIN_WIDTH"] = "0"
        observe_accept("a", 1.0, 4.0)
        self.assertEqual(policy._bin_e, {})
        self.assertAlmostEqual(accept_ratio("x", 4.0), 4.0 / 7.0)

    def test_per_request_switch_overrides_the_bins(self):
        os.environ["SGLANG_CLEAR_ACCEPT_PER_REQUEST"] = "1"
        observe_accept("a", 1.0, 4.0)
        pooled = 4.0 / 7.0
        self.assertAlmostEqual(accept_ratio("a", 4.0), (1.0 + 3.0 * pooled) / 7.0)
        self.assertAlmostEqual(accept_ratio("b", 4.0), pooled)

    def test_reset_and_regime_drop_clear_the_bins(self):
        for keep_fits in (False, True):
            observe_accept("a", 1.0, 4.0)
            reset_policy(keep_fits=keep_fits)
            self.assertEqual(policy._bin_a, {})
            self.assertEqual(policy._bin_e, {})
            self.assertEqual(accept_ratio("x", 4.0), 1.0)

    def test_tree_mass_key_stops_at_the_largest_verify_tier(self):
        cap = max(policy.VERIFY_KS)
        ordered = [1.0] * (cap + 6)
        self.assertAlmostEqual(policy.tree_mass_key(ordered), float(cap))
        self.assertAlmostEqual(policy.tree_mass_key([0.9, 0.5]), 1.4)
        self.assertEqual(policy.tree_mass_key([]), 0.0)

    def test_pad_parent_is_not_linked(self):
        layout = build_tree_from_parents(
            torch.tensor([[-1, -2]]),
            torch.tensor([3]),
        )
        self.assertEqual(int(layout.retrive_next_token[0, 0]), 1)
        self.assertEqual(int(layout.retrive_next_sibling[0, 1]), -1)
        self.assertEqual(int(layout.retrive_next_token[0, 2]), -1)

    def test_verify_samples_round_trip_and_stay_off_sr(self):
        req = ClearDraftRequest(rid="a", step_id=1, base_committed_len=4)
        batch = ClearBatchRequest(
            session_id="s",
            rpc_seq=3,
            action=ClearAction.STEP,
            reqs=[req],
            verify_samples=[[1, 8, 256, 33000], [1, 16, 256, 40000]],
        )
        decoded, _mm = _unpack_request(_pack_request(batch))
        self.assertEqual(
            decoded.verify_samples, [[1, 8, 256, 33000], [1, 16, 256, 40000]]
        )
        self.assertEqual(decoded.reqs[0].rid, "a")
        empty = ClearBatchRequest(session_id="s", rpc_seq=1, action=ClearAction.STEP)
        self.assertNotIn("verify_samples", empty.to_dict())
        shared = dict(batch.to_dict())
        sr = SRBatchRequest.from_dict(shared)
        self.assertFalse(hasattr(sr, "verify_samples"))
        opt = SRBatchRequest(session_id="s", rpc_seq=1, action=SRAction.STEP)
        self.assertNotIn("verify_samples", opt.to_dict())
        self.assertEqual(
            set(opt.to_dict()),
            {"session_id", "rpc_seq", "action", "reqs", "protocol_version"},
        )

    def test_spike_does_not_make_the_short_graph_look_slower(self):
        observe_verify(1, 8, 256, 10.0)
        observe_verify(1, 8, 256, 40.0)
        for _ in range(4):
            observe_verify(1, 32, 256, 12.0)
        self.assertAlmostEqual(predict_verify_ms(1, 8, 256), 10.0)
        state = _score_state([0.4, 0.2, 0.1, 0.05])
        plan = _value_plan()
        plan.begin_layer([state])
        self.assertEqual(plan.verify_k(state), 8)

    def test_probe_skips_k_that_does_not_fit(self):
        _pin_verify_ks(self)
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        sched = SimpleNamespace(_clear_ledger=False)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 4070, output_ids=[])
        saved = os.environ.get("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS")
        os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = "256,512,1024,2048,4096"
        try:
            observe_verify(1, 16, 4096, 10.0)
            probed = [make_round(sched, [req]).locked_k for _ in range(2)]
            observe_verify(1, 8, 4096, 10.0)
            observe_verify(1, 8, 4096, 10.0)
            rested = [make_round(sched, [req]).locked_k for _ in range(2)]
        finally:
            if saved is None:
                os.environ.pop("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS", None)
            else:
                os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = saved
        self.assertEqual(probed, [8, 8])
        self.assertEqual(rested, [16, 16])
        self.assertNotIn(32, probed + rested)

    def test_ingested_sample_is_visible_before_the_round_plan(self):
        for _ in range(4):
            observe_verify(1, 8, 256, 10.0)
        observe_verify(1, 16, 256, 10.0)
        observe_verify(1, 32, 256, 10.0)
        self.assertEqual(predict_verify_ms(1, 8, 256), 10.0)
        before = {key: list(rows) for key, rows in policy._clock.items()}
        ingest_verify_samples(
            [[1, 8, 256, 10000], [1, 16, 256, 10000], [1, 32, 256, 10000]]
        )
        self.assertEqual(
            {key: list(rows) for key, rows in policy._clock.items()}, before
        )

    def test_lock_k_does_not_consume_probes(self):
        _pin_verify_ks(self)
        reset_policy()
        sched = SimpleNamespace(_clear_ledger=False)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        os.environ["SGLANG_CLEAR_LOCK_K"] = "32"
        try:
            plan = make_round(sched, [req])
            self.assertTrue(plan.use_tau)
            self.assertEqual(plan.locked_k, 32)
        finally:
            os.environ.pop("SGLANG_CLEAR_LOCK_K", None)
            nxt = make_round(sched, [req])
        self.assertEqual(nxt.locked_k, 16)
        self.assertEqual(policy._probe_rounds, 0)

    def test_truncate_drops_the_weaker_branch(self):
        layers = [
            [
                {"token": 1, "parent": 0, "score": 0.9},
                {"token": 2, "parent": 1, "score": 0.1},
            ],
            [
                {"token": 3, "parent": 0, "score": 0.4},
                {"token": 4, "parent": 1, "score": 0.8},
            ],
        ]
        kept = truncate_columns(layers, 1)
        self.assertEqual(kept, [[0], [0]])

    def test_batch_one_builds_the_next_wider_width(self):
        reset_policy()
        ready = lambda _width: True
        chosen = [
            choose_build_width(1, ledger_on=True, eligible=True, ready=ready)
            for _ in range(9)
        ]
        self.assertEqual(chosen[:4], [(4, "probe_w")] * 4)
        self.assertEqual(chosen[4:8], [(8, "ordinary")] * 4)
        self.assertEqual(chosen[8], (16, "superset"))
        assign_persistent_width(1, 4)
        later = [
            choose_build_width(1, ledger_on=True, eligible=True, ready=ready)
            for _ in range(9)
        ]
        self.assertEqual(later[:4], [(2, "probe_w")] * 4)
        self.assertEqual(later[4:8], [(4, "ordinary")] * 4)
        self.assertEqual(later[8], (8, "superset"))

    def test_widest_width_does_not_leave(self):
        reset_policy()
        assign_persistent_width(1, 64)
        chosen = [
            choose_build_width(1, ledger_on=True, eligible=True, ready=lambda _w: True)
            for _ in range(9)
        ]
        self.assertEqual(chosen[:4], [(32, "probe_w")] * 4)
        self.assertTrue(all(item == (64, "ordinary") for item in chosen[4:]))

    def test_build_width_reads_the_kv_keyed_width(self):
        reset_policy()
        assign_persistent_width(1, 16, kv=512)
        self.assertEqual(
            choose_build_width(1, ledger_on=False, eligible=True, kv=512),
            (16, "ordinary"),
        )
        self.assertEqual(
            choose_build_width(1, ledger_on=False, eligible=True, kv=4096),
            (8, "ordinary"),
        )
        self.assertEqual(
            choose_build_width(1, ledger_on=False, eligible=True), (8, "ordinary")
        )

    def test_make_round_keys_the_served_width_by_kv_bucket(self):
        reset_policy()
        assign_persistent_width(1, 16, kv=256)
        short = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        long = SimpleNamespace(rid="b", origin_input_ids=[1] * 300, output_ids=[])
        with _default_width_env(), patch.object(
            ledger_module, "ledger_enabled", return_value=False
        ):
            near = make_round(SimpleNamespace(), [short])
            far = make_round(SimpleNamespace(), [long])
        self.assertEqual((near.width_kv, near.width), (256, 16))
        self.assertEqual((far.width_kv, far.width), (512, 8))
        # Not eligible, so no pricing flag and no block tag.
        self.assertFalse(near.wider_priced)
        self.assertIsNone(near.wpair_tag)

    def test_legacy_make_round_reads_the_batch_only_width(self):
        reset_policy()
        assign_persistent_width(1, 16)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        with _default_width_env(), patch.object(
            ledger_module, "ledger_enabled", return_value=False
        ):
            os.environ["SGLANG_CLEAR_WPAIR_RULE"] = "legacy"
            plan = make_round(SimpleNamespace(), [req])
        self.assertIsNone(plan.width_kv)
        self.assertEqual(plan.width, 16)
        self.assertFalse(plan.wider_priced)
        self.assertIsNone(plan.wpair_tag)

    def test_wider_batch_builds_a_superset_only_while_the_ledger_is_on(self):
        reset_policy()
        self.assertEqual(
            choose_build_width(2, ledger_on=False, eligible=True), (4, "ordinary")
        )
        cold = [
            choose_build_width(2, ledger_on=True, eligible=False) for _ in range(9)
        ]
        self.assertTrue(all(item == (4, "ordinary") for item in cold))
        hot = [
            choose_build_width(2, ledger_on=True, eligible=True, ready=lambda _w: True)
            for _ in range(9)
        ]
        self.assertEqual(hot[:4], [(2, "probe_w")] * 4)
        self.assertEqual(hot[4:8], [(4, "ordinary")] * 4)
        self.assertEqual(hot[8], (8, "superset"))

    def test_probe_cover_follows_served_width_at_depth_eight(self):
        with _default_width_env():
            self._probe_cover_at_depth_eight()

    def _probe_cover_at_depth_eight(self):
        for batch, width, expected in (
            (4, 4, [4, 16, 2, 32]),
            (1, 8, [8, 32, 4, 64, 2]),
            (1, 4, [8, 32, 4, 2]),
        ):
            with self.subTest(batch=batch, width=width):
                reset_policy()
                # Ten-token prefixes key the width state at KV bucket 256.
                assign_persistent_width(batch_bucket(batch), width, kv=256)
                scheduler = SimpleNamespace(
                    server_args=SimpleNamespace(clear_tree_max_depth=8)
                )
                reqs = [
                    SimpleNamespace(
                        rid=str(index), origin_input_ids=[1] * 10, output_ids=[]
                    )
                    for index in range(batch)
                ]
                flat = 8 if batch == 4 else 16
                observe_verify(batch, flat, 256, 10.0)
                probed = []
                with patch.object(ledger_module, "ledger_enabled", return_value=True):
                    for k in expected:
                        for _ in range(policy.PROBE_RUNS):
                            plan = make_round(scheduler, reqs)
                            self.assertTrue(plan.use_tau)
                            self.assertEqual(plan.width, width)
                            self.assertEqual(plan.locked_k, k)
                            self.assertFalse(plan.replay_eligible)
                            observe_verify(batch, k, 256, 10.0)
                        probed.append(k)
                    done = make_round(scheduler, reqs)
                self.assertEqual(probed, expected)
                self.assertEqual(done.locked_k, flat)
                self.assertEqual(
                    policy._probe_rounds, len(expected) * policy.PROBE_RUNS
                )
                if width == 4:
                    self.assertNotIn(64, probed)
                else:
                    self.assertIn(64, probed)

    def test_rewritten_zero_temperature_builds_a_superset(self):
        reset_policy()
        sched = SimpleNamespace(_clear_ledger=False)
        params = SamplingParams(temperature=0)
        reqs = [
            SimpleNamespace(
                rid=rid,
                origin_input_ids=[1] * 10,
                output_ids=[],
                sampling_params=params,
            )
            for rid in ("a", "b")
        ]
        for k in (2, 4, 8, 16, 32, 64):
            observe_verify(2, k, 256, 5.0)
            observe_verify(2, k, 256, 5.0)
        observe_price(2, 2.0, 1.0)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            eligible = []
            tags = []
            with _default_width_env():
                for _ in range(9):
                    plan = make_round(sched, reqs)
                    eligible.append(
                        (plan.width, plan.replay_kind, plan.replay_eligible)
                    )
                    tags.append(plan.wpair_tag)
        self.assertEqual(
            eligible,
            [(2, "probe_w", False)] * 4
            + [(4, "ordinary", True)] * 4
            + [(8, "superset", True)],
        )
        # Only rounds that reach superset_due are numbered in the block.
        self.assertEqual(tags, [None] * 4 + [(0, index) for index in range(5)])

        reset_policy()
        warm = SimpleNamespace(
            rid="a",
            origin_input_ids=[1] * 10,
            output_ids=[],
            sampling_params=SamplingParams(temperature=0.7),
        )
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ):
            widths = [make_round(sched, [warm]).width for _ in range(40)]
        self.assertTrue(all(width == 8 for width in widths))

    def test_nonzero_temperature_stays_on_the_flat_width(self):
        sched = SimpleNamespace(_clear_ledger=False)
        req = SimpleNamespace(
            rid="a",
            origin_input_ids=[1] * 10,
            output_ids=[],
            sampling_params=SimpleNamespace(temperature=0.7),
        )
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ):
            widths = [make_round(sched, [req]).width for _ in range(40)]
        self.assertTrue(all(width == 8 for width in widths))

    def test_verify_sample_queue_is_sent_once(self):
        metrics = SimpleNamespace(tp_rank=0)
        push_verify_sample(metrics, 1, 8, 256, 1000, True)
        push_verify_sample(metrics, 1, 16, 256, 2000, True)
        push_verify_sample(metrics, 1, 3, 256, 3000, True)
        push_verify_sample(metrics, 1, 8, None, 1000, True)
        push_verify_sample(metrics, 1, 8, 256, 1000, False)
        self.assertEqual(
            take_verify_samples(metrics),
            [[1, 8, 256, 1000], [1, 16, 256, 2000]],
        )
        self.assertEqual(take_verify_samples(metrics), [])
        for index in range(10):
            push_verify_sample(metrics, 1, 8, 256, 1000 + index, True)
        queued = take_verify_samples(metrics)
        self.assertEqual(len(queued), 8)
        self.assertEqual(queued[0][3], 1002)

    def test_accept_count_drops_the_bonus(self):
        reset_policy()
        note_verified("a", 10, 2.0)
        settle_verified(["a"], [13])
        self.assertAlmostEqual(accept_ratio("a"), 1.0)

    def test_snapshot_prefix_does_not_add_the_prompt(self):
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        sched = SimpleNamespace(
            server_args=SimpleNamespace(clear_tree_width=8),
            tp_rank=0,
        )

        def packet(base, committed, rpc):
            req = SimpleNamespace(
                rid="a",
                base_committed_len=base,
                committed_ids=committed,
            )
            return SimpleNamespace(
                reqs=[req],
                action="step",
                session_id="s",
                rpc_seq=rpc,
            )

        note_packet(sched, packet(1003, [1, 2, 3], 1))
        ledger = sched._clear_ledger
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        note_packet(sched, packet(1006, None, 2))
        ledger_module.run_deferred_close(sched)
        closed = next(
            record
            for kind, record in ledger.pending_logs
            if kind == "d_round"
        )
        self.assertEqual(closed["price_tokens"], 3)
        self.assertEqual(sched._clear_target_prefix, {"a": 1006})
        other = SimpleNamespace(
            reqs=[SimpleNamespace(rid="b", base_committed_len=4, committed_ids=None)],
            action="step",
            session_id="s",
            rpc_seq=3,
        )
        note_packet(sched, other)
        self.assertEqual(sched._clear_target_prefix, {"b": 4})

    def test_target_prefix_sizes_the_verify_bucket(self):
        reset_policy()
        sched = SimpleNamespace(
            _clear_build_token=7,
            _clear_target_prefix={"a": 500},
        )
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        plan = attach_round(sched, [req])
        self.assertEqual(plan.max_ell, 500)
        self.assertEqual(sched._clear_round_prefixes, [10])

    def test_frozen_rows_omit_the_unforwarded_layer(self):
        state = SimpleNamespace(depth=3, prefix=10)

        def predict(_scheduler, width, _active, _sum_ell):
            return 7.0 if int(width) == 8 else 5.0

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            side_effect=predict,
        ):
            rows = _freeze_layer_rows(SimpleNamespace(), [state])
        self.assertEqual(len(rows), 2)
        verify = {8: 10.0, 16: 10.0, 32: 10.0}
        actual = _schedule_ms(rows, 8, len(rows), verify, 8)
        narrower = _schedule_ms(rows, 4, 2, verify, 8)
        self.assertAlmostEqual(actual - narrower, 4.0)

    def test_probe_uses_the_sample_bucket_and_can_retry(self):
        _pin_verify_ks(self)
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        sched = SimpleNamespace()
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 240, output_ids=[])
        saved = os.environ.get("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS")
        os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = "256,512,1024,2048,4096"
        try:
            observe_verify(1, 16, 512, 10.0)
            self.assertEqual(make_round(sched, [req]).locked_k, 8)
            self.assertEqual(make_round(sched, [req]).locked_k, 8)
            observe_verify(1, 8, 512, 10.0)
            self.assertEqual(make_round(sched, [req]).locked_k, 8)
            observe_verify(1, 8, 256, 10.0)
            observe_verify(1, 8, 256, 10.0)
            self.assertEqual(make_round(sched, [req]).locked_k, 32)
        finally:
            if saved is None:
                os.environ.pop("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS", None)
            else:
                os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = saved

    def _cuda_probe_setup(self, rows):
        """CUDA Target with these prefit rows, verify tiers 8/16/32 (flat 16)."""
        _pin_verify_ks(self)
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        saved = os.environ.get("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS")
        os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = "256,512,1024,2048,4096"

        def restore():
            if saved is None:
                os.environ.pop("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS", None)
            else:
                os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = saved
            policy.set_hold_axis(None)
            reset_policy()

        self.addCleanup(restore)
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [1, 2, 4]})
        policy.replace_hold_cells(
            [
                {
                    "b": batch,
                    "k": k,
                    "bucket": bucket,
                    "samples_ms": [10.0 + k / 8.0] * n,
                    "ells": [ell] * n,
                }
                for batch, k, n in rows
                for bucket, ell in ((512, 300), (4096, 2500))
            ]
        )

    @staticmethod
    def _probe_req(rid, prefix):
        return SimpleNamespace(rid=rid, origin_input_ids=[1] * prefix, output_ids=[])

    def test_cuda_prefit_covered_k_is_never_probed(self):
        self._cuda_probe_setup([(1, 8, 4), (1, 16, 4), (1, 32, 4)])
        sched = SimpleNamespace()
        for prefix in (300, 300, 300, 300, 1000, 1000, 2000):
            make_round(sched, [self._probe_req("a", prefix)])
        self.assertEqual(policy._probe_rounds, 0)

    def test_cuda_probe_tops_up_a_thin_prefit_k_and_stops(self):
        self._cuda_probe_setup([(1, 16, 4), (1, 32, 4)])
        # A non-required K8 cell with a single prefit sample.
        policy.replace_hold_cells(
            [
                {"b": 1, "k": k, "bucket": 512, "samples_ms": [10.0] * n, "ells": [300] * n}
                for k, n in ((8, 1), (16, 4), (32, 4))
            ]
        )
        self.assertEqual(policy._hold_prefit_n[(1, 8)], 1)
        sched = SimpleNamespace()
        req = self._probe_req("a", 300)
        # The first two rounds wait for the request set to settle.
        for _ in range(2):
            make_round(sched, [req])
        self.assertEqual(policy._probe_rounds, 0)
        self.assertEqual(make_round(sched, [req]).locked_k, 8)
        policy.observe_verify(1, 8, 512, 11.0, 300)
        # One prefit plus one online sample is enough, whatever the bucket.
        make_round(sched, [req])
        make_round(sched, [self._probe_req("a", 1000)])
        self.assertEqual(policy._probe_rounds, 1)

    def test_cuda_batch_on_a_larger_graph_does_not_probe_anchored_k(self):
        self._cuda_probe_setup([(4, 8, 4), (4, 16, 4), (4, 32, 4)])
        sched = SimpleNamespace()
        reqs = [self._probe_req(rid, 300) for rid in ("a", "b", "c")]
        for _ in range(6):
            make_round(sched, reqs)
        self.assertEqual(policy._probe_rounds, 0)
        # Without b=4 anchors for K8, b=3 prices K8 from its cell and probes it.
        self._cuda_probe_setup([(4, 16, 4), (4, 32, 4)])
        locked = [make_round(sched, reqs).locked_k for _ in range(3)]
        self.assertEqual(locked[2], 8)

    def test_cuda_k_without_anchors_probes_per_cell(self):
        self._cuda_probe_setup([(1, 16, 4), (1, 32, 4)])
        sched = SimpleNamespace()
        req = self._probe_req("a", 300)
        for _ in range(2):
            make_round(sched, [req])
        self.assertEqual(make_round(sched, [req]).locked_k, 8)
        policy.observe_verify(1, 8, 512, 11.0, 300)
        policy.observe_verify(1, 8, 512, 11.0, 300)
        # Its cell mean is its price, so a new KV bucket probes it again.
        self.assertEqual(make_round(sched, [self._probe_req("a", 1000)]).locked_k, 8)

    def test_cuda_probe_waits_after_the_request_set_changes(self):
        self._cuda_probe_setup([(1, 16, 4), (1, 32, 4)])
        sched = SimpleNamespace()
        a = self._probe_req("a", 300)
        b = self._probe_req("b", 300)
        for _ in range(2):
            make_round(sched, [a])
        self.assertEqual(policy._probe_rounds, 0)
        self.assertEqual(make_round(sched, [a]).locked_k, 8)
        # A new request: the next two rounds may be excluded, so no probe.
        for _ in range(2):
            make_round(sched, [b])
        self.assertEqual(policy._probe_rounds, 1)
        self.assertEqual(make_round(sched, [b]).locked_k, 8)
        self.assertEqual(policy._probe_rounds, 2)

    def test_request_set_counts_once_per_packet(self):
        reset_policy()
        a = [self._probe_req("a", 300)]
        policy._note_members(a, 7)
        policy._note_members(a, 7)
        self.assertEqual(len(policy._member_history), 1)
        policy._note_members(a, 8)
        self.assertEqual(len(policy._member_history), 2)
        # Without a token every call records (tests, direct callers).
        policy._note_members(a)
        policy._note_members(a)
        self.assertEqual(len(policy._member_history), 3)
        reset_policy()
        self.assertEqual(policy._member_history, [])
        self.assertIsNone(policy._member_token)

    def test_fallback_records_a_packet_planning_missed(self):
        reset_policy()
        sched = SimpleNamespace(_clear_build_token=1)
        a = [self._probe_req("a", 300)]
        make_round(sched, a)
        # The fallback of the same packet does not count twice.
        policy.install_fallback_plan(sched, a)
        self.assertEqual(len(policy._member_history), 1)
        # A packet whose batch build failed before planning is recorded.
        sched._clear_build_token = 2
        policy.install_fallback_plan(sched, [self._probe_req("c", 300)])
        self.assertEqual(len(policy._member_history), 2)
        self.assertEqual(policy._member_history[-1], frozenset({"c"}))

    def test_bucket_model_probe_ignores_request_set_changes(self):
        _pin_verify_ks(self)
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        self.assertIsNone(policy._hold_axis)
        sched = SimpleNamespace()
        with patch.dict(
            os.environ, {"SGLANG_NPU_TREE_GRAPH_KV_BUCKETS": "256,512,1024,2048,4096"}
        ):
            observe_verify(1, 16, 512, 10.0)
            locked = [
                make_round(sched, [self._probe_req(rid, 300)]).locked_k
                for rid in ("a", "b")
            ]
        self.assertEqual(locked, [8, 8])

    def test_probe_limit_follows_rounds_and_tier_count(self):
        reset_policy()
        policy._rounds = 100
        self.assertEqual(policy._probe_limit(), 12)
        policy._rounds = 1000
        self.assertEqual(policy._probe_limit(), 50)

    def test_flat_sample_alone_leaves_tau_when_probes_are_spent(self):
        reset_policy()
        policy._probe_rounds = 12
        observe_verify(1, 16, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(SimpleNamespace(), [req])
        self.assertFalse(plan.use_tau)
        self.assertIsNone(plan.locked_k)
        self.assertEqual(policy._probe_rounds, 12)
        state = _score_state([0.4, 0.2, 0.1, 0.05])
        plan.begin_layer([state])
        self.assertEqual(plan.verify_k(state), 16)

    def test_nonflat_samples_stay_on_tau_and_do_not_probe(self):
        reset_policy()
        for k in (8, 32):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(SimpleNamespace(), [req])
        self.assertTrue(plan.use_tau)
        self.assertEqual(plan.locked_k, 16)
        self.assertEqual(policy._probe_rounds, 0)

    def test_batch_one_probes_the_nearest_tier_first(self):
        reset_policy()
        saved = os.environ.get("SGLANG_CLEAR_LEDGER")
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        try:
            sched = SimpleNamespace()
            req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
            observe_verify(1, 16, 256, 10.0)
            order = []
            for expected in (8, 32, 4, 64, 2):
                for _ in range(policy.PROBE_RUNS):
                    plan = make_round(sched, [req])
                    self.assertTrue(plan.use_tau)
                    self.assertEqual(plan.locked_k, expected)
                    observe_verify(1, expected, 256, 10.0)
                order.append(expected)
            self.assertEqual(order, [8, 32, 4, 64, 2])
            done = make_round(sched, [req])
            self.assertEqual(done.locked_k, 16)
        finally:
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_LEDGER", None)
            else:
                os.environ["SGLANG_CLEAR_LEDGER"] = saved

    def test_failed_send_puts_verify_samples_back(self):
        metrics = SimpleNamespace(_clear_verify_samples=[[1, 8, 256, 1000]])
        taken = take_verify_samples(metrics)
        self.assertEqual(metrics._clear_verify_samples, [])
        restore_verify_samples(metrics, taken)
        self.assertEqual(take_verify_samples(metrics), [[1, 8, 256, 1000]])

    def test_fallback_plan_does_not_count_or_probe(self):
        reset_policy()
        sched = SimpleNamespace(_clear_build_token=3, _clear_target_prefix={})
        reqs = [
            SimpleNamespace(rid="a", origin_input_ids=[1] * 4, output_ids=[]),
            SimpleNamespace(rid="b", origin_input_ids=[1] * 4, output_ids=[]),
        ]
        plan = install_fallback_plan(sched, reqs)
        self.assertTrue(plan.fallback)
        self.assertTrue(plan.use_tau)
        self.assertEqual(plan.locked_k, 8)
        self.assertFalse(plan.replay_eligible)
        self.assertEqual(policy._rounds, 0)
        self.assertEqual(policy._probe_rounds, 0)
        again = attach_round(sched, [reqs[0]])
        self.assertTrue(again.fallback)
        self.assertEqual(policy._rounds, 0)
        self.assertEqual(sched._clear_round_prefixes, [4])

    def test_mixed_k_rows_are_padded_not_dropped(self):
        tokens, parents, missing = align_draft_row([1] * 8, [-1] + [0] * 7, 16)
        self.assertFalse(missing)
        self.assertEqual(len(tokens), 16)
        self.assertEqual(parents[8:], [-2] * 8)
        _tokens, _parents, dropped = align_draft_row([1, 2, 3], [-1, 0, 0], 8)
        self.assertTrue(dropped)

    def test_ledger_off_does_not_probe(self):
        reset_policy()
        saved = os.environ.get("SGLANG_CLEAR_LEDGER")
        os.environ["SGLANG_CLEAR_LEDGER"] = "0"
        try:
            sched = SimpleNamespace()
            req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
            plan = make_round(sched, [req])
            self.assertTrue(plan.use_tau)
            self.assertEqual(plan.locked_k, 16)
            self.assertEqual(policy._probe_rounds, 0)
        finally:
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_LEDGER", None)
            else:
                os.environ["SGLANG_CLEAR_LEDGER"] = saved

    def test_nonzero_temperature_locks_the_largest_k(self):
        reset_policy()
        for k in (8, 16, 32):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        policy._rounds = 11
        req = SimpleNamespace(
            rid="a",
            origin_input_ids=[1] * 10,
            output_ids=[],
            sampling_params=SamplingParams(temperature=0.7),
        )
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(SimpleNamespace(), [req])
        self.assertTrue(plan.use_tau)
        self.assertEqual(plan.locked_k, 16)
        self.assertFalse(plan.replay_eligible)

    def test_verify_window_keeps_the_latest_sixteen(self):
        reset_policy()
        for _ in range(20):
            observe_verify(1, 8, 256, 10.0)
        self.assertEqual(len(policy._clock[(1, 8, 256)]), 16)
        self.assertAlmostEqual(predict_verify_ms(1, 8, 256), 10.0)

    def test_tau_mass_uses_the_locked_k(self):
        weight = torch.tensor([[0.5, 0.4, 0.3, 0.2, 0.05, 0.04, 0.03, 0.02]])
        state = SimpleNamespace(
            depth=1,
            weight=weight,
            prev_e=torch.tensor(1.4),
            tokens=torch.zeros(1, 8, dtype=torch.long),
            anc_mask=torch.eye(8, dtype=torch.int8),
            config=SimpleNamespace(width=4, tau=0.05, max_depth=8),
        )
        self.assertFalse(bool(depth_rule(state)))
        self.assertTrue(bool(depth_rule(state, 8)))
        state.decider = RoundPlan(
            width=4,
            k=8,
            use_tau=True,
            locked_k=8,
            theta_value=None,
            layer_ms=None,
            max_ell=4,
            batch=1,
            buckets=(256,),
        )
        step = step_after_layer(state)
        self.assertFalse(step.is_final)
        self.assertAlmostEqual(float(state.prev_e), float(acceptance_mass(state, 8)))

    def test_finish_drops_the_request_totals(self):
        reset_policy()
        observe_accept("z", 2.0, 2.0)
        note_verified("z", 4, 1.0)
        ClearLedger(active_rids=["z"])._apply_gap("finish", ["z"])
        self.assertNotIn("z", policy._sum_a)
        self.assertNotIn("z", policy._pending)
        self.assertGreater(policy._total_a, 0.0)

    def test_draft_tp_above_one_is_rejected(self):
        args = SimpleNamespace(
            clear_tree_role="draft",
            clear_tree_width=4,
            clear_tree_tau=0.4,
            clear_tree_max_depth=8,
            speculative_num_draft_tokens=None,
            speculative_num_steps=8,
            speculative_verify_mode=None,
            speculative_eagle_topk=None,
            max_running_requests=1,
            page_size=1,
            disable_overlap_schedule=False,
            enable_mixed_chunk=False,
            tp_size=2,
        )
        with self.assertRaises(ValueError):
            apply_clear_tree_settings(args, on_npu=False)
        args.tp_size = 1
        apply_clear_tree_settings(args, on_npu=False)

    def test_layer_width_follows_the_candidate_list(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
            layer_width_supported,
        )

        self.assertTrue(layer_width_supported(16))
        self.assertFalse(layer_width_supported(7))
        install_candidates([4, 8], [8, 16])
        self.addCleanup(lambda: install_candidates(None, None))
        self.assertTrue(layer_width_supported(4))
        self.assertFalse(layer_width_supported(16))

    def test_frozen_rows_skip_unforwarded_requests_and_missing_widths(self):
        deep = SimpleNamespace(depth=3, prefix=10)
        shallow = SimpleNamespace(depth=2, prefix=4)

        def predict(_scheduler, width, _active, _sum_ell):
            if int(width) != 8:
                return None
            return 7.0

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            side_effect=predict,
        ):
            rows = _freeze_layer_rows(SimpleNamespace(), [deep, shallow])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["active"], 2)
        self.assertEqual(rows[0]["sum_ell"], 14)
        self.assertEqual(rows[1]["active"], 1)
        self.assertEqual(rows[1]["sum_ell"], 10)
        self.assertEqual(rows[0]["pred"][8], 7.0)
        self.assertIsNone(rows[0]["pred"][4])
        self.assertIn(16, rows[0]["pred"])
        self.assertIsNone(rows[0]["pred"][16])

    def test_frozen_rows_price_the_trees_each_lookahead_layer_launched(self):
        # Lookahead launched layer 2 for both trees before the shallow one
        # stopped there, so row 1 holds both.
        deep = SimpleNamespace(depth=3, prefix=10, forwarded_layers=3)
        shallow = SimpleNamespace(depth=2, prefix=4, forwarded_layers=2)
        seen = []

        def predict(_scheduler, width, active, sum_ell):
            seen.append((int(width), int(active), int(sum_ell)))
            return 7.0

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            side_effect=predict,
        ):
            rows = _freeze_layer_rows(SimpleNamespace(), [deep, shallow])
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["active"] for row in rows], [2, 2])
        self.assertEqual([row["sum_ell"] for row in rows], [14, 14])
        self.assertIn((8, 2, 14), seen)
        # Ordinary stamps (depth - 1) give the same rows as no stamp.
        deep.forwarded_layers, shallow.forwarded_layers = 2, 1
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=7.0,
        ):
            rows = _freeze_layer_rows(SimpleNamespace(), [deep, shallow])
        self.assertEqual([row["active"] for row in rows], [2, 1])
        self.assertEqual([row["sum_ell"] for row in rows], [14, 10])

    def test_tau_round_stays_out_of_replay(self):
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        for k in (2, 4, 8, 16, 32, 64):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        policy._rounds = 11
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=None,
        ):
            plan = make_round(SimpleNamespace(), [req])
        self.assertTrue(plan.use_tau)
        self.assertFalse(plan.replay_eligible)
        self.assertEqual(plan.locked_k, 16)
        self.assertEqual(plan.width, 4)
        self.assertEqual(plan.replay_kind, "probe_w")

    def test_foreign_verify_bucket_warns_once(self):
        reset_policy()
        with self.assertLogs(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_policy",
            level="WARNING",
        ) as logs:
            ingest_verify_samples([[1, 8, 99999, 10000], [1, 8, 99999, 11000]])
            ingest_verify_samples([[1, 8, 256, 10000]])
        foreign = [line for line in logs.output if "99999" in line]
        self.assertEqual(len(foreign), 1)
        self.assertEqual(policy._clock, {})

    def test_probe_round_cap_stays_on_the_flat_k(self):
        reset_policy()
        policy._probe_rounds = 54
        policy._rounds = 20
        for k in (2, 4, 8, 16, 32, 64):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(SimpleNamespace(), [req])
        self.assertFalse(plan.use_tau)
        self.assertIsNone(plan.locked_k)
        self.assertEqual(plan.replay_kind, "probe_w")
        self.assertFalse(plan.replay_eligible)
        self.assertEqual(policy._probe_rounds, 54)

        reset_policy()
        policy._probe_rounds = 54
        policy._rounds = 20
        for k in (2, 4, 8, 16, 32):
            observe_verify(1, k, 256, 10.0)
            observe_verify(1, k, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            short = make_round(SimpleNamespace(), [req])
        self.assertFalse(short.use_tau)
        self.assertIsNone(short.locked_k)
        self.assertFalse(short.replay_eligible)
        self.assertEqual(policy._probe_rounds, 54)

    def test_replay_k_stays_inside_retained_nodes(self):
        self.assertEqual(
            _select_replay_k(
                [[0.4, 0.3]], [1.0], 1.0, {32: 1.0}, 32, cap=2, flat_k_value=16
            ),
            16,
        )
        self.assertEqual(
            _select_replay_k(
                [[0.4, 0.3]],
                [1.0],
                1.0,
                {2: 1.0, 32: 5.0},
                32,
                cap=2,
                flat_k_value=16,
            ),
            2,
        )

    def test_layer_prefix_ridge_stays_inside_the_seen_span(self):
        model = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        for prefix, cost in (
            (900.0, 5.8),
            (900.0, 6.2),
            (903.0, 5.7),
            (903.0, 6.3),
        ):
            model.update([1.0, prefix], cost)
        self.assertLess(abs(model.coefficients()[1]), 1e-3)
        ledger = ClearLedger()
        ledger.layer_models[(4, "graph", 1)] = model
        sched = SimpleNamespace(_clear_ledger=ledger, tp_rank=0)
        near = predict_layer_ms(sched, 4, 1, 1000)
        self.assertIsNotNone(near)
        self.assertGreater(near, 0.0)
        self.assertLess(abs(near - 6.0), 1.0)
        self.assertIsNone(predict_layer_ms(sched, 4, 1, 2500))

        negative = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        for prefix in (900.0, 900.0, 903.0, 903.0):
            negative.update([1.0, prefix], -1.0)
        ledger.layer_models[(8, "graph", 1)] = negative
        self.assertIsNone(predict_layer_ms(sched, 8, 1, 901))

    def test_layer_cells_keep_their_own_slope_and_span(self):
        def fit(pairs):
            model = ForgettingRegressor(
                2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
            )
            for prefix, cost in pairs:
                model.update([1.0, float(prefix)], float(cost))
            return model

        small = [(200.0, 4.2), (400.0, 6.0), (600.0, 8.1), (800.0, 10.0)]
        large = [(200.0, 14.0), (400.0, 24.2), (600.0, 34.0), (800.0, 44.1)]
        wide = [(4000.0, 14.0), (5000.0, 15.0), (6000.0, 16.0), (7000.0, 17.0)]
        ledger = ClearLedger()
        ledger.layer_models[(8, "graph", 1)] = fit(small)
        ledger.layer_models[(8, "graph", 4)] = fit(large)
        sched = SimpleNamespace(_clear_ledger=ledger, tp_rank=0)
        low = predict_layer_ms(sched, 8, 1, 500)
        high = predict_layer_ms(sched, 8, 3, 500)
        self.assertIsNotNone(low)
        self.assertIsNotNone(high)
        self.assertLess(abs(low - 7.0), 1.0)
        self.assertGreater(high, low + 10.0)
        slope_low = layer_sum_ell_slope(sched, 8, 1)
        slope_high = layer_sum_ell_slope(sched, 8, 3)
        self.assertIsNotNone(slope_low)
        self.assertIsNotNone(slope_high)
        self.assertGreater(slope_high, slope_low + 0.02)
        self.assertIsNone(predict_layer_ms(sched, 8, 2, 500))

        ledger.layer_models[(8, "graph", 4)] = fit(wide)
        self.assertIsNotNone(predict_layer_ms(sched, 8, 3, 2000))
        self.assertIsNone(predict_layer_ms(sched, 8, 1, 2000))
        self.assertLess(abs(predict_layer_ms(sched, 8, 1, 500) - low), 1e-6)

    def test_layer_graph_bs_uses_the_captured_list(self):
        padded = SimpleNamespace(_clear_layer_capture_bs=(1, 2, 4))
        exact = SimpleNamespace(_clear_layer_capture_bs=(1, 2, 3, 4))
        self.assertEqual(layer_graph_bs(padded, 3), 4)
        self.assertEqual(layer_graph_bs(exact, 3), 3)
        self.assertEqual(layer_graph_bs(SimpleNamespace(), 3), 4)
        strict = SimpleNamespace(
            _clear_layer_capture_bs=(1, 2, 4),
            _clear_layer_disable_padding=True,
        )
        self.assertEqual(layer_graph_bs(strict, 2), 2)
        self.assertEqual(layer_graph_bs(strict, 3), 4)

    def test_keep_uses_each_count_its_own_order(self):
        long = {
            "e": {8: 0.0},
            "g": {8: 10.0},
            "ell": 100,
            "c": 1.0,
            "item": "long",
            "growing": True,
        }
        shorts = [
            {
                "e": {8: 0.0},
                "g": {8: 3.0},
                "ell": 1,
                "c": 1.0,
                "item": name,
                "growing": True,
            }
            for name in ("b", "c", "d", "e")
        ]
        requests = [long, *shorts]

        def kappa(m):
            return 0.0 if int(m) < 4 else 100.0

        one = keep_by_net_benefit(
            requests,
            theta=1.0,
            verify_times={8: 1.0},
            layer_cost=lambda m, _ell: 0.0 if int(m) == 1 else None,
            kappa=kappa,
        )
        four = keep_by_net_benefit(
            requests,
            theta=1.0,
            verify_times={8: 1.0},
            layer_cost=lambda m, _ell: 0.0 if int(m) == 4 else None,
            kappa=kappa,
        )
        self.assertEqual(one, ["long"])
        self.assertEqual(four, ["b", "c", "d", "e"])

    def test_narrow_probe_counts_samples_at_this_graph_batch(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
            PROBE_W_IDLE,
            _narrow_idle,
            _probe_w_fill,
        )

        reset_policy()
        ledger = ClearLedger()
        other = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        other.n = LAYER_MIN_SAMPLES
        ledger.layer_models[(4, "graph", 4)] = other
        sched = SimpleNamespace(
            _clear_ledger=ledger,
            _clear_layer_capture_bs=(1, 2, 4),
        )
        _narrow_idle[(1, 4)] = PROBE_W_IDLE
        self.assertEqual(
            choose_build_width(1, ledger_on=True, eligible=True, scheduler=sched),
            (4, "probe_w"),
        )
        self.assertTrue(_probe_w_fill[(1, 4)])
        ready = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        ready.n = LAYER_MIN_SAMPLES
        ledger.layer_models[(4, "graph", 1)] = ready
        self.assertEqual(
            choose_build_width(1, ledger_on=True, eligible=True, scheduler=sched),
            (8, "ordinary"),
        )

    def test_probe_w_stops_once_four_layer_samples_exist(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
            PROBE_W_IDLE,
            _narrow_idle,
        )

        reset_policy()
        ledger = ClearLedger()
        sched = SimpleNamespace(_clear_ledger=ledger)
        self.assertEqual(
            choose_build_width(1, ledger_on=True, eligible=True, scheduler=sched),
            (4, "probe_w"),
        )
        filled = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        filled.n = LAYER_MIN_SAMPLES
        ledger.layer_models[(4, "graph", 1)] = filled
        self.assertEqual(
            choose_build_width(1, ledger_on=True, eligible=True, scheduler=sched),
            (8, "ordinary"),
        )
        _narrow_idle[(1, 4)] = PROBE_W_IDLE
        again = [
            choose_build_width(1, ledger_on=True, eligible=True, scheduler=sched)
            for _ in range(3)
        ]
        self.assertEqual(again, [(4, "probe_w"), (4, "probe_w"), (8, "ordinary")])

    def test_narrow_width_probes_early_when_the_prefix_is_unpriced(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
            _narrow_idle,
        )

        def prepared(idle):
            reset_policy()
            ledger = ClearLedger()
            filled = ForgettingRegressor(
                2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
            )
            filled.n = LAYER_MIN_SAMPLES
            ledger.layer_models[(4, "graph", 1)] = filled
            _narrow_idle[(1, 4)] = idle
            return SimpleNamespace(_clear_ledger=ledger)

        due = prepared(policy.EXPLORE_EVERY)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=None,
        ):
            self.assertEqual(
                choose_build_width(
                    1, ledger_on=True, eligible=True, scheduler=due, sum_ell=5000
                ),
                (4, "probe_w"),
            )
        early = prepared(policy.EXPLORE_EVERY - 1)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=None,
        ):
            self.assertEqual(
                choose_build_width(
                    1, ledger_on=True, eligible=True, scheduler=early, sum_ell=5000
                ),
                (8, "ordinary"),
            )
        covered = prepared(policy.EXPLORE_EVERY)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            self.assertEqual(
                choose_build_width(
                    1,
                    ledger_on=True,
                    eligible=True,
                    scheduler=covered,
                    sum_ell=5000,
                ),
                (8, "ordinary"),
            )

    def test_external_event_clears_fits_and_keeps_width_and_theta(self):
        reset_policy()
        assign_persistent_width(1, 16)
        observe_price(1, 4.0, 2.0)
        note_verified("kept", 10, 2.0)
        settle_verified(["kept"], [13])
        kept = accept_ratio("kept")
        note_verified("pending", 10, 1.0, 3)
        observe_verify(1, 8, 256, 10.0)
        from sglang.srt.speculative.clear_tree_remote import clear_tree_wpair as wpair

        wpair.superset_due(1, 64, None)
        self.assertGreater(wpair._blocks[(1, None)]["virt"], 0.0)
        ledger = ClearLedger()
        fitted = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        fitted.n = 4
        ledger.layer_models[(8, "graph", 1)] = fitted
        ledger.verify_model = ForgettingRegressor(4, 6)
        ledger.verify_samples = 3
        ledger.open = object()
        sched = SimpleNamespace(
            _clear_ledger=ledger,
            _clear_replay_hold={"tree": 1},
            _clear_replay_closed={"excluded": False},
            _clear_replay_pending={"old": True},
            _clear_replay_to_hold=[object()],
        )
        price = theta(1)
        on_external_event(sched)
        self.assertEqual(persistent_width(1), 16)
        self.assertAlmostEqual(theta(1), price)
        self.assertAlmostEqual(accept_ratio("kept"), kept)
        self.assertEqual(policy._pending, {})
        self.assertEqual(policy._clock, {})
        self.assertEqual(policy._probe_rounds, 0)
        self.assertEqual(ledger.layer_models, {})
        self.assertIsNone(ledger.verify_model)
        self.assertEqual(ledger.verify_samples, 0)
        self.assertIsNone(ledger.open)
        self.assertEqual(sched._clear_replay_hold, {"tree": 1})
        self.assertEqual(sched._clear_replay_closed, {"excluded": False})
        self.assertEqual(sched._clear_replay_pending, {"old": True})
        self.assertFalse(sched._clear_replay_to_hold)
        self.assertEqual(wpair._blocks, {})

    def test_target_gap_skips_price_accept_and_layer_fit(self):
        reset_policy()
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [100], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.note_idle()
        ledger.queue_layer(
            {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 100,
                "host_us": 1000,
                "gpu_us": 4000,
                "path": "graph",
                "post_reply": False,
            }
        )
        note_verified("a", 100, 1.5, 3)
        before = theta(1)
        jumped = _step(ledger, ["a"], [110], 2, 1.5)
        self.assertIn("target_gap", jumped["exclude_reason"])
        self.assertTrue(jumped["excluded"])
        self.assertFalse(jumped["price_kept"])
        self.assertEqual(theta(1), before)
        self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 0)
        self.assertNotIn("a", policy._sum_a)
        self.assertEqual(policy._pending, {})

        ledger.mark_stop(2.0)
        ledger.mark_send(2.1)
        ledger.mark_post(2.2)
        ledger.note_idle()
        note_verified("a", 110, 1.5, 3)
        kept = _step(ledger, ["a"], [114], 4, 2.5)
        self.assertNotIn("target_gap", kept["exclude_reason"])
        self.assertTrue(kept["price_kept"])
        self.assertAlmostEqual(policy._sum_a["a"], 3.0)

    def test_prefix_jump_without_depth_is_kept(self):
        reset_policy()
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [100], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.note_idle()
        note_verified("a", 100, 1.5)
        record = _step(ledger, ["a"], [200], 2, 1.5)
        self.assertNotIn("target_gap", record["exclude_reason"])
        self.assertTrue(record["price_kept"])
        self.assertAlmostEqual(policy._sum_a["a"], 99.0)

    def test_close_writes_draft_t_k_into_the_verify_table(self):
        reset_policy()
        ledger = ClearLedger(active_rids=["a", "b", "c", "d"])
        _step(ledger, ["a", "b", "c", "d"], [100, 100, 100, 100], 1, 0.0)
        ledger.open.k = 16
        ledger.mark_stop(1.0)
        ledger.mark_send(1.02)
        ledger.mark_post(1.03)
        ledger.note_idle()
        record = _step(ledger, ["a", "b", "c", "d"], [100, 100, 100, 100], 2, 1.08)
        bucket = smallest_bucket(100 + 16 + 1, runtime_kv_buckets())
        self.assertEqual(record["t_k_us"], 80000)
        self.assertFalse(record["excluded"])
        self.assertIsNone(record["hold_ms"])
        self.assertEqual(policy._clock[(4, 16, bucket)], [80.0])
        self.assertEqual(policy._clock_ell[(4, 16, bucket)], [100])

        ledger.open.k = 16
        ledger.mark_stop(2.0)
        ledger.mark_send(2.02)
        ledger.mark_post(2.03)
        second = _step(ledger, ["a", "b", "c", "d"], [100, 100, 100, 100], 3, 2.08)
        self.assertFalse(second["excluded"])
        self.assertEqual(policy._clock[(4, 16, bucket)], [80.0, 80.0])
        self.assertEqual(policy._clock_ell[(4, 16, bucket)], [100, 100])

        idle = ClearLedger(active_rids=[])
        _step(idle, ["a", "b", "c", "d"], [100, 100, 100, 100], 4, 3.0)
        idle.open.k = 16
        idle.mark_stop(3.0)
        idle.mark_send(3.0)
        idle.mark_post(3.01)
        idle.note_idle()
        skipped = _step(idle, ["a", "b", "c", "d"], [100, 100, 100, 100], 5, 3.08)
        self.assertIn("idle_start", skipped["exclude_reason"])
        self.assertEqual(policy._clock[(4, 16, bucket)], [80.0, 80.0])

    def test_layer_wall_uses_the_gap_between_forwards(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 0.0)
        samples = []
        for t0, layer in ((0.0, 2), (0.012, 3), (0.025, 4)):
            sample = {
                "layer": layer,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 16,
                "host_us": 1,
                "gpu_us": 1,
                "path": "graph",
                "post_reply": False,
                "t0": t0,
            }
            ledger.queue_layer(sample)
            samples.append(sample)
        ledger.mark_stop(0.040)
        ledger.mark_send(0.040)
        ledger.mark_post(0.041)
        ledger.note_idle()
        record = _step(ledger, ["a"], [16], 2, 0.050)
        self.assertEqual([item["wall_us"] for item in samples], [12000, 13000, 15000])
        model = ledger.layer_models[(8, "graph", 1)]
        self.assertEqual(model.n, 3)
        expected = ((12.0 * FORGET + 13.0) * FORGET) + 15.0
        self.assertAlmostEqual(model.xty[0], expected)
        self.assertEqual(record["seed_ms"], 0.0)
        self.assertAlmostEqual(record["layer_wall_ms"], 40.0)

    def test_post_reply_layer_does_not_fit(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 0.0)
        ledger.queue_layer(
            {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 16,
                "host_us": 1000,
                "gpu_us": 1000,
                "path": "graph",
                "post_reply": False,
            }
        )
        ledger.queue_layer(
            {
                "layer": 3,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 16,
                "host_us": 9000,
                "gpu_us": 9000,
                "path": "graph",
                "post_reply": True,
                "t0": 1.0,
            }
        )
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.note_idle()
        _step(ledger, ["a"], [16], 2, 1.4)
        self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 1)

    def test_post_reply_sample_does_not_count_for_prefit(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit as fit
        from sglang.srt.speculative.clear_tree_remote import clear_tree_prefit as prefit

        plan = prefit.build_plan(prefit.PlanInputs((1,), (8,), (8,), (256,), 8))
        state = fit.PrefitState("abcd12341", plan)
        scheduler = SimpleNamespace(_clear_prefit=state)
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 0.0)
        ledger.open.prefit = {"phase": "keep", "group": "w", "run": "abcd12341"}
        ledger.queue_layer(
            {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 16,
                "host_us": 1000,
                "gpu_us": 1000,
                "path": "graph",
                "post_reply": False,
            }
        )
        ledger.queue_layer(
            {
                "layer": 3,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 16,
                "host_us": 9000,
                "gpu_us": 9000,
                "path": "graph",
                "post_reply": True,
                "t0": 1.0,
            }
        )
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.note_idle()
        ledger.on_packet(
            "step",
            ["a"],
            "sess",
            2,
            [16],
            8,
            now=1.4,
            scheduler=scheduler,
        )
        self.assertEqual(state.layers[(8, "graph", 1)].n, 1)
        self.assertEqual(getattr(ledger.layer_models.get((8, "graph", 1)), "n", 0), 0)

    def test_mark_stop_keeps_the_first_time(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 0.0)
        ledger.mark_stop(1.5)
        ledger.mark_stop(9.0)
        self.assertEqual(ledger.open.t_stop, 1.5)

    def _row_short_round(self, short):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            mark_round_row_short,
        )

        ledger = ClearLedger(active_rids=["a", "b"])
        sched = SimpleNamespace(_clear_ledger=ledger)
        _step(ledger, ["a", "b"], [32, 40], 1, 1.0)
        with patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"}):
            mark_round_row_short(sched, short)
        return ledger

    def test_row_short_rids_leave_the_round_but_not_its_fits(self):
        ledger = self._row_short_round(["b"])
        rnd = ledger.open
        self.assertEqual((rnd.rids, rnd.prefix_lens, rnd.b), (["a"], [32], 1))
        self.assertEqual(rnd.row_short_rids, {"b"})
        ledger.mark_stop(1.0)
        ledger.mark_send(1.0)
        ledger.mark_post(1.01)
        with patch.object(
            ledger, "_observe_round_verify", wraps=ledger._observe_round_verify
        ) as observe, patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_policy.observe_price"
        ) as price:
            # "b" is still in the next packet; it is not a new request.
            record = _step(ledger, ["a", "b"], [34, 41], 2, 1.08)
        self.assertNotIn("new_rid", record["exclude_reason"])
        self.assertNotIn("row_short", record["exclude_reason"])
        self.assertFalse(record["excluded"])
        self.assertEqual(record["b"], 1)
        self.assertEqual(record["rids"], ["a"])
        self.assertEqual(record["row_short_rids"], ["b"])
        # Price counts only the drafted request: 32 -> 34.
        self.assertEqual(record["price_tokens"], 2)
        # The Target batch still held "b": no T_K, H, Q or Θ from this round,
        # since the round's time covers verifying "b" while b is 1.
        self.assertIs(observe.call_args.args[2], True)
        self.assertFalse(record["price_kept"])
        price.assert_not_called()
        self.assertEqual(ledger.open.row_short_rids, set())

    def test_round_without_row_short_requests_keeps_its_price(self):
        # Control for the case above: the same round with nothing dropped.
        ledger = self._row_short_round([])
        self.assertEqual(ledger.open.b, 2)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.0)
        ledger.mark_post(1.01)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_policy.observe_price"
        ) as price:
            record = _step(ledger, ["a", "b"], [34, 41], 2, 1.08)
        self.assertEqual(record["row_short_rids"], [])
        self.assertTrue(record["price_kept"])
        price.assert_called_once()
        self.assertEqual(price.call_args.args[:2], (2, 3))

    def test_round_with_only_row_short_requests_is_excluded(self):
        ledger = self._row_short_round(["a", "b"])
        self.assertEqual(ledger.open.b, 0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.0)
        ledger.mark_post(1.01)
        record = _step(ledger, ["a", "b"], [33, 41], 2, 1.08)
        self.assertIn("row_short", record["exclude_reason"])
        self.assertNotIn("new_rid", record["exclude_reason"])
        self.assertTrue(record["excluded"])

    def test_fallback_round_stays_out_of_the_fits(self):
        saved = os.environ.get("SGLANG_CLEAR_LEDGER")
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"

        def _restore_ledger_flag():
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_LEDGER", None)
            else:
                os.environ["SGLANG_CLEAR_LEDGER"] = saved

        self.addCleanup(_restore_ledger_flag)
        ledger = ClearLedger(active_rids=["a"])
        sched = SimpleNamespace(
            _clear_ledger=ledger,
            _clear_build_token=1,
            _clear_target_prefix={},
        )
        _step(ledger, ["a"], [32], 1, 1.0)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 4, output_ids=[])
        install_fallback_plan(sched, [req])
        self.assertTrue(ledger.open.fallback)
        ledger.open.k = 16
        ledger.queue_layer(
            {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 32,
                "host_us": 1000,
                "gpu_us": 1000,
                "path": "graph",
                "post_reply": False,
            }
        )
        ledger.mark_stop(1.0)
        ledger.mark_send(1.0)
        ledger.mark_post(1.01)
        ledger.note_idle()
        note_verified("a", 32, 5.0, 2)
        record = _step(ledger, ["a"], [34], 2, 1.08)
        self.assertIn("fallback", record["exclude_reason"])
        self.assertFalse(record["price_kept"])
        self.assertEqual(policy._clock, {})
        self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 0)
        self.assertNotIn("a", policy._sum_a)
        self.assertEqual(policy._pending, {})

    def test_stop_rule_keeps_the_same_request_and_refits(self):
        good = _rows_state([[0.5, 0, 0, 0, 0, 0, 0, 0]], "good", 1)
        poor = _rows_state([[0.05, 0, 0, 0, 0, 0, 0, 0]], "poor", 100)
        kept = select_continuing(
            [good, poor],
            [good, poor],
            theta=1.0,
            verify_times={8: 1.0, 16: 1.0, 32: 1.0},
            layer_cost=lambda active, _ell: 0.05 if int(active) == 1 else 0.5,
            kappa=0.1,
        )
        self.assertEqual([item.rid for item in kept], ["good"])
        reg = ForgettingRegressor(2, 1)
        reg.update([1.0, 0.0], 1.0)
        first = list(reg.coefficients())
        self.assertEqual(reg.coefficients(), first)
        reg.update([1.0, 1.0], 3.0)
        self.assertNotEqual(reg.coefficients(), first)

    def test_gain_ratio_shrinks_the_upper_bound(self):
        self.assertEqual(gain_ratio(), 1.0)
        policy._gain_pred = 10.0
        policy._gain_actual = 6.0
        self.assertAlmostEqual(gain_ratio(), (6.0 + 3.0) / (10.0 + 3.0))
        state = _rows_state([[0.4, 0.2, 0.1, 0.0]], "r", 4)
        raw = _raw_marginal(state, 2)
        self.assertAlmostEqual(_marginal_gain(state, 2), raw * gain_ratio())
        policy._gain_pred = 10.0
        policy._gain_actual = 20.0
        self.assertEqual(gain_ratio(), 1.0)
        on_external_event(SimpleNamespace())
        self.assertEqual(policy._gain_pred, 10.0)
        self.assertEqual(policy._gain_actual, 20.0)
        self.assertEqual(gain_ratio(), 1.0)

    def test_gain_ratio_pin_keeps_the_full_bound(self):
        policy._gain_pred = 10.0
        policy._gain_actual = 6.0
        self.assertAlmostEqual(gain_ratio(), (6.0 + 3.0) / (10.0 + 3.0))
        with patch.dict(os.environ, {"SGLANG_CLEAR_GAIN_RATIO": "1"}):
            self.assertEqual(gain_ratio(), 1.0)
        self.assertAlmostEqual(gain_ratio(), (6.0 + 3.0) / (10.0 + 3.0))


class TestPacketWidthPair(CustomTestCase):
    def setUp(self):
        reset_policy()
        environment = patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"})
        environment.start()
        self.addCleanup(environment.stop)
        self.ledger = ClearLedger(active_rids=["a"])
        self.scheduler = SimpleNamespace(
            _clear_ledger=self.ledger,
            _clear_build_token=1,
            _clear_build_serial=1,
            _clear_replay_packet=("sess", 1),
            server_args=SimpleNamespace(clear_tree_width=8, clear_tree_max_depth=8),
            tp_rank=0,
            tp_size=1,
        )
        self.req = SimpleNamespace(rid="a", output_ids=[11])
        self.state = SimpleNamespace(
            depth=1,
            tokens=torch.arange(1, 9).reshape(1, 8),
            parents=torch.arange(8).reshape(1, 8),
            weight=torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.01, 0.01, 0.01, 0.01]]),
            prefix=4,
            rid="a",
        )
        self.plan = _value_plan()
        self.plan.replay_kind = "ordinary"
        self.plan.replay_eligible = True
        self.plan._frozen_k = 8
        self.plan._time = lambda _k: 5.0

    def test_post_reply_freezes_then_logs_d_wpair(self):
        scheduler = self.scheduler
        with patch.object(replay, "_layers_of", wraps=replay._layers_of) as freeze:
            replay.queue_hold_replay(scheduler, [self.req], [self.state], self.plan)
            freeze.assert_not_called()
        record = {"decision": "stay", "target": 8, "bucket": 1}
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_wpair.observe_pair",
            return_value=record,
        ) as observe, patch.object(ledger_module, "_emit") as emit:
            replay.run_post_reply(scheduler)
            replay.run_post_reply(scheduler)
        observe.assert_called_once()
        frozen = observe.call_args.args[0]
        self.assertEqual(frozen["width"], 8)
        self.assertTrue(frozen["eligible"])
        self.assertNotIn("output_len", frozen["trees"]["a"])
        self.assertIsNone(getattr(scheduler, "_clear_replay_hold", None))
        self.assertIn("d_wpair", [call.args[0] for call in emit.call_args_list])
        self.assertFalse(scheduler._clear_replay_to_hold)

    def test_ineligible_fallback_and_switched_width_do_not_observe(self):
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_wpair.observe_pair"
        ) as observe:
            self.plan.replay_eligible = False
            replay.queue_hold_replay(
                self.scheduler, [self.req], [self.state], self.plan
            )
            replay.run_post_reply(self.scheduler)
            observe.assert_not_called()

            self.scheduler._clear_replay_post_done = None
            self.plan.replay_eligible = True
            self.scheduler._clear_plan_fallback = True
            replay.queue_hold_replay(
                self.scheduler, [self.req], [self.state], self.plan
            )
            replay.run_post_reply(self.scheduler)
            observe.assert_not_called()

            self.scheduler._clear_replay_post_done = None
            self.scheduler._clear_plan_fallback = False
            replay.queue_hold_replay(
                self.scheduler, [self.req], [self.state], self.plan
            )
            assign_persistent_width(1, 16)
            replay.run_post_reply(self.scheduler)
            observe.assert_not_called()


    def test_retried_round_is_not_observed(self):
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_wpair.observe_pair",
            return_value=None,
        ) as observe:
            self.scheduler._clear_round_retried = True
            replay.queue_hold_replay(
                self.scheduler, [self.req], [self.state], self.plan
            )
            replay.run_post_reply(self.scheduler)
            observe.assert_not_called()
            # The plan itself was not degraded.
            self.assertFalse(getattr(self.scheduler, "_clear_plan_fallback", False))

            self.scheduler._clear_replay_post_done = None
            self.scheduler._clear_round_retried = False
            replay.queue_hold_replay(
                self.scheduler, [self.req], [self.state], self.plan
            )
            replay.run_post_reply(self.scheduler)
            observe.assert_called_once()


def _rows_state(rows, rid, prefix):
    weight = torch.tensor(rows, dtype=torch.float32)
    return SimpleNamespace(
        depth=int(weight.shape[0]),
        weight=weight,
        rid=rid,
        prefix=int(prefix),
        config=SimpleNamespace(max_depth=8, tau=0.4, width=int(weight.shape[1])),
    )


def _score_state(scores):
    weight = torch.zeros(1, 8)
    weight[0, : len(scores)] = torch.tensor(scores, dtype=torch.float32)
    return SimpleNamespace(
        depth=1,
        weight=weight,
        rid="r",
        prefix=4,
        config=SimpleNamespace(max_depth=8, tau=0.4, width=8),
    )


def _value_plan():
    return RoundPlan(
        width=8,
        k=8,
        use_tau=False,
        locked_k=None,
        theta_value=1.0,
        layer_ms=0.0,
        max_ell=10,
        batch=1,
        buckets=(256, 512, 1024, 2048, 4096),
    )


class TestHoldAndPrefitExclusions(CustomTestCase):
    def setUp(self):
        reset_policy()

    def _close(self, ledger, rpc, now, **kwargs):
        return ledger.on_packet(
            "step",
            ["a"],
            "sess",
            rpc,
            [32],
            8,
            now=now,
            **kwargs,
        )

    def test_matching_hold_splits_h_and_q(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(
            ledger,
            2,
            1.4,
            hold_ns=100_000_000,
            hold_rpc_seq=1,
            target_queued=True,
            step_bytes=40,
            reply_bytes=80,
            verify={
                "rpc_seq": 1,
                "fallback": False,
                "b": 1,
                "k": 8,
                "bucket": 256,
            },
        )
        self.assertEqual(record["t_k_us"], 400000)
        self.assertAlmostEqual(record["hold_ms"], 100.0)
        self.assertAlmostEqual(record["q_ms"], 300.0)
        self.assertTrue(record["target_queued"])
        self.assertEqual(record["step_bytes"], 40)
        self.assertEqual(record["reply_bytes"], 80)
        self.assertEqual(policy._clock[(1, 8, 256)], [100.0])
        self.assertTrue(policy._q_raw[(1, 8)])

    def test_d_round_logs_the_cuda_hold_terms(self):
        self.addCleanup(policy.set_hold_axis, None)
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [1, 2, 4]})
        policy.replace_hold_cells(
            [
                {"b": 2, "k": k, "bucket": 512, "samples_ms": [10.0] * 4, "ells": [200] * 4}
                for k in policy.VERIFY_KS
            ]
        )
        ledger = ClearLedger(active_rids=["a", "b"])
        _step(ledger, ["a", "b"], [300, 100], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = ledger.on_packet(
            "step", ["a", "b"], "sess", 2, [304, 104], 8, now=1.4
        )
        # Mean prefix per row of the b=2 graph, not the longest prefix.
        self.assertEqual(record["h_x"], 200)
        self.assertEqual(record["h_level_ms"], 0.0)
        self.assertEqual(record["h_prefit_share"], 1.0)

        # Without anchors the price is a cell mean: the terms stay null.
        reset_policy()
        ledger = ClearLedger(active_rids=["a", "b"])
        _step(ledger, ["a", "b"], [300, 100], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = ledger.on_packet(
            "step", ["a", "b"], "sess", 2, [304, 104], 8, now=1.4
        )
        self.assertIsNone(record["h_x"])
        self.assertIsNone(record["h_level_ms"])

        policy.set_hold_axis({"backend": "npu"})
        ledger = ClearLedger(active_rids=["a", "b"])
        _step(ledger, ["a", "b"], [300, 100], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = ledger.on_packet(
            "step", ["a", "b"], "sess", 2, [304, 104], 8, now=1.4
        )
        for key in ("h_x", "h_level_ms", "h_cell_ms", "h_prefit_share"):
            self.assertIsNone(record[key])

    def test_hold_above_t_k_is_dropped(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(ledger, 2, 1.4, hold_ns=500_000_000, hold_rpc_seq=1)
        self.assertIsNone(record["hold_ms"])
        self.assertEqual(ledger.hold_invalid, 1)
        self.assertEqual(policy._clock, {})

    def test_mismatched_rpc_does_not_write_hold(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(ledger, 2, 1.4, hold_ns=100_000_000, hold_rpc_seq=99)
        self.assertIsNone(record["hold_ms"])
        self.assertEqual(ledger.hold_invalid, 0)
        self.assertEqual(policy._clock, {})

    def test_draft_floor_still_writes_q(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(
            ledger,
            2,
            1.4,
            recv_queued=True,
            hold_ns=100_000_000,
            hold_rpc_seq=1,
            verify={
                "rpc_seq": 1,
                "fallback": False,
                "b": 1,
                "k": 8,
                "bucket": 256,
            },
        )
        self.assertTrue(record["draft_floor"])
        self.assertFalse(record["excluded"])
        self.assertEqual(policy._clock[(1, 8, 256)], [100.0])
        self.assertTrue(policy._q_raw[(1, 8)])

    def test_prefit_rounds_skip_theta_and_accepts(self):
        for phase, group, reason in (
            ("warmup", "warm", "warmup"),
            ("mixed", "mixed", "prefit_mixed"),
            ("keep", "v", "prefit_bucket"),
        ):
            with self.subTest(phase=phase):
                reset_policy()
                ledger = ClearLedger(active_rids=["a"])
                _step(ledger, ["a"], [32], 1, 1.0)
                ledger.open.prefit = {
                    "phase": phase,
                    "group": group,
                    "bucket": 512,
                }
                ledger.mark_stop(1.0)
                ledger.mark_send(1.1)
                note_verified("a", 32, 1.0, 1)
                before = theta(1)
                record = self._close(ledger, 2, 1.4)
                self.assertIn(reason, record["exclude_reason"])
                self.assertFalse(record["price_kept"])
                self.assertEqual(theta(1), before)
                self.assertEqual(policy._pending, {})
                self.assertEqual(policy._clock, {})

    def test_width_sweep_skips_hold_and_q(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.open.prefit = {"phase": "keep", "group": "w"}
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(ledger, 2, 1.4, hold_ns=100_000_000, hold_rpc_seq=1)
        self.assertNotIn("warmup", record["exclude_reason"])
        self.assertNotIn("prefit_bucket", record["exclude_reason"])
        self.assertFalse(record["price_kept"])
        self.assertEqual(policy._clock, {})
        self.assertEqual(policy._q_raw, {})

    def test_unseen_target_writes_t_k_on_the_first_round(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(ledger, 2, 1.4)
        self.assertIsNone(record["hold_ms"])
        self.assertFalse(ledger.split_capable)
        self.assertEqual(policy._clock[(1, 8, 256)], [400.0])

    def test_capable_target_does_not_store_t_k(self):
        ledger = ClearLedger(active_rids=["a"])
        ledger.split_capable = True
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(ledger, 2, 1.4)
        self.assertIsNone(record["hold_ms"])
        self.assertEqual(policy._clock, {})
        self.assertTrue(ledger.split_capable)

    def test_over_bucket_writes_neither_h_nor_q(self):
        saved = os.environ.get("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS")
        os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = "256"
        try:
            ledger = ClearLedger(active_rids=["a"])
            ledger.split_capable = True
            _step(ledger, ["a"], [300], 1, 1.0)
            ledger.mark_stop(1.0)
            ledger.mark_send(1.1)
            record = self._close(
                ledger, 2, 1.4, hold_ns=100_000_000, hold_rpc_seq=1
            )
            self.assertAlmostEqual(record["q_ms"], 300.0)
            self.assertEqual(policy._clock, {})
            self.assertEqual(policy._q_raw, {})
        finally:
            if saved is None:
                os.environ.pop("SGLANG_NPU_TREE_GRAPH_KV_BUCKETS", None)
            else:
                os.environ["SGLANG_NPU_TREE_GRAPH_KV_BUCKETS"] = saved

    def test_target_fallback_skips_h_and_q(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(
            ledger,
            2,
            1.4,
            hold_ns=100_000_000,
            hold_rpc_seq=1,
            verify={"rpc_seq": 1, "fallback": True, "b": 1, "k": 8, "bucket": 256},
        )
        self.assertIn("target_fallback", record["exclude_reason"])
        self.assertEqual(policy._clock, {})
        self.assertEqual(policy._q_raw, {})

    def test_target_shape_labels_h_and_q(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(
            ledger,
            2,
            1.4,
            hold_ns=100_000_000,
            hold_rpc_seq=1,
            verify={"rpc_seq": 1, "fallback": False, "b": 1, "k": 16, "bucket": 512},
        )
        self.assertEqual(record["k"], 8)
        self.assertEqual(policy._clock[(1, 16, 512)], [100.0])
        self.assertNotIn((1, 8, 256), policy._clock)
        self.assertTrue(policy._q_raw[(1, 16)])
        self.assertNotIn((1, 8), policy._q_raw)

    def test_excluded_gap_does_not_make_a_capable_target_legacy(self):
        saved = os.environ.get("SGLANG_CLEAR_LEDGER")
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        try:
            ledger = ClearLedger(active_rids=["a"])
            scheduler = SimpleNamespace(
                server_args=SimpleNamespace(clear_tree_width=8),
                tp_rank=0,
                tp_size=1,
                _clear_ledger=ledger,
                sr_server=None,
            )
            ledger_module.note_packet(
                scheduler,
                SimpleNamespace(
                    action="prefill",
                    reqs=[SimpleNamespace(rid="a", base_committed_len=32)],
                    session_id="sess",
                    rpc_seq=1,
                    target_info={"backend": "npu", "tp": 2},
                    target_residence_ns=None,
                    target_residence_rpc_seq=None,
                    target_queued=None,
                ),
            )
            self.assertTrue(ledger.split_capable)
            _step(ledger, ["a"], [32], 2, 1.0)
            ledger.mark_stop(1.0)
            ledger.mark_send(1.1)
            ledger.on_packet("prefill", ["extra"], "sess", 3, [8], 8, now=1.2)
            record = self._close(ledger, 4, 1.5)
            self.assertIn("prefill", record["exclude_reason"])
            self.assertTrue(ledger.split_capable)
            self.assertEqual(policy._clock, {})
            ledger.mark_stop(1.5)
            ledger.mark_send(1.6)
            record = self._close(ledger, 5, 1.9)
            self.assertEqual(record["exclude_reason"], [])
            self.assertEqual(policy._clock, {})
            self.assertTrue(ledger.split_capable)
            ledger.drop_open()
            self.assertFalse(ledger.split_capable)
            ledger_module.note_packet(
                scheduler,
                SimpleNamespace(
                    action="step",
                    reqs=[SimpleNamespace(rid="a", base_committed_len=32)],
                    session_id="sess",
                    rpc_seq=6,
                    target_info=None,
                    target_residence_ns=100_000_000,
                    target_residence_rpc_seq=5,
                    target_queued=None,
                ),
            )
            self.assertTrue(ledger.split_capable)
        finally:
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_LEDGER", None)
            else:
                os.environ["SGLANG_CLEAR_LEDGER"] = saved


    def test_late_report_merges_by_the_original_rpc(self):
        ledger = ClearLedger(active_rids=["a"])
        ledger.split_capable = True
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(
            ledger, 2, 1.4, hold_ns=100_000_000, hold_rpc_seq=1
        )
        self.assertEqual(policy._clock, {})
        self.assertIn(("sess", 1), ledger._pending_rounds)
        self.assertEqual(ledger._pending_rounds[("sess", 1)]["ell"], 32)
        ledger.mark_stop(1.4)
        ledger.mark_send(1.5)
        self._close(
            ledger,
            3,
            1.8,
            hold_ns=80_000_000,
            hold_rpc_seq=2,
            verify={
                "rpc_seq": 1,
                "fallback": False,
                "path": "graph",
                "b": 1,
                "k": 8,
                "bucket": 256,
            },
        )
        self.assertEqual(policy._clock[(1, 8, 256)], [100.0])
        self.assertEqual(policy._clock_ell[(1, 8, 256)], [32])
        self.assertTrue(policy._q_raw[(1, 8)])
        self.assertNotIn(("sess", 1), ledger._pending_rounds)
        self.assertIn(("sess", 2), ledger._pending_rounds)
        self.assertNotIn("target_fallback", record["exclude_reason"])

    def test_eager_report_does_not_exclude_or_write(self):
        ledger = ClearLedger(active_rids=["a"])
        ledger.split_capable = True
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        record = self._close(
            ledger,
            2,
            1.4,
            hold_ns=100_000_000,
            hold_rpc_seq=1,
            verify={
                "rpc_seq": 1,
                "fallback": False,
                "path": "eager",
                "b": 1,
                "k": 8,
                "bucket": 256,
            },
        )
        self.assertNotIn("target_fallback", record["exclude_reason"])
        self.assertEqual(policy._clock, {})
        self.assertEqual(policy._q_raw, {})
        self.assertEqual(ledger._pending_rounds, {})

    def test_unmatched_report_does_not_label_the_closed_round(self):
        ledger = ClearLedger(active_rids=["a"])
        ledger.split_capable = True
        _step(ledger, ["a"], [32], 1, 1.0)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        self._close(
            ledger,
            2,
            1.4,
            hold_ns=100_000_000,
            hold_rpc_seq=1,
            verify={
                "rpc_seq": 99,
                "fallback": False,
                "path": "graph",
                "b": 1,
                "k": 64,
                "bucket": 512,
            },
        )
        self.assertEqual(policy._clock, {})
        self.assertIn(("sess", 1), ledger._pending_rounds)
        self.assertEqual(ledger._pending_reports[("sess", 99)]["k"], 64)


class TestRoundQuoteAndPolicySplit(CustomTestCase):
    def setUp(self):
        reset_policy()
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        self.addCleanup(lambda: os.environ.pop("SGLANG_CLEAR_LEDGER", None))

    def test_one_quote_covers_layers_and_the_final_k(self):
        state = _rows_state([[0.5, 0.25, 0.12, 0.08, 0.04, 0.02, 0.01, 0.005]], "live", 4)
        plan = _value_plan()
        plan.cover_k = 32
        plan._verify_quotes = {}
        plan._layer_cost = lambda _active, _ell: 0.01
        plan.bind_states([state])
        prices = {8: 1.0, 16: 1.0}
        calls = []

        def fake(_batch, k, _bucket, _ell=None, **_kw):
            calls.append(int(k))
            return prices.get(int(k))

        with patch.object(policy, "predict_verify_ms", side_effect=fake):
            plan.begin_layer([state])
            grew = plan.should_grow(state)
            times = {
                int(k): float(spent)
                for k, spent in plan._verify_quotes.items()
                if spent is not None and int(k) <= int(plan.cover_k)
            }
            kept = select_continuing(
                [state],
                [state],
                theta=float(plan.theta_value),
                verify_times=times,
                layer_cost=plan._layer_cost,
                kappa=plan._kappa(),
                scores_for=plan._scores_for,
                stop_cap=8,
            )
            self.assertEqual(grew, state in list(kept or []))
            self.assertEqual(calls.count(8), 1)
            self.assertEqual(calls.count(16), 1)
            self.assertNotIn(32, plan._verify_quotes)
            self.assertNotIn(64, calls)
            quoted = [*calls, 32]

            state.weight = torch.cat(
                [state.weight, torch.tensor([[0.2, 0, 0, 0, 0, 0, 0, 0]])], dim=0
            )
            state.depth = 2
            plan.begin_layer([state])
            plan.should_grow(state)
            keep = plan.verify_k(state)
            plan.note(state, keep)
            self.assertEqual(calls, quoted)
            _, ordered, _ = plan._scores_for(state)
            ratio = accept_ratio(str(state.rid))
            values = {
                int(k): ratio * float(sum(ordered[: int(k)]))
                - float(plan.theta_value) * float(spent)
                for k, spent in plan._verify_quotes.items()
                if spent is not None and int(k) <= int(plan.cover_k)
            }
            self.assertEqual(keep, 16)
            self.assertEqual(keep, policy.select_k(values))
            self.assertAlmostEqual(policy._pending["live"]["e"], float(sum(ordered[:keep])))

            prices[16] = 100.0
            prices[32] = 0.25
            self.assertEqual(plan.verify_k(state), keep)
            self.assertEqual(plan._quoted(16), 1.0)
            self.assertIsNone(plan._quoted(32))
            self.assertEqual(calls, quoted)
            width = int(state.weight.shape[1])
            state.tokens = torch.zeros(state.depth, width, dtype=torch.long)
            state.parents = torch.zeros(state.depth, width, dtype=torch.long)
            plan._frozen_k = keep
            frozen = replay.hold_replay(
                SimpleNamespace(),
                [SimpleNamespace(rid="live")],
                [state],
                plan,
            )
            self.assertEqual(frozen["k"], keep)
            self.assertEqual(frozen["verify_ms"][16], 100.0)
            self.assertEqual(frozen["verify_ms"][8], 1.0)
            self.assertEqual(frozen["bonus"], 1)
            self.assertEqual(
                frozen["seed_ms"], float(policy.seed_estimate(plan.batch) or 0.0)
            )
            # A plan made outside make_round carries no width key or tag.
            self.assertIsNone(frozen["kv"])
            self.assertFalse(frozen["wider_priced"])
            self.assertIsNone(frozen["tag"])
            fresh = _value_plan()
            fresh.cover_k = 32
            fresh._verify_quotes = {}
            fresh.bind_states([state])
            self.assertEqual(fresh.verify_k(state), 8)
            self.assertEqual(plan._quoted(16), 1.0)

    def test_make_round_keeps_the_readiness_quote_for_the_online_plan(self):
        policy._probe_rounds = 12
        observe_verify(1, 16, 256, 10.0)
        observe_price(1, 2.0, 1.0)
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.ledger_enabled",
            return_value=True,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            return_value=1.0,
        ):
            plan = make_round(SimpleNamespace(), [req])
        self.assertIsNone(plan.locked_k)
        self.assertIn(16, plan._verify_quotes)
        seen = []
        real = policy.predict_verify_ms

        def spy(batch, k, bucket, ell=None, **kw):
            seen.append(int(k))
            return real(batch, k, bucket, ell, **kw)

        state = _score_state([0.4, 0.2, 0.1, 0.05])
        plan.bind_states([state])
        with patch.object(policy, "predict_verify_ms", side_effect=spy):
            plan.begin_layer([state])
            plan.should_grow(state)
            plan.verify_k(state)
        self.assertNotIn(16, seen)
        self.assertEqual(seen.count(8), 1)
        self.assertEqual(len(seen), len(set(seen)))

    def test_locked_prefit_and_fallback_do_not_hang_a_quote_table(self):
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        seen = []
        real = policy.predict_verify_ms

        def spy(batch, k, bucket, ell=None, **kw):
            seen.append(int(k))
            return real(batch, k, bucket, ell, **kw)

        with patch.object(policy, "predict_verify_ms", side_effect=spy):
            os.environ["SGLANG_CLEAR_LOCK_K"] = "32"
            try:
                locked = make_round(SimpleNamespace(_clear_ledger=False), [req])
            finally:
                os.environ.pop("SGLANG_CLEAR_LOCK_K", None)
            self.assertTrue(locked.use_tau)
            self.assertIsNone(locked._verify_quotes)
            self.assertEqual(seen, [16])
            seen.clear()
            fallback = policy.make_fallback_round(
                SimpleNamespace(_clear_target_prefix={}), [req]
            )
            self.assertTrue(fallback.fallback)
            self.assertIsNone(fallback._verify_quotes)
            self.assertEqual(seen, [])
            with patch(
                "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.prefit_plan",
                return_value={"use_tau": True, "width": 8, "k": 8},
            ):
                prefit = make_round(SimpleNamespace(), [req])
            self.assertEqual(prefit.prefit["k"], 8)
            self.assertIsNone(prefit._verify_quotes)
            self.assertEqual(seen, [])

    def test_cut_and_note_share_one_selected_k(self):
        prices = {8: 1.0, 16: 1.0}

        def fake(_batch, k, _bucket, _ell=None, **_kw):
            return prices.get(int(k))

        def counted(plan):
            calls = {"n": 0}
            real = plan._select

            def wrapped(states):
                calls["n"] += 1
                return real(states)

            plan._select = wrapped
            return calls

        def tree(rid, scores):
            state = ClearTreeState.create(ClearTreeConfig(width=8, tau=0.4, max_depth=2))
            state.depth = 1
            state.weight[0, : len(scores)] = torch.tensor(scores, dtype=torch.float32)
            state.tokens[0] = torch.arange(8)
            state.rid = rid
            state.prefix = 4
            return state

        with patch.object(policy, "predict_verify_ms", side_effect=fake):
            single = tree("one", [0.5, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])
            plan = _value_plan()
            plan._verify_quotes = {}
            plan.bind_states([single])
            calls = counted(plan)
            single.decider = plan
            step = step_after_layer(single)
            keep = int(plan._frozen_k)
            ordered = sorted(float(v) for v in single.weight[0].tolist())
            ordered.reverse()
            self.assertEqual(calls["n"], 1)
            self.assertTrue(step.is_final)
            self.assertEqual(int(step.verify.tokens.shape[0]), keep)
            self.assertAlmostEqual(
                policy._pending["one"]["e"], float(sum(ordered[:keep]))
            )

            left = tree("left", [0.6, 0.2, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005])
            right = tree("right", [0.3, 0.2, 0.1, 0.08, 0.04, 0.02, 0.01, 0.005])
            batch = _value_plan()
            batch.batch = 2
            batch.layer_ms = 0.1
            batch._verify_quotes = {}
            batch.bind_states([left, right])
            self.assertTrue(batch.defer_finish)
            calls = counted(batch)
            pending = {0, 1}
            results = {}
            _cut_deferred(batch, [left, right], pending, results)
            shared = int(batch._frozen_k)
            self.assertEqual(calls["n"], 1)
            self.assertFalse(pending)
            self.assertEqual(len(results[0][0]), shared)
            self.assertEqual(len(results[1][0]), shared)
            for rid, state in (("left", left), ("right", right)):
                ranked = sorted(float(v) for v in state.weight[0].tolist())
                ranked.reverse()
                self.assertAlmostEqual(
                    policy._pending[rid]["e"], float(sum(ranked[:shared]))
                )

    def test_policy_stages_sum_to_the_outer_sample(self):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [8], 1, 1.0)
        scheduler = SimpleNamespace(_clear_ledger=ledger)
        owner = SimpleNamespace(_scheduler=scheduler)

        @ledger_module.policy_timed(stage="final_k")
        def inner(_owner):
            return 7

        @ledger_module.policy_timed(stage="grow")
        def outer(_scheduler):
            return inner(owner)

        @ledger_module.policy_timed(stage="plan")
        def planned(_scheduler):
            return 1

        @ledger_module.policy_timed(stage="recv")
        def received(_scheduler):
            return 1

        with patch.object(
            ledger_module.time,
            "perf_counter",
            side_effect=[2.0, 2.005, 3.0, 3.004, 4.0, 4.001],
        ) as clock:
            self.assertEqual(outer(scheduler), 7)
            self.assertEqual(planned(scheduler), 1)
            self.assertEqual(received(scheduler), 1)
        self.assertEqual(clock.call_count, 6)
        self.assertAlmostEqual(ledger.open.policy_grow_ms, 5.0)
        self.assertEqual(ledger.open.policy_final_k_ms, 0.0)
        self.assertAlmostEqual(ledger.open.policy_plan_ms, 4.0)
        self.assertAlmostEqual(ledger.open.policy_recv_ms, 1.0)
        staged = (
            ledger.open.policy_recv_ms
            + ledger.open.policy_plan_ms
            + ledger.open.policy_grow_ms
            + ledger.open.policy_final_k_ms
        )
        self.assertAlmostEqual(staged, ledger.open.policy_ms)
        self.assertAlmostEqual(ledger.open.policy_ms, 10.0)

        scheduler._clear_in_post_reply = True
        with patch.object(ledger_module.time, "perf_counter") as clock:
            self.assertEqual(outer(scheduler), 7)
        clock.assert_not_called()
        self.assertAlmostEqual(ledger.open.policy_ms, 10.0)
        scheduler._clear_in_post_reply = False
        with patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "0"}), patch.object(
            ledger_module.time, "perf_counter"
        ) as clock:
            self.assertEqual(outer(scheduler), 7)
        clock.assert_not_called()

    def test_recv_time_lands_on_the_round_opened_by_that_packet(self):
        sched = SimpleNamespace(
            server_args=SimpleNamespace(clear_tree_width=8),
            tp_rank=0,
        )

        def packet(base, rpc):
            return SimpleNamespace(
                reqs=[
                    SimpleNamespace(
                        rid="a", base_committed_len=base, committed_ids=None
                    )
                ],
                action="step",
                session_id="s",
                rpc_seq=rpc,
            )

        ticks = {"n": 10.0}

        def clock():
            ticks["n"] += 0.002
            return ticks["n"]

        with patch.object(ledger_module.time, "perf_counter", side_effect=clock):
            note_packet(sched, packet(8, 1))
            first = sched._clear_ledger.open
            recv = first.policy_recv_ms
            self.assertGreater(recv, 0.0)
            self.assertAlmostEqual(
                recv,
                first.policy_recv_ms
                + first.policy_plan_ms
                + first.policy_grow_ms
                + first.policy_final_k_ms,
            )
            first.t_send = 1.0
            note_packet(sched, packet(9, 2))
            ledger_module.run_deferred_close(sched)
        closed = next(
            record
            for kind, record in sched._clear_ledger.pending_logs
            if kind == "d_round"
        )
        opened = sched._clear_ledger.open
        self.assertAlmostEqual(closed["policy_recv_ms"], recv)
        self.assertAlmostEqual(closed["policy_ms"], recv)
        self.assertGreater(opened.policy_recv_ms, 0.0)
        self.assertIsNot(opened, first)
        staged = (
            closed["policy_recv_ms"]
            + closed["policy_plan_ms"]
            + closed["policy_grow_ms"]
            + closed["policy_final_k_ms"]
        )
        self.assertAlmostEqual(staged, closed["policy_ms"])


class TestDeferredClose(CustomTestCase):
    """The previous round's accounting runs after the reply, with the same result."""

    def setUp(self):
        reset_policy()
        self._env = {
            name: os.environ.get(name)
            for name in ("SGLANG_CLEAR_LEDGER", "SGLANG_CLEAR_DEFER_CLOSE")
        }
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        os.environ.pop("SGLANG_CLEAR_DEFER_CLOSE", None)

    def tearDown(self):
        for name, value in self._env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        reset_policy()

    @staticmethod
    def _sched():
        return SimpleNamespace(
            server_args=SimpleNamespace(clear_tree_width=8),
            tp_rank=0,
        )

    @staticmethod
    def _packet(base, rpc, session="s"):
        return SimpleNamespace(
            reqs=[
                SimpleNamespace(rid="a", base_committed_len=base, committed_ids=None)
            ],
            action="step",
            session_id=session,
            rpc_seq=rpc,
        )

    def _drive(self, deferred):
        """Four STEP packets, each followed by one build and one reply."""
        if deferred:
            os.environ.pop("SGLANG_CLEAR_DEFER_CLOSE", None)
        else:
            os.environ["SGLANG_CLEAR_DEFER_CLOSE"] = "0"
        reset_policy()
        sched = self._sched()
        now = {"t": 100.0}
        with patch.object(ledger_module.time, "perf_counter", side_effect=lambda: now["t"]):
            for rpc, base in enumerate((100, 103, 107, 110), start=1):
                now["t"] = 100.0 + 0.07 * rpc
                ledger_module.note_packet(sched, self._packet(base, rpc))
                ledger = sched._clear_ledger
                ledger.open.k = 16
                # What RoundPlan.note writes while this round's tree is built.
                note_verified("a", base, 2.5 + rpc, 8)
                ledger.mark_stop(now["t"] + 0.020)
                ledger.mark_send(now["t"] + 0.021)
                # The Draft loop, after the reply and before the post step.
                ledger_module.run_deferred_close(sched)
        closed = [
            dict(record)
            for kind, record in sched._clear_ledger.pending_logs
            if kind == "d_round"
        ]
        state = {
            "clock": {key: list(rows) for key, rows in policy._clock.items()},
            "sum_a": dict(policy._sum_a),
            "sum_e": dict(policy._sum_e),
            "price_ms": dict(policy._price_ms),
            "price_tok": dict(policy._price_tok),
            "pending": {key: dict(item) for key, item in policy._pending.items()},
        }
        return closed, state

    def test_close_waits_for_the_post_step(self):
        sched = self._sched()
        ledger_module.note_packet(sched, self._packet(100, 1))
        ledger = sched._clear_ledger
        ledger.open.k = 16
        note_verified("a", 100, 2.5, 8)
        ledger.mark_stop()
        ledger.mark_send()
        ledger_module.note_packet(sched, self._packet(103, 2))
        self.assertIsNotNone(ledger.deferred)
        self.assertFalse([1 for kind, _ in ledger.pending_logs if kind == "d_round"])
        self.assertEqual(policy._pending, {})
        ledger_module.run_deferred_close(sched)
        self.assertIsNone(ledger.deferred)
        closed = [record for kind, record in ledger.pending_logs if kind == "d_round"]
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["rpc_seq"], 1)
        self.assertTrue(closed[0]["close_deferred"])
        self.assertGreaterEqual(closed[0]["close_ms"], 0.0)
        self.assertEqual(closed[0]["price_tokens"], 3)

    def test_the_next_build_does_not_leak_into_the_settlement(self):
        sched = self._sched()
        ledger_module.note_packet(sched, self._packet(100, 1))
        ledger = sched._clear_ledger
        ledger.open.k = 16
        note_verified("a", 100, 2.5, 8)
        ledger.mark_stop()
        ledger.mark_send()
        ledger_module.note_packet(sched, self._packet(103, 2))
        # Round 2 is built before round 1 is accounted.
        note_verified("a", 103, 9.0, 8)
        ledger_module.run_deferred_close(sched)
        self.assertAlmostEqual(policy._sum_a["a"], 2.0)
        self.assertAlmostEqual(policy._sum_e["a"], 2.5)
        self.assertEqual(policy._pending["a"]["prefix"], 103)
        self.assertAlmostEqual(policy._pending["a"]["e"], 9.0)

    def test_deferred_and_receive_close_give_the_same_accounting(self):
        sync_rounds, sync_state = self._drive(deferred=False)
        late_rounds, late_state = self._drive(deferred=True)
        self.assertEqual(len(sync_rounds), 3)
        self.assertEqual(len(late_rounds), 3)
        for sync, late in zip(sync_rounds, late_rounds):
            self.assertFalse(sync.pop("close_deferred"))
            self.assertTrue(late.pop("close_deferred"))
            sync.pop("close_ms")
            late.pop("close_ms")
            self.assertEqual(sync, late)
        self.assertEqual(sync_state, late_state)
        self.assertTrue(sync_state["clock"])
        self.assertTrue(sync_state["price_ms"])

    def test_session_change_closes_at_receive(self):
        sched = self._sched()
        ledger_module.note_packet(sched, self._packet(100, 1, session="s"))
        ledger = sched._clear_ledger
        ledger.open.k = 16
        ledger.mark_stop()
        ledger.mark_send()
        ledger_module.note_packet(sched, self._packet(103, 2, session="t"))
        self.assertIsNone(ledger.deferred)
        closed = [record for kind, record in ledger.pending_logs if kind == "d_round"]
        self.assertEqual(len(closed), 1)
        self.assertFalse(closed[0]["close_deferred"])


class TestLayerDepthAndExpect(CustomTestCase):
    """One layer price for every depth, and the accepted-versus-E diagnostics."""

    def setUp(self):
        reset_policy()
        self._env = {name: os.environ.get(name) for name in ("SGLANG_CLEAR_LEDGER",)}
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"

    def tearDown(self):
        for name, value in self._env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        reset_policy()

    @staticmethod
    def _fitted_ledger():
        model = ForgettingRegressor(2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1)
        for prefix in (100.0, 200.0, 300.0, 400.0):
            model.update([1.0, prefix], 6.0)
        ledger = ClearLedger()
        ledger.layer_models[(8, "graph", 1)] = model
        return ledger

    @staticmethod
    def _sample(layer, *, last=False, path="graph", wall_us=5400):
        return {
            "layer": layer,
            "active": 1,
            "graph_bucket": 1,
            "w": 8,
            "sum_ell": 200,
            "host_us": 1000,
            "gpu_us": 4000,
            "wall_us": wall_us,
            "path": path,
            "post_reply": False,
            "last": last,
        }

    def test_last_pre_reply_layer_is_marked(self):
        ledger = ClearLedger()
        rnd = SimpleNamespace(
            layers=[
                {"t0": 1.000},
                {"t0": 1.006},
                {"t0": 1.012},
                {"t0": 1.030, "post_reply": True},
            ],
            t_stop=1.018,
            t_open=0.990,
        )
        ledger._assign_layer_walls(rnd)
        self.assertEqual([item.get("last") for item in rnd.layers[:3]], [False, False, True])
        self.assertNotIn("last", rnd.layers[3])

    def test_first_forward_is_priced_and_logged_but_not_fitted(self):
        ledger = self._fitted_ledger()
        model = ledger.layer_models[(8, "graph", 1)]
        rnd = SimpleNamespace(prefit=None, rpc_seq=1, session_id="s")
        before = model.n
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.note_online_layer"
        ) as online:
            ledger._finish_layer(rnd, self._sample(1), False)
            self.assertEqual(model.n, before)
            online.assert_not_called()
            ledger._finish_layer(rnd, self._sample(2), False)
            self.assertEqual(model.n, before + 1)
            online.assert_called_once()
        first, second = [record for kind, record in ledger.pending_logs if kind == "d_layer"]
        self.assertFalse(first["fit"])
        self.assertIsNotNone(first["pred_ms"])
        self.assertIsNotNone(first["residual"])
        self.assertTrue(second["fit"])
        for record in (first, second):
            self.assertNotIn("depth_ratio", record)
            self.assertNotIn("depth_src", record)

    def test_first_forward_stays_out_of_the_prefit_record(self):
        ledger = self._fitted_ledger()
        rnd = SimpleNamespace(prefit={"phase": "keep"}, rpc_seq=1, session_id="s")
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.prefit_record_layer"
        ) as record:
            ledger._finish_layer(rnd, self._sample(1), False)
            record.assert_not_called()
            ledger._finish_layer(rnd, self._sample(ledger_module.LAYER_FIT_MIN_INDEX), False)
            record.assert_called_once()

    def test_layer_price_is_the_same_at_every_depth(self):
        ledger = self._fitted_ledger()
        sched = SimpleNamespace(_clear_ledger=ledger, tp_rank=0)
        base = predict_layer_ms(sched, 8, 1, 200)
        self.assertIsNotNone(base)
        model = ledger.layer_models[(8, "graph", 1)]
        self.assertAlmostEqual(base, model.predict([1.0, 200.0]))
        self.assertAlmostEqual(layer_sum_ell_slope(sched, 8, 1), model.coefficients()[1])
        self.assertFalse(hasattr(ledger, "layer_depth"))
        self.assertFalse(hasattr(ledger_module, "layer_depth_ratio"))
        # Installing fits no longer has depth state to clear.
        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit

        self.assertEqual(clear_tree_fit._install_layers(sched, []), 0)

    def test_round_records_accepts_against_expected_mass(self):
        ledger = ClearLedger(active_rids=["a", "b"])
        sched = SimpleNamespace(_clear_ledger=ledger, tp_rank=0)
        _step(ledger, ["a", "b"], [100, 200], 1, 1.0)
        ledger_module.note_round_expect(sched, "a", 0.5, 4.0, 3)
        ledger_module.note_round_expect(sched, "b", 0.8, 2.0, 2)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.01)
        # "b" finished, so only "a" is compared.
        record = _step(ledger, ["a"], [104], 2, 1.08)
        self.assertEqual(record["accepted"], 3)
        self.assertAlmostEqual(record["e_pred"], 2.0)
        self.assertAlmostEqual(record["e_mass"], 4.0)
        self.assertEqual(record["e_n"], 1)
        self.assertEqual(record["tree_depth"], 3)

        ledger.mark_stop(1.1)
        ledger.mark_send(1.11)
        empty = _step(ledger, ["a"], [106], 3, 1.2)
        self.assertIsNone(empty["e_pred"])
        self.assertIsNone(empty["accepted"])

    def test_stop_decision_and_replay_use_the_one_layer_price(self):
        state = SimpleNamespace(depth=3, config=SimpleNamespace(max_depth=8), prefix=100)
        plan = policy.RoundPlan.__new__(policy.RoundPlan)
        plan._scheduler = SimpleNamespace()
        plan.width = 8
        calls = []

        def capture(*args, **kwargs):
            calls.append((args[1:], kwargs))
            return 2.0

        def slope(*args, **kwargs):
            calls.append((args[1:], kwargs))
            return 0.25

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.predict_layer_ms",
            side_effect=capture,
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ledger.layer_sum_ell_slope",
            side_effect=slope,
        ):
            self.assertAlmostEqual(plan._layer_cost(1, 100), 2.0)
            self.assertAlmostEqual(plan._kappa()(2), 0.25)
            rows = replay._freeze_layer_rows(SimpleNamespace(), [state])
        self.assertEqual(len(rows), 2)
        self.assertEqual(calls[0], ((8, 1, 100), {}))
        self.assertEqual(calls[1], ((8, 2), {}))
        # No call passes a depth.
        self.assertTrue(all(not kwargs for _args, kwargs in calls))
        self.assertFalse(hasattr(plan, "_depth_factor"))


class TestLookaheadLayerFilter(CustomTestCase):
    """A lookahead process fits only lookahead layers that finished before stop."""

    setUp = TestLayerDepthAndExpect.setUp
    tearDown = TestLayerDepthAndExpect.tearDown

    def _finish(self, *, prefit=None, **flags):
        ledger = TestLayerDepthAndExpect._fitted_ledger()
        model = ledger.layer_models[(8, "graph", 1)]
        before = model.n
        sample = TestLayerDepthAndExpect._sample(3, last=flags.pop("last", False))
        sample.update(flags)
        rnd = SimpleNamespace(prefit=prefit, rpc_seq=1, session_id="s")
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.note_online_layer"
        ), patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.prefit_record_layer"
        ) as record:
            ledger._finish_layer(rnd, sample, False)
        logged = [item for kind, item in ledger.pending_logs if kind == "d_layer"][-1]
        return model.n - before, logged, record, ledger

    def test_ordinary_layer_in_a_lookahead_process_is_logged_only(self):
        grew, logged, _record, ledger = self._finish(lookahead_mode=True, lookahead=False)
        self.assertEqual(grew, 0)
        self.assertFalse(logged["fit"])
        self.assertTrue(logged["lookahead_mode"])
        self.assertFalse(logged["lookahead"])
        self.assertIsNotNone(logged["pred_ms"])

    def test_last_lookahead_layer_is_not_a_full_layer(self):
        grew, logged, _record, _ledger = self._finish(
            lookahead_mode=True, lookahead=True, last=True
        )
        self.assertEqual(grew, 0)
        self.assertFalse(logged["fit"])

    def test_middle_lookahead_layer_and_ordinary_process_still_fit(self):
        for flags in (
            dict(lookahead_mode=True, lookahead=True),
            dict(lookahead_mode=False, lookahead=False),
            dict(),
        ):
            with self.subTest(**flags):
                grew, logged, _record, _ledger = self._finish(**flags)
                self.assertEqual(grew, 1)
                self.assertTrue(logged["fit"])

    def test_prefit_follows_the_same_rule(self):
        prefit = {"phase": "keep"}
        _grew, logged, record, _ledger = self._finish(
            prefit=prefit, lookahead_mode=True, lookahead=False
        )
        record.assert_not_called()
        self.assertFalse(logged["fit"])
        _grew, logged, record, _ledger = self._finish(
            prefit=prefit, lookahead_mode=True, lookahead=True
        )
        record.assert_called_once()
        self.assertTrue(logged["fit"])


class TestLayerSlopePrior(CustomTestCase):
    """The prefit prefix slope stays as a prior that FORGET does not erase."""

    _A = 7.6
    _B = 0.000236

    def setUp(self):
        self._saved = os.environ.pop("SGLANG_CLEAR_LAYER_SLOPE_PRIOR", None)

    def tearDown(self):
        os.environ.pop("SGLANG_CLEAR_LAYER_SLOPE_PRIOR", None)
        if self._saved is not None:
            os.environ["SGLANG_CLEAR_LAYER_SLOPE_PRIOR"] = self._saved

    def _line(self, prefix):
        return self._A + self._B * float(prefix)

    def _prefit(self):
        model = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        for prefix in range(200, 10001, 200):
            model.update([1.0, float(prefix)], self._line(prefix))
        return model

    def test_slope_survives_a_narrow_shifted_online_stream(self):
        with_prior = self._prefit()
        without = self._prefit()
        self.assertEqual(attach_layer_slope_priors({(4, "graph", 4): with_prior}), 1)
        self.assertIsNone(without.slope_prior)
        prior_slope = with_prior.slope_prior[1]
        self.assertAlmostEqual(prior_slope, self._B, delta=self._B * 0.01)
        for step in range(5000):
            prefix = 900.0 if step % 2 == 0 else 903.0
            target = 1.1 * self._line(prefix)
            with_prior.update([1.0, prefix], target)
            without.update([1.0, prefix], target)
        self.assertEqual(with_prior.slope_prior[1], prior_slope)
        kept = with_prior.coefficients()[1]
        drifted = without.coefficients()[1]
        self.assertLess(abs(kept - prior_slope) / prior_slope, 0.02)
        self.assertGreater(abs(drifted - prior_slope) / prior_slope, 0.2)
        online = 1.1 * self._line(900.0)
        self.assertLess(abs(with_prior.predict([1.0, 900.0]) / online - 1.0), 0.01)
        far = 1.1 * self._line(9200.0)
        self.assertLess(
            abs(with_prior.predict([1.0, 9200.0]) - far),
            abs(without.predict([1.0, 9200.0]) - far),
        )

    def test_attach_does_not_move_the_solution_and_is_idempotent(self):
        model = self._prefit()
        before = list(model.coefficients())
        xty = list(model.xty)
        self.assertEqual(attach_layer_slope_priors({"cell": model}), 1)
        self.assertIsNone(model._coef)
        after = model.coefficients()
        for old, new in zip(before, after):
            self.assertAlmostEqual(old, new, delta=abs(old) * 1e-9 + 1e-12)
        self.assertEqual(model.xty, xty)
        prior = model.slope_prior
        self.assertEqual(attach_layer_slope_priors({"cell": model}), 1)
        self.assertEqual(model.slope_prior, prior)
        model.update([1.0, 5000.0], 9.0)
        self.assertEqual(model.slope_prior, prior)

    def test_degenerate_cells_get_no_prior(self):
        flat = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        for target in (5.8, 6.2, 5.7, 6.3):
            flat.update([1.0, 900.0], target)
        short = ForgettingRegressor(
            2, LAYER_MIN_SAMPLES, ridge=LAYER_RIDGE, span_feature=1
        )
        short.update([1.0, 100.0], 1.0)
        short.update([1.0, 900.0], 2.0)
        spread = self._prefit()
        count = attach_layer_slope_priors({"flat": flat, "short": short, "ok": spread})
        self.assertEqual(count, 1)
        self.assertIsNone(flat.slope_prior)
        self.assertIsNone(short.slope_prior)
        self.assertIsNotNone(spread.slope_prior)

    def test_switch_off_keeps_the_old_fit(self):
        os.environ["SGLANG_CLEAR_LAYER_SLOPE_PRIOR"] = "0"
        model = self._prefit()
        self.assertEqual(attach_layer_slope_priors({"cell": model}), 0)
        self.assertIsNone(model.slope_prior)
        reference = self._prefit()
        for prefix in (900.0, 903.0) * 50:
            model.update([1.0, prefix], 1.1 * self._line(prefix))
            reference.update([1.0, prefix], 1.1 * self._line(prefix))
        self.assertEqual(model.coefficients(), reference.coefficients())


class TestSeedEstimate(CustomTestCase):
    """Clean rounds feed a per-batch seed EMA for the width pair."""

    def setUp(self):
        reset_policy()

    def tearDown(self):
        reset_policy()

    def test_kept_rounds_update_and_reset_clears(self):
        ledger = ClearLedger()
        rnd = SimpleNamespace(b=2)
        self.assertIsNone(seed_estimate(2))
        ledger._note_price(rnd, [], [], 3.0, 70.0, True, seed_ms=5.0)
        self.assertAlmostEqual(seed_estimate(2), 5.0)
        ledger._note_price(rnd, [], [], 3.0, 70.0, False, seed_ms=50.0)
        self.assertAlmostEqual(seed_estimate(2), 5.0)
        ledger._note_price(rnd, [], [], 3.0, 70.0, True, seed_ms=None)
        self.assertAlmostEqual(seed_estimate(2), 5.0)
        ledger._note_price(rnd, [], [], 3.0, 70.0, True, seed_ms=7.0)
        self.assertAlmostEqual(seed_estimate(2), 6.0)
        self.assertIsNone(seed_estimate(1))
        reset_policy(keep_fits=True)
        self.assertIsNone(seed_estimate(2))


class _NoteDecider:
    """Stops at once and cuts to a fixed K; records what ``note`` received."""

    use_tau = False
    defer_finish = False
    _frozen_k = None

    def __init__(self, keep):
        self.keep = int(keep)
        self.got = None

    def should_grow(self, state):
        return False

    def verify_k(self, state):
        return self.keep

    def note(self, state, keep, verify=None):
        self.got = (int(keep), verify)


class TestAcceptPathDiagnostics(unittest.TestCase):
    """``d_round`` ranks of the accepted path, per-request depth and mass."""

    def setUp(self):
        reset_policy()
        self.addCleanup(reset_policy)
        env = patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SGLANG_CLEAR_LOCK_K", None)

    @staticmethod
    def _tree(rid="a"):
        # W=2, depth 3. Flat scores 0.6 0.3 | 0.5 0.3 | 0.3 0.2 with three
        # ties at 0.3: verify order is 0, 2, 1, 3, 4, 5 (depth, then column).
        state = ClearTreeState.create(ClearTreeConfig(width=2, tau=0.0, max_depth=4))
        state.weight[:3] = torch.tensor([[0.6, 0.3], [0.5, 0.3], [0.3, 0.2]])
        state.tokens[:3] = torch.tensor([[10, 11], [20, 21], [30, 31]])
        state.parents[:3] = torch.tensor([[0, 0], [0, 0], [0, 1]])
        state.depth = 3
        state.rid = rid
        state.prefix = 100
        return state

    @staticmethod
    def _shallow_tree(rid="a"):
        # The review case: W=2, depth 2. a=0.6 b=0.3 | a->c=0.5 a->d=0.1.
        state = ClearTreeState.create(ClearTreeConfig(width=2, tau=0.0, max_depth=4))
        state.weight[:2] = torch.tensor([[0.6, 0.3], [0.5, 0.1]])
        state.tokens[:2] = torch.tensor([[10, 11], [20, 21]])
        state.parents[:2] = torch.tensor([[0, 0], [0, 0]])
        state.depth = 2
        state.rid = rid
        state.prefix = 100
        return state

    @staticmethod
    def _plan(sched, **attrs):
        plan = RoundPlan.__new__(RoundPlan)
        plan._scheduler = sched
        plan.top1_ema = None
        plan._gain_obs = {}
        plan._score_cache = {}
        plan._all = []
        plan.width = 2
        plan.cover_k = 64
        plan.theta_value = 0.05
        plan.use_tau = False
        plan.locked_k = None
        plan.prefit = None
        plan.fixed_depth = None
        plan.fallback = False
        plan.k_probe = False
        plan._verify_quotes = {4: 38.0, 8: 40.0, 16: 45.0, 32: None}
        for name, value in attrs.items():
            setattr(plan, name, value)
        return plan

    def _noted_round(self, rids=("a",), keep=5, tree=None, **attrs):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import finish

        tree = self._tree if tree is None else tree
        ledger = ClearLedger(active_rids=list(rids))
        sched = SimpleNamespace(
            _clear_ledger=ledger,
            tp_rank=0,
            _clear_target_prefix={rid: 100 for rid in rids},
        )
        _step(ledger, list(rids), [100] * len(rids), 1, 1.0)
        plan = self._plan(sched, **attrs)
        for rid in rids:
            state = tree(rid)
            verify = finish(state, keep)
            plan.note(state, keep, verify=verify)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.01)
        return ledger, plan

    @staticmethod
    def _close(ledger, grown, tail, **kwargs):
        return ledger.on_packet(
            "step", ["a"], "sess", 2, [100 + grown], 8, now=1.08,
            next_tails=None if tail is None else {"a": tail}, **kwargs,
        )

    def test_ranks_follow_the_verify_window_order(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import finish

        state = self._tree()
        verify = finish(state, 5)
        scores = [float(x) for x in state.weight[:3].reshape(-1).tolist()]
        ranks = ledger_module._node_ranks(scores, 2)
        self.assertEqual([ranks[i] for i in range(6)], [1, 3, 2, 4, 5, 6])
        window = {
            int(d) * 2 + int(c)
            for d, c, p in zip(
                verify.depths.tolist(), verify.cols.tolist(), verify.parents.tolist()
            )
            if p != -2
        }
        self.assertEqual(window, {i for i, rank in ranks.items() if rank <= 5})
        # ``finish`` keeps its host copy of the whole tree.
        self.assertEqual(state.host_tree[0], [[10, 11], [20, 21], [30, 31]])

    def test_round_records_accepted_path_ranks_and_mass_per_tier(self):
        ledger, _ = self._noted_round()
        # Committed 10 -> 20 -> 30 plus the bonus 99: three accepts.
        record = self._close(ledger, 4, [7, 10, 20, 30, 99])
        self.assertEqual(record["accepted"], 3)
        row = record["e_rid"]["a"]
        self.assertEqual(row["depth"], 3)
        self.assertEqual(row["accepted"], 3)
        self.assertEqual(row["ranks"], [1, 2, 5])
        self.assertTrue(row["path_ok"])
        # The path reached the last layer: there is no next node.
        self.assertIsNone(row["next_rank"])
        self.assertIsNone(row["next_rank_short"])
        mass = row["mass_k"]
        self.assertAlmostEqual(mass["2"], 1.1, places=5)
        self.assertAlmostEqual(mass["4"], 1.7, places=5)
        self.assertAlmostEqual(mass["8"], 2.2, places=5)
        # Value round: quotes already on the table, up to the actual cover
        # (6 nodes -> tier 8). The unpriced tier 32 is not filled in.
        self.assertEqual(record["k_mode"], "value")
        self.assertEqual(record["k_cover"], 8)
        self.assertEqual(record["verify_quotes"], {"4": 38.0, "8": 40.0})
        self.assertAlmostEqual(record["theta"], 0.05)

    def test_c_key_is_logged_only_when_a_bin_was_read(self):
        # The tree's six path scores sum to 2.2, all inside the top 64.
        cases = (
            ({}, 2.2),
            ({"SGLANG_CLEAR_ACCEPT_BIN_WIDTH": "0"}, None),
            ({"SGLANG_CLEAR_ACCEPT_PER_REQUEST": "1"}, None),
        )
        for extra, want in cases:
            with self.subTest(extra=extra):
                reset_policy()
                os.environ.pop("SGLANG_CLEAR_ACCEPT_BIN_WIDTH", None)
                os.environ.pop("SGLANG_CLEAR_ACCEPT_PER_REQUEST", None)
                os.environ.update(extra)
                ledger, _ = self._noted_round()
                row = self._close(ledger, 4, [7, 10, 20, 30, 99])["e_rid"]["a"]
                if want is None:
                    self.assertIsNone(row["c_key"])
                else:
                    self.assertAlmostEqual(row["c_key"], want, places=5)

    def test_window_mass_per_depth_and_layer_gains(self):
        # keep=5 keeps flats 0..4: depth 1 holds 0.6+0.3, depth 2 0.5+0.3,
        # depth 3 only 0.3. The per-depth sums add up to the K=5 mass.
        ledger, _ = self._noted_round()
        row = self._close(ledger, 4, [7, 10, 20, 30, 99])["e_rid"]["a"]
        for got, want in zip(row["mass_d"], [0.9, 0.8, 0.3]):
            self.assertAlmostEqual(got, want, places=5)
        self.assertEqual(len(row["mass_d"]), row["depth"])
        self.assertAlmostEqual(sum(row["mass_d"]), 2.0, places=5)
        # No accepts or gain observations yet: c = 1 and gain_ratio = 1.
        self.assertAlmostEqual(row["c"], 1.0)
        # Next layer at K=5: theta_5 = 0.3, newest layer 0.3 0.2 -> 0.
        self.assertAlmostEqual(row["gain_next"], 0.0, places=6)
        # Last layer: the depth-2 tree has only 4 nodes, so theta_5 = 0 and
        # its newest layer 0.5 0.3 is the whole bound.
        self.assertAlmostEqual(row["gain_last"], 0.8, places=5)
        self.assertEqual(row["depth_cap"], 3)

    def test_layer_gains_use_c_and_the_gain_ratio(self):
        observe_accept("a", 1.0, 4.0)
        policy._observe_gain(10.0, 4.0, 1.0)
        c = accept_ratio("a")
        scale = policy.gain_ratio()
        self.assertAlmostEqual(c, 4.0 / 7.0)
        self.assertAlmostEqual(scale, 7.0 / 13.0)
        # K=2 on a=0.6 b=0.3 | c=0.5 d=0.1. Next layer: theta_2 = 0.5, newest
        # layer 0.5 0.1 -> 0. Last layer: theta_2 = 0.3 on the depth-1 tree,
        # newest layer 0.6 0.3 -> 0.3.
        ledger, _ = self._noted_round(keep=2, tree=self._shallow_tree)
        row = self._close(ledger, 1, [11])["e_rid"]["a"]
        self.assertAlmostEqual(row["c"], c)
        self.assertAlmostEqual(row["gain_last"], 0.3 * c * scale, places=6)
        self.assertAlmostEqual(row["gain_next"], 0.0, places=6)
        for got, want in zip(row["mass_d"], [0.6, 0.5]):
            self.assertAlmostEqual(got, want, places=5)

    def test_depth_one_tree_has_no_last_layer_gain(self):
        def seed_only(rid="a"):
            state = ClearTreeState.create(
                ClearTreeConfig(width=2, tau=0.0, max_depth=4)
            )
            state.weight[:1] = torch.tensor([[0.6, 0.3]])
            state.tokens[:1] = torch.tensor([[10, 11]])
            state.parents[:1] = torch.tensor([[0, 0]])
            state.depth = 1
            state.rid = rid
            state.prefix = 100
            return state

        ledger, _ = self._noted_round(keep=2, tree=seed_only)
        row = self._close(ledger, 2, [10, 99])["e_rid"]["a"]
        self.assertEqual(row["depth"], 1)
        self.assertIsNone(row["gain_last"])
        # theta_2 = 0.3 and the newest layer is the seed layer: 0.3 + 0.
        self.assertAlmostEqual(row["gain_next"], 0.3, places=6)
        for got, want in zip(row["mass_d"], [0.9]):
            self.assertAlmostEqual(got, want, places=5)

    def test_layer_gain_helpers_decline_missing_inputs(self):
        detail = {"width": 2, "depth": 2, "scores": [0.6, 0.3, 0.5, 0.1]}
        empty = {"gain_last": None, "gain_next": None}
        self.assertEqual(ledger_module._layer_gains(detail, 1.0), empty)
        with_keep = dict(detail, keep=2, gain_ratio=1.0)
        self.assertEqual(ledger_module._layer_gains(with_keep, None), empty)
        short = dict(with_keep, scores=[0.6, 0.3])
        self.assertEqual(ledger_module._layer_gains(short, 1.0), empty)
        self.assertIsNone(ledger_module._window_mass_by_depth(detail))

    def test_diagnostics_do_not_fill_the_quote_table(self):
        ledger, plan = self._noted_round()
        self._close(ledger, 4, [10, 20, 30, 99])
        self.assertEqual(plan._verify_quotes, {4: 38.0, 8: 40.0, 16: 45.0, 32: None})

    def test_dropping_a_layer_can_admit_a_shallow_node(self):
        # K=2 keeps {a, c}. The Target's token is b (rank 3): nothing is
        # accepted, but without the last layer b ranks 2 and enters the window.
        ledger, _ = self._noted_round(keep=2, tree=self._shallow_tree)
        record = self._close(ledger, 1, [11])
        row = record["e_rid"]["a"]
        self.assertEqual(row["accepted"], 0)
        self.assertEqual(row["ranks"], [])
        self.assertEqual(row["next_rank"], 3)
        self.assertEqual(row["next_rank_short"], 2)

    def test_next_node_on_the_last_layer_has_no_short_rank(self):
        # K=1 keeps {a}. The Target goes a -> d (rank 4, last layer).
        ledger, _ = self._noted_round(keep=1, tree=self._shallow_tree)
        record = self._close(ledger, 2, [10, 21])
        row = record["e_rid"]["a"]
        self.assertEqual(row["ranks"], [1])
        self.assertEqual(row["next_rank"], 4)
        self.assertIsNone(row["next_rank_short"])

    def test_unmatched_or_short_tail_keeps_depth_and_accepts(self):
        ledger, _ = self._noted_round()
        row = self._close(ledger, 4, [10, 77, 30, 99])["e_rid"]["a"]
        self.assertIsNone(row["ranks"])
        self.assertFalse(row["path_ok"])
        self.assertIsNone(row["next_rank"])
        self.assertEqual((row["depth"], row["accepted"]), (3, 3))

    # Window slots for keep=5 are flats 0, 1, 2, 3, 4 with ranks 1, 3, 2, 4, 5:
    # j0=10 (depth 0), j1=11 (depth 0), j2=20 and j3=21 under j0, j4=30 under j2.
    @staticmethod
    def _rpd_verify(k, masks, fallback=False):
        return {
            "rpc_seq": 1,
            "fallback": fallback,
            "b": 1,
            "k": k,
            "bucket": None,
            "rpd": masks,
        }

    def test_rpd_accepts_follow_ranks(self):
        ledger, _ = self._noted_round()
        # The Target batch K (8) is above this request's own K (5): another
        # row was longer and this one was padded. The window is not the whole
        # 6-node tree, so tiers past 5 stay unknown.
        record = self._close(
            ledger, 4, [7, 10, 20, 30, 99], verify=self._rpd_verify(8, {"a": "1f"})
        )
        row = record["e_rid"]["a"]
        self.assertEqual(record["rpd_masks"], 1)
        self.assertEqual(row["rpd_valid"], 5)
        self.assertTrue(row["rpd_ok"])
        # Rank <= 2 keeps j0 and j2; rank <= 4 adds two depth-0/1 nodes; the
        # depth-2 node is rank 5. Tiers past the 5-node window are unknown.
        self.assertEqual(
            row["accept_k"],
            {"2": 2, "4": 2, "8": None, "16": None, "32": None, "64": None},
        )

    def test_rpd_accepts_need_every_ancestor(self):
        # j2 is not acceptable: j4 below it is unreachable, j3 still counts.
        ledger, _ = self._noted_round()
        record = self._close(
            ledger, 3, None, verify=self._rpd_verify(5, {"a": format(0b11011, "x")})
        )
        row = record["e_rid"]["a"]
        self.assertEqual(row["accept_k"]["2"], 1)
        self.assertEqual(row["accept_k"]["4"], 2)
        self.assertEqual(row["rpd_valid"], 4)
        self.assertTrue(row["rpd_ok"])

    def test_rpd_whole_tree_window_fills_larger_tiers(self):
        # keep=8 over a 6-node tree: the window is the whole tree.
        ledger, _ = self._noted_round(keep=8)
        record = self._close(
            ledger, 4, None, verify=self._rpd_verify(8, {"a": "3f"})
        )
        row = record["e_rid"]["a"]
        self.assertEqual(
            row["accept_k"], {"2": 2, "4": 2, "8": 3, "16": 3, "32": 3, "64": 3}
        )

    def test_rpd_tree_of_exactly_k_nodes_is_whole(self):
        # keep=6 over the 6-node tree: no padding, but the window is the
        # whole tree, so larger tiers are exact too.
        ledger, _ = self._noted_round(keep=6)
        record = self._close(
            ledger, 4, None, verify=self._rpd_verify(6, {"a": "3f"})
        )
        row = record["e_rid"]["a"]
        self.assertEqual(
            row["accept_k"], {"2": 2, "4": 2, "8": 3, "16": 3, "32": 3, "64": 3}
        )

    def test_rpd_greedy_mask_matches_rank_count(self):
        # Only the greedy path 10 -> 20 -> 30 (j0, j2, j4) is acceptable, as
        # at tau 0. A(K') is then the number of accepted ranks <= K'.
        ledger, _ = self._noted_round()
        record = self._close(
            ledger,
            4,
            [7, 10, 20, 30, 99],
            verify=self._rpd_verify(5, {"a": format(0b10101, "x")}),
        )
        row = record["e_rid"]["a"]
        self.assertEqual(row["ranks"], [1, 2, 5])
        for tier in (2, 4):
            self.assertEqual(
                row["accept_k"][str(tier)],
                sum(1 for rank in row["ranks"] if rank <= tier),
            )
        self.assertTrue(row["rpd_ok"])

    def test_rpd_mismatch_and_missing_masks(self):
        ledger, _ = self._noted_round()
        # Every node acceptable, but only one token was committed.
        record = self._close(
            ledger, 2, None, verify=self._rpd_verify(5, {"a": "1f"})
        )
        self.assertFalse(record["e_rid"]["a"]["rpd_ok"])
        # A mask whose window cannot be priced is not counted as used.
        ledger, _ = self._noted_round()
        with patch.object(ledger_module, "_rpd_accepts", return_value=None):
            record = self._close(
                ledger, 4, None, verify=self._rpd_verify(5, {"a": "1f"})
            )
        self.assertEqual(record["rpd_masks"], 0)
        self.assertIsNone(record["e_rid"]["a"]["accept_k"])
        self.assertFalse(record["e_rid"]["a"]["rpd_ok"])
        # A failure inside it keeps the row's other diagnostics.
        ledger, _ = self._noted_round()
        with patch.object(ledger_module, "_rpd_accepts", side_effect=KeyError("tokens")):
            record = self._close(
                ledger, 4, [7, 10, 20, 30, 99], verify=self._rpd_verify(5, {"a": "1f"})
            )
        row = record["e_rid"]["a"]
        self.assertEqual(row["ranks"], [1, 2, 5])
        self.assertIn("mass_k", row)
        self.assertIsNone(row["accept_k"])
        self.assertFalse(row["rpd_ok"])
        self.assertEqual(record["rpd_masks"], 0)
        ledger, _ = self._noted_round()
        record = self._close(ledger, 4, [7, 10, 20, 30, 99])
        self.assertIsNone(record["rpd_masks"])
        self.assertNotIn("accept_k", record["e_rid"]["a"])
        self.assertNotIn(
            "rpd",
            ledger_module._valid_verify_report(
                {"rpc_seq": 1, "fallback": True, "rpd": {"a": "1"}}
            ),
        )
        self.assertNotIn(
            "rpd",
            ledger_module._valid_verify_report(self._rpd_verify(5, {"a": "zz"})),
        )

        ledger, _ = self._noted_round()
        self.assertIsNone(self._close(ledger, 4, None)["e_rid"]["a"]["ranks"])

    def test_fixed_k_rounds_log_no_quotes(self):
        for attrs, mode in (
            ({"use_tau": True, "locked_k": 8}, "tau"),
            ({"use_tau": True, "locked_k": 8, "k_probe": True}, "probe"),
            ({"locked_k": 8, "fallback": True}, "fallback"),
            ({"locked_k": 8, "prefit": {"phase": "keep"}}, "prefit"),
        ):
            with self.subTest(mode=mode):
                ledger, _ = self._noted_round(**attrs)
                record = self._close(ledger, 4, [10, 20, 30, 99])
                self.assertEqual(record["k_mode"], mode)
                self.assertIsNone(record["verify_quotes"])
                self.assertIsNone(record["k_cover"])
                self.assertEqual(record["e_rid"]["a"]["ranks"], [1, 2, 5])
        with patch.dict(os.environ, {"SGLANG_CLEAR_LOCK_K": "8"}):
            ledger, _ = self._noted_round(use_tau=True, locked_k=8)
            self.assertEqual(self._close(ledger, 4, None)["k_mode"], "locked")

    def test_ledger_off_builds_no_detail(self):
        os.environ.pop("SGLANG_CLEAR_LEDGER", None)
        ledger, _ = self._noted_round()
        record = self._close(ledger, 4, [10, 20, 30, 99])
        self.assertEqual(record["accepted"], 3)
        self.assertIsNone(record["e_rid"])
        self.assertIsNone(record["k_mode"])
        self.assertIsNone(record["verify_quotes"])

    def test_departed_request_and_unnoted_round(self):
        ledger, _ = self._noted_round(rids=("a", "b"))
        record = self._close(ledger, 2, [10, 99])
        self.assertEqual(set(record["e_rid"]), {"a"})
        self.assertEqual(record["e_rid"]["a"]["ranks"], [1])
        ledger.mark_stop(1.1)
        ledger.mark_send(1.11)
        empty = _step(ledger, ["a"], [104], 3, 1.2)
        self.assertIsNone(empty["e_rid"])
        self.assertIsNone(empty["k_mode"])
        self.assertIsNone(empty["verify_quotes"])
        self.assertIsNone(empty["theta"])

    def test_deferred_close_matches_the_receive_close(self):
        tail = [10, 20, 30, 99]
        sync = self._close(self._noted_round()[0], 4, tail)
        # The synchronous close updates the shared accept statistics.
        reset_policy()
        ledger, _ = self._noted_round()
        self.assertIsNone(self._close(ledger, 4, tail, defer=True))
        deferred = ledger.run_deferred()
        self.assertEqual(deferred["e_rid"], sync["e_rid"])
        self.assertEqual(sync["e_rid"]["a"]["c"], 1.0)
        self.assertEqual(deferred["verify_quotes"], sync["verify_quotes"])
        self.assertEqual(deferred["k_mode"], sync["k_mode"])

    def test_commit_tail_reads_delta_or_snapshot(self):
        tail = ledger_module._commit_tail
        self.assertEqual(
            tail(SimpleNamespace(commit_mode="delta", delta_ids=[1, 2, 3])), [1, 2, 3]
        )
        long = SimpleNamespace(commit_mode="snapshot", committed_ids=list(range(100)))
        self.assertEqual(tail(long), list(range(100))[-ledger_module.COMMIT_TAIL :])
        as_tuple = SimpleNamespace(commit_mode="snapshot", committed_ids=tuple(range(70)))
        self.assertEqual(tail(as_tuple), list(range(70))[-ledger_module.COMMIT_TAIL :])
        self.assertEqual(tail(SimpleNamespace(commit_mode="delta", delta_ids=[])), [])
        self.assertIsNone(tail(SimpleNamespace(commit_mode="delta", delta_ids=None)))
        self.assertIsNone(tail(SimpleNamespace(commit_mode=None)))

    def test_step_after_layer_hands_the_window_to_note(self):
        state = self._tree()
        decider = _NoteDecider(5)
        state.decider = decider
        step = step_after_layer(state)
        self.assertTrue(step.is_final)
        keep, verify = decider.got
        self.assertEqual(keep, 5)
        self.assertIs(verify, step.verify)

    # On the wire the Target sends STEP r+1 from inside verify, before it
    # stores the report of round r, so that report reaches the Draft on
    # STEP r+2: one close after round r.
    def _late_packet(self, ledger, verify, defer=False):
        ledger.mark_stop(1.1)
        ledger.mark_send(1.11)
        return ledger.on_packet(
            "step", ["a"], "sess", 3, [108], 8, now=1.2, verify=verify, defer=defer
        )

    @staticmethod
    def _late_logs(ledger):
        return [record for kind, record in ledger.pending_logs if kind == "d_rpd"]

    def test_late_rpd_masks_are_priced_on_the_next_close(self):
        tail = [7, 10, 20, 30, 99]
        fresh, _ = self._noted_round()
        inline = self._close(fresh, 4, tail, verify=self._rpd_verify(8, {"a": "1f"}))
        # A report matched at close stays on d_round and is not kept for later.
        self.assertEqual(inline["rpd_masks"], 1)
        self.assertEqual(fresh._pending_rpd, {})
        self.assertEqual(self._late_logs(fresh), [])

        ledger, _ = self._noted_round()
        first = self._close(ledger, 4, tail)
        self.assertIsNone(first["rpd_masks"])
        self.assertNotIn("accept_k", first["e_rid"]["a"])
        self.assertEqual(list(ledger._pending_rpd), [("sess", 1)])

        second = self._late_packet(ledger, self._rpd_verify(8, {"a": "1f"}))
        self.assertIsNone(second["rpd_masks"])
        [late] = self._late_logs(ledger)
        self.assertEqual((late["session_id"], late["rpc_seq"]), ("sess", 1))
        self.assertEqual(late["b"], 1)
        self.assertEqual(late["excluded"], first["excluded"])
        self.assertEqual(late["e_pred"], first["e_pred"])
        self.assertEqual(late["e_mass"], first["e_mass"])
        self.assertEqual(late["rpd_masks"], 1)
        row = late["e_rid"]["a"]
        want = inline["e_rid"]["a"]
        for key in ("depth", "accepted", "mass_k", "accept_k", "rpd_valid", "rpd_ok"):
            self.assertEqual(row[key], want[key], key)
        self.assertEqual(
            row["accept_k"],
            {"2": 2, "4": 2, "8": None, "16": None, "32": None, "64": None},
        )
        # Settled once; the next round had no tree, so nothing else waits.
        self.assertEqual(ledger._pending_rpd, {})

    def test_late_rpd_record_carries_tau(self):
        tail = [7, 10, 20, 30, 99]
        for tau in (None, 0.4):
            with self.subTest(tau=tau):
                ledger, _ = self._noted_round()
                self.assertIsNone(ledger.rpd_tau)
                ledger.rpd_tau = tau
                self._close(ledger, 4, tail)
                # A tau change after the close does not rewrite the round.
                ledger.rpd_tau = 0.9
                self._late_packet(ledger, self._rpd_verify(8, {"a": "1f"}))
                [late] = self._late_logs(ledger)
                self.assertIn("tau", late)
                self.assertEqual(late["tau"], tau)

    def test_late_rpd_masks_with_deferred_close(self):
        ledger, _ = self._noted_round()
        self.assertIsNone(self._close(ledger, 4, [7, 10, 20, 30, 99], defer=True))
        self.assertIsNone(
            self._late_packet(ledger, self._rpd_verify(8, {"a": "1f"}), defer=True)
        )
        # Round 1 closed first and is waiting; round 2's close brings its masks.
        self.assertEqual(list(ledger._pending_rpd), [("sess", 1)])
        self.assertEqual(self._late_logs(ledger), [])
        ledger.run_deferred()
        [late] = self._late_logs(ledger)
        self.assertEqual(late["rpc_seq"], 1)
        self.assertTrue(late["e_rid"]["a"]["rpd_ok"])
        self.assertEqual(late["e_rid"]["a"]["accept_k"]["4"], 2)

    def test_late_report_without_masks_or_for_another_round(self):
        ledger, _ = self._noted_round()
        self._close(ledger, 4, [7, 10, 20, 30, 99])
        greedy = {"rpc_seq": 1, "fallback": False, "b": 1, "k": 8, "bucket": None}
        self._late_packet(ledger, greedy)
        self.assertEqual(self._late_logs(ledger), [])
        self.assertIn(("sess", 1), ledger._pending_rpd)

        ledger, _ = self._noted_round()
        self._close(ledger, 4, [7, 10, 20, 30, 99])
        other = dict(self._rpd_verify(8, {"a": "1f"}), rpc_seq=7)
        self._late_packet(ledger, other)
        self.assertEqual(self._late_logs(ledger), [])
        self.assertIn(("sess", 1), ledger._pending_rpd)

        # Masks for other requests only: the round is settled with no rows.
        ledger, _ = self._noted_round()
        self._close(ledger, 4, [7, 10, 20, 30, 99])
        self._late_packet(ledger, self._rpd_verify(8, {"z": "1f"}))
        [late] = self._late_logs(ledger)
        self.assertEqual(late["rpd_masks"], 0)
        self.assertIsNone(late["e_rid"])
        self.assertEqual(ledger._pending_rpd, {})

    def test_late_rpd_bad_window_never_raises(self):
        ledger, _ = self._noted_round()
        self._close(ledger, 4, [7, 10, 20, 30, 99])
        with patch.object(ledger_module, "_rpd_accepts", side_effect=KeyError("tokens")):
            self._late_packet(ledger, self._rpd_verify(8, {"a": "1f"}))
        [late] = self._late_logs(ledger)
        self.assertEqual(late["rpd_masks"], 0)
        row = late["e_rid"]["a"]
        self.assertIsNone(row["accept_k"])
        self.assertFalse(row["rpd_ok"])
        self.assertEqual((row["depth"], row["accepted"]), (3, 3))

        ledger, _ = self._noted_round()
        self._close(ledger, 4, [7, 10, 20, 30, 99])
        with patch.object(
            ledger_module, "_mask_fields", side_effect=RuntimeError("boom")
        ), self.assertLogs(ledger_module.logger, level="WARNING"):
            record = self._late_packet(ledger, self._rpd_verify(8, {"a": "1f"}))
        self.assertIsNotNone(record)
        self.assertEqual(self._late_logs(ledger), [])
        self.assertEqual(ledger._pending_rpd, {})

    def test_late_rpd_rounds_are_bounded_and_per_session(self):
        ledger = ClearLedger()
        limit = ledger_module.LATE_RPD_ROUNDS
        for rpc in range(limit + 2):
            rnd = SimpleNamespace(session_id="sess", rpc_seq=rpc, b=1, k=8, w=2)
            ledger._stash_rpd(rnd, {"a": None}, False, {})
        self.assertEqual(
            list(ledger._pending_rpd), [("sess", rpc) for rpc in range(2, limit + 2)]
        )
        ledger._stash_rpd(
            SimpleNamespace(session_id="old", rpc_seq=1, b=1, k=8, w=2),
            {"a": None},
            False,
            {},
        )
        ledger._drop_other_sessions("sess")
        self.assertNotIn(("old", 1), ledger._pending_rpd)
        self.assertEqual(len(ledger._pending_rpd), limit - 1)
        ledger._clear_pending()
        self.assertEqual(ledger._pending_rpd, {})

    def test_accept_curve_reads_late_rpd_records(self):
        import importlib.util
        import json
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[4]
        spec = importlib.util.spec_from_file_location(
            "clear_rpd_accept_curve", root / "test/manual/clear_rpd_accept_curve.py"
        )
        curve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(curve)

        ledger, _ = self._noted_round()
        first = self._close(ledger, 4, [7, 10, 20, 30, 99])
        self._late_packet(ledger, self._rpd_verify(8, {"a": "1f"}))
        [late] = self._late_logs(ledger)
        # This test is about reading d_rpd, not about the exclusion rules.
        first = dict(first, excluded=False)
        late = dict(late, excluded=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.log"
            path.write_text(
                "[x] [CLEAR ledger d_round] " + json.dumps(first) + "\n"
                "[x] [CLEAR ledger d_rpd] " + json.dumps(late) + "\n"
            )
            rounds, _served, stats = curve.collect([str(path)])
        self.assertEqual(
            (stats["rounds"], stats["late"], stats["no_masks"], stats["rids"]),
            (1, 1, 1, 1),
        )
        [[row]] = rounds["1"]
        mass = late["e_rid"]["a"]["mass_k"]
        self.assertEqual(row, {2: (2.0, mass["2"]), 4: (2.0, mass["4"])})


class TestOnlineLayerSpikeClip(CustomTestCase):
    """A ready layer cell takes at most LAYER_SPIKE_RATIO times its own fit."""

    _KEY = (8, "graph", 1)

    def setUp(self):
        reset_policy()
        self._saved = os.environ.pop("SGLANG_CLEAR_LAYER_SPIKE_CLIP", None)

    def tearDown(self):
        os.environ.pop("SGLANG_CLEAR_LAYER_SPIKE_CLIP", None)
        if self._saved is not None:
            os.environ["SGLANG_CLEAR_LAYER_SPIKE_CLIP"] = self._saved

    @staticmethod
    def _ready_cell(level=4.0, n=20):
        model = _new_layer_model()
        for _ in range(n):
            model.update([1.0, 16.0], level)
        return model

    def _close_one_layer(self, ledger, measured_ms, sum_ell=16):
        """One online round with one fittable layer; returns its ``d_layer``."""
        half = int(round(measured_ms * 500))
        with patch.object(ledger_module, "_emit") as emit:
            _step(ledger, ["a"], [16], 1, 0.0)
            ledger.queue_layer(
                {
                    "layer": 2,
                    "active": 1,
                    "graph_bucket": 1,
                    "w": 8,
                    "sum_ell": sum_ell,
                    "host_us": half,
                    "gpu_us": half,
                    "path": "graph",
                    "post_reply": False,
                }
            )
            ledger.mark_stop(0.1)
            ledger.mark_send(0.2)
            ledger.mark_post(0.3)
            ledger.note_idle()
            _step(ledger, ["a"], [16], 2, 0.5)
            ledger.flush_logs()
        layers = [c.args[1] for c in emit.call_args_list if c.args[0] == "d_layer"]
        self.assertEqual(len(layers), 1)
        return layers[0]

    def test_online_layer_spike_is_cut_to_the_cell_fit(self):
        ledger = ClearLedger(active_rids=["a"])
        model = self._ready_cell()
        ledger.layer_models[self._KEY] = model
        before = list(model.xty)
        n = model.n
        record = self._close_one_layer(ledger, 20.0)
        self.assertEqual(model.n, n + 1)
        self.assertAlmostEqual(model.xty[0], before[0] * FORGET + LAYER_SPIKE_RATIO * 4.0)
        self.assertAlmostEqual(
            model.xty[1], before[1] * FORGET + 16.0 * LAYER_SPIKE_RATIO * 4.0
        )
        self.assertTrue(record["fit"])
        self.assertTrue(record["clipped"])
        # The log keeps the raw measurement.
        self.assertAlmostEqual(record["pred_ms"], 4.0)
        self.assertAlmostEqual(record["residual"], 4.0)

    def test_online_layer_below_the_ceiling_is_kept(self):
        ledger = ClearLedger(active_rids=["a"])
        model = self._ready_cell()
        ledger.layer_models[self._KEY] = model
        before = model.xty[0]
        record = self._close_one_layer(ledger, 5.5)
        self.assertAlmostEqual(model.xty[0], before * FORGET + 5.5)
        self.assertTrue(record["fit"])
        self.assertFalse(record["clipped"])

    def test_layer_spike_cut_waits_for_a_ready_cell(self):
        ledger = ClearLedger(active_rids=["a"])
        record = self._close_one_layer(ledger, 20.0)
        model = ledger.layer_models[self._KEY]
        self.assertEqual(model.n, 1)
        self.assertAlmostEqual(model.xty[0], 20.0)
        self.assertTrue(record["fit"])
        self.assertFalse(record["clipped"])

    def test_prefix_outside_the_seen_span_is_not_cut(self):
        ledger = ClearLedger(active_rids=["a"])
        model = self._ready_cell()
        ledger.layer_models[self._KEY] = model
        self.assertFalse(model.span_allows([1.0, 4000.0]))
        before = model.xty[0]
        record = self._close_one_layer(ledger, 20.0, sum_ell=4000)
        # Pricing refuses this extrapolation, so it is no ceiling either.
        self.assertAlmostEqual(model.xty[0], before * FORGET + 20.0)
        self.assertTrue(record["fit"])
        self.assertFalse(record["clipped"])
        self.assertEqual(model.span_max, 4000.0)
        target, clipped = clip_layer_sample(self._ready_cell(), [1.0, 4000.0], 20.0)
        self.assertEqual((target, clipped), (20.0, False))

    def test_layer_spike_cut_can_be_turned_off(self):
        os.environ["SGLANG_CLEAR_LAYER_SPIKE_CLIP"] = "0"
        ledger = ClearLedger(active_rids=["a"])
        model = self._ready_cell()
        ledger.layer_models[self._KEY] = model
        before = model.xty[0]
        record = self._close_one_layer(ledger, 20.0)
        self.assertAlmostEqual(model.xty[0], before * FORGET + 20.0)
        self.assertFalse(record["clipped"])

    def test_cut_samples_still_follow_a_level_rise(self):
        def follow():
            model = self._ready_cell()
            for _ in range(200):
                target, _clipped = clip_layer_sample(model, [1.0, 16.0], 8.0)
                model.update([1.0, 16.0], target)
            return model.predict([1.0, 16.0])

        cut = follow()
        os.environ["SGLANG_CLEAR_LAYER_SPIKE_CLIP"] = "0"
        raw = follow()
        self.assertGreater(cut, 7.4)
        self.assertLess(raw - cut, 0.5)


def _ready_value_round(batch: int = 1):
    """A greedy round with a price (2 token/ms) and verify times, ledger on."""
    sched = SimpleNamespace(_clear_ledger=False)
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


class TestServedWidthSwitches(CustomTestCase):
    """``SGLANG_CLEAR_FREEZE_W`` and ``SGLANG_CLEAR_INIT_W`` for the ablations."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_FREEZE_W",
            "SGLANG_CLEAR_INIT_W",
            "SGLANG_CLEAR_LOCK_K",
            "SGLANG_CLEAR_WPAIR_RULE",
            "SGLANG_NPU_TREE_GRAPH_KV_BUCKETS",
            "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
            "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
            "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    def _ready_round(self, batch: int = 1):
        return _ready_value_round(batch)

    def test_initial_width_replaces_the_flat_table_until_a_switch(self):
        self.assertEqual((persistent_width(1), persistent_width(4)), (8, 4))
        os.environ["SGLANG_CLEAR_INIT_W"] = "16"
        self.assertEqual((persistent_width(1), persistent_width(4)), (16, 16))
        assign_persistent_width(1, 4)
        self.assertEqual((persistent_width(1), persistent_width(4)), (4, 16))

    def test_freeze_keeps_the_flat_width_and_online_k(self):
        unfrozen = self._ready_round()
        self.assertEqual((unfrozen.width, unfrozen.replay_kind), (4, "probe_w"))
        reset_policy()
        os.environ["SGLANG_CLEAR_FREEZE_W"] = "1"
        plan = self._ready_round()
        self.assertEqual(plan.width, 8)
        self.assertEqual(plan.replay_kind, "ordinary")
        self.assertFalse(plan.replay_eligible)
        self.assertFalse(plan.use_tau)
        self.assertIsNone(plan.locked_k)

    def test_freeze_with_initial_width_fixes_every_batch(self):
        os.environ["SGLANG_CLEAR_FREEZE_W"] = "1"
        os.environ["SGLANG_CLEAR_INIT_W"] = "2"
        self.assertEqual(self._ready_round(1).width, 2)
        reset_policy()
        self.assertEqual(self._ready_round(4).width, 2)

    def test_freeze_holds_no_replay_tree(self):
        os.environ["SGLANG_CLEAR_FREEZE_W"] = "1"
        sched = SimpleNamespace(_clear_replay_to_hold=None)
        plan = SimpleNamespace(batch=1, width_kv=None)
        replay.queue_hold_replay(sched, [], [], plan)
        self.assertIsNone(sched._clear_replay_to_hold)

    def test_startup_rejects_an_initial_width_outside_the_candidates(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            _check_served_width_env,
        )

        os.environ["SGLANG_CLEAR_INIT_W"] = "12"
        with self.assertRaises(ValueError):
            _check_served_width_env([2, 4, 8, 16], width_mod)
        os.environ["SGLANG_CLEAR_INIT_W"] = "wide"
        with self.assertRaises(ValueError):
            _check_served_width_env([2, 4, 8, 16], width_mod)
        os.environ["SGLANG_CLEAR_INIT_W"] = "16"
        _check_served_width_env([2, 4, 8, 16], width_mod)


class TestStopAtPresetK(CustomTestCase):
    """``SGLANG_CLEAR_STOP_PRESET_K``: stop judged at the plan's K, final K over all."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_STOP_PRESET_K",
            "SGLANG_CLEAR_GAIN_RATIO",
            "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
            "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
            "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    @staticmethod
    def _plan(layer_cost):
        plan = _value_plan()
        plan.cover_k = 32
        plan._verify_quotes = {}
        plan._layer_cost = layer_cost
        plan._kappa = lambda: 0.0
        return plan

    @staticmethod
    def _prices():
        quotes = {8: 1.0, 16: 1.0}
        return patch.object(
            policy,
            "predict_verify_ms",
            side_effect=lambda _b, k, _bucket, _ell=None, **_kw: quotes.get(int(k)),
        )

    def _grows(self, preset: bool, layer_cost) -> bool:
        """Figure 1: eight equal nodes fill K=8, so only K=16 pays for a layer."""
        if preset:
            os.environ["SGLANG_CLEAR_STOP_PRESET_K"] = "1"
        else:
            os.environ.pop("SGLANG_CLEAR_STOP_PRESET_K", None)
        state = _score_state([0.1] * 8)
        plan = self._plan(layer_cost)
        plan.bind_states([state])
        with self._prices():
            plan.begin_layer([state])
            return plan.should_grow(state)

    def test_preset_k_stops_where_the_joint_rule_grows(self):
        cheap = lambda _active, _ell: 0.01
        self.assertTrue(self._grows(False, cheap))
        self.assertFalse(self._grows(True, cheap))

    def test_fallback_continue_also_reads_only_the_preset_k(self):
        # No layer cost for a group, so ``_continue`` decides with layer_ms 0.
        unpriced = lambda _active, _ell: None
        self.assertTrue(self._grows(False, unpriced))
        self.assertFalse(self._grows(True, unpriced))

    def test_final_k_is_still_chosen_over_every_tier(self):
        chosen = []
        for preset in (False, True):
            if preset:
                os.environ["SGLANG_CLEAR_STOP_PRESET_K"] = "1"
            state = _rows_state(
                [[0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01]] * 2, "r", 4
            )
            plan = self._plan(lambda _active, _ell: 0.01)
            plan.bind_states([state])
            with self._prices():
                plan.begin_layer([state])
                chosen.append(plan.verify_k(state))
        self.assertEqual(chosen, [16, 16])


class TestPriceScale(CustomTestCase):
    """``SGLANG_CLEAR_PRICE_SCALE``: the plan prices with rho times theta."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_PRICE_SCALE",
            "SGLANG_CLEAR_FREEZE_W",
            "SGLANG_CLEAR_INIT_W",
            "SGLANG_CLEAR_LOCK_K",
            "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
            "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
            "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    def test_unset_scale_prices_with_theta(self):
        plan = _ready_value_round()
        self.assertFalse(plan.use_tau)
        self.assertAlmostEqual(plan.theta_value, theta(1))

    def test_scale_changes_the_plan_price_not_theta(self):
        os.environ["SGLANG_CLEAR_PRICE_SCALE"] = "0.5"
        plan = _ready_value_round()
        self.assertFalse(plan.use_tau)
        self.assertAlmostEqual(theta(1), 2.0)
        self.assertAlmostEqual(plan.theta_value, 1.0)

    def test_fallback_plan_logs_the_scaled_price(self):
        observe_price(1, 2.0, 1.0)
        os.environ["SGLANG_CLEAR_PRICE_SCALE"] = "0.5"
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        plan = policy.make_fallback_round(SimpleNamespace(_clear_ledger=False), [req])
        self.assertTrue(plan.use_tau)
        self.assertAlmostEqual(plan.theta_value, 1.0)
        self.assertAlmostEqual(theta(1), 2.0)

    def test_startup_rejects_a_scale_that_is_not_positive_and_finite(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            _check_served_width_env,
        )

        for bad in ("0", "-1", "nan", "inf", "abc"):
            os.environ["SGLANG_CLEAR_PRICE_SCALE"] = bad
            with self.assertRaises(ValueError):
                _check_served_width_env([2, 4, 8, 16], width_mod)
        os.environ["SGLANG_CLEAR_PRICE_SCALE"] = "1.5"
        _check_served_width_env([2, 4, 8, 16], width_mod)


class TestGroupRule(CustomTestCase):
    """Whole batch by default; ``SGLANG_CLEAR_GROUP_SELECT=1`` picks a subgroup."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        # The startup checks read every switch, so a leftover experiment
        # variable must not fail these tests for an unrelated reason.
        for name in (
            "SGLANG_CLEAR_GROUP_SELECT",
            "SGLANG_CLEAR_GROW_WHOLE_BATCH",
            "SGLANG_CLEAR_STOP_PRESET_K",
            "SGLANG_CLEAR_FIXED_DEPTH",
            "SGLANG_CLEAR_INIT_W",
            "SGLANG_CLEAR_FREEZE_W",
            "SGLANG_CLEAR_PRICE_SCALE",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    @staticmethod
    def _rows():
        return [
            {"e": {8: 0.0}, "g": {8: gain}, "ell": 10, "c": 1.0, "item": name}
            for name, gain in (("a", 1.0), ("b", 0.0))
        ]

    def _kept(self, layer_cost, whole_batch):
        return keep_by_net_benefit(
            self._rows(),
            theta=1.0,
            verify_times={8: 0.0},
            layer_cost=layer_cost,
            kappa=0.0,
            whole_batch=whole_batch,
        )

    def test_cheap_layer_grows_the_whole_batch(self):
        cost = lambda m, _ell: 0.1 * int(m)
        self.assertEqual(self._kept(cost, False), ["a"])
        self.assertEqual(self._kept(cost, True), ["a", "b"])

    def test_dear_layer_stops_the_whole_batch(self):
        cost = lambda m, _ell: 0.6 * int(m)
        self.assertEqual(self._kept(cost, False), ["a"])
        self.assertEqual(self._kept(cost, True), [])

    def test_unpriced_whole_batch_falls_back(self):
        cost = lambda m, _ell: 0.1 if int(m) == 1 else None
        self.assertEqual(self._kept(cost, False), ["a"])
        self.assertIsNone(self._kept(cost, True))

    def test_whole_batch_reads_no_slope(self):
        kappa = Mock(return_value=0.0)
        kept = keep_by_net_benefit(
            self._rows(),
            theta=1.0,
            verify_times={8: 0.0, 16: 0.0},
            layer_cost=lambda m, _ell: 0.1 * int(m),
            kappa=kappa,
            whole_batch=True,
        )
        self.assertEqual(kept, ["a", "b"])
        kappa.assert_not_called()

    def test_switch_line_names_every_ablation_switch(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            ablation_switch_line,
        )

        for name in (
            "SGLANG_CLEAR_FREEZE_W",
            "SGLANG_CLEAR_INIT_W",
            "SGLANG_CLEAR_STOP_PRESET_K",
            "SGLANG_CLEAR_GROUP_SELECT",
            "SGLANG_CLEAR_PRICE_SCALE",
            "SGLANG_CLEAR_FIXED_DEPTH",
        ):
            os.environ.pop(name, None)
        self.assertEqual(
            ablation_switch_line(),
            "[CLEAR] ablation switches frozen=False init=flat stop=joint "
            "group=whole_batch rho=1.0 depth=online",
        )
        os.environ.update(
            {
                "SGLANG_CLEAR_FREEZE_W": "1",
                "SGLANG_CLEAR_INIT_W": "16",
                "SGLANG_CLEAR_STOP_PRESET_K": "1",
                "SGLANG_CLEAR_GROUP_SELECT": "1",
                "SGLANG_CLEAR_PRICE_SCALE": "0.5",
            }
        )
        self.assertEqual(
            ablation_switch_line(),
            "[CLEAR] ablation switches frozen=True init=16 stop=preset_k "
            "group=select rho=0.5 depth=online",
        )
        os.environ.pop("SGLANG_CLEAR_STOP_PRESET_K")
        os.environ.pop("SGLANG_CLEAR_GROUP_SELECT")
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        self.assertEqual(
            ablation_switch_line(),
            "[CLEAR] ablation switches frozen=True init=16 stop=joint "
            "group=whole_batch rho=0.5 depth=5",
        )

    def _whole_batch_passed(self) -> bool:
        states = [_score_state([0.4, 0.2]), _score_state([0.3, 0.1])]
        plan = _value_plan()
        plan._verify_quotes = {}
        plan._layer_cost = lambda _active, _ell: 0.01
        plan._kappa = lambda: 0.0
        plan.bind_states(states)
        with patch.object(
            policy, "predict_verify_ms", return_value=1.0
        ), patch.object(policy, "select_continuing", return_value=[]) as chosen:
            plan.begin_layer(states)
            plan._choose_keep(states)
        return chosen.call_args.kwargs["whole_batch"]

    def test_round_plan_defaults_to_the_whole_batch(self):
        self.assertTrue(self._whole_batch_passed())

    def test_round_plan_passes_the_group_switch(self):
        os.environ["SGLANG_CLEAR_GROUP_SELECT"] = "1"
        self.assertFalse(self._whole_batch_passed())

    def test_startup_rejects_the_removed_whole_batch_switch(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            _check_served_width_env,
        )

        _check_served_width_env([2, 4, 8, 16], width_mod, 10)
        for value in ("1", "0"):
            os.environ["SGLANG_CLEAR_GROW_WHOLE_BATCH"] = value
            with self.assertRaises(ValueError):
                _check_served_width_env([2, 4, 8, 16], width_mod, 10)
        os.environ.pop("SGLANG_CLEAR_GROW_WHOLE_BATCH")
        os.environ["SGLANG_CLEAR_GROUP_SELECT"] = "1"
        _check_served_width_env([2, 4, 8, 16], width_mod, 10)

    def test_startup_rejects_an_unknown_switch_value(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            _check_served_width_env,
        )

        for name in ("SGLANG_CLEAR_GROUP_SELECT", "SGLANG_CLEAR_STOP_PRESET_K"):
            for value in ("on", "2", "ture"):
                os.environ[name] = value
                with self.assertRaises(ValueError):
                    _check_served_width_env([2, 4, 8, 16], width_mod, 10)
            for value in ("1", "YES", " y ", "0", "false", "No", "n", ""):
                os.environ[name] = value
                _check_served_width_env([2, 4, 8, 16], width_mod, 10)
            os.environ.pop(name)

    def test_known_off_values_keep_the_whole_batch(self):
        for value in ("0", "false", "no", "n", ""):
            os.environ["SGLANG_CLEAR_GROUP_SELECT"] = value
            self.assertFalse(policy.group_select())
        for value in ("1", "TRUE", " yes ", "y"):
            os.environ["SGLANG_CLEAR_GROUP_SELECT"] = value
            self.assertTrue(policy.group_select())


class TestFixedDepth(CustomTestCase):
    """``SGLANG_CLEAR_FIXED_DEPTH``: trees stop at depth D; max depth stays put."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_FIXED_DEPTH",
            "SGLANG_CLEAR_LOCK_K",
            "SGLANG_CLEAR_STOP_PRESET_K",
            "SGLANG_CLEAR_GROUP_SELECT",
            "SGLANG_CLEAR_GROW_WHOLE_BATCH",
            "SGLANG_CLEAR_PRICE_SCALE",
            "SGLANG_CLEAR_FREEZE_W",
            "SGLANG_CLEAR_INIT_W",
            "SGLANG_CLEAR_ACCEPT_HALF_LIFE",
            "SGLANG_CLEAR_ACCEPT_PER_REQUEST",
            "SGLANG_CLEAR_ACCEPT_BIN_WIDTH",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    @staticmethod
    def _state(depth, max_depth=10):
        return SimpleNamespace(
            depth=int(depth), config=SimpleNamespace(max_depth=int(max_depth))
        )

    def test_unset_leaves_the_online_depth(self):
        self.assertIsNone(_ready_value_round().fixed_depth)

    def test_value_round_carries_the_depth(self):
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        plan = _ready_value_round()
        self.assertEqual(plan.fixed_depth, 5)
        self.assertFalse(plan.use_tau)

    def test_locked_k_keeps_both(self):
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        os.environ["SGLANG_CLEAR_LOCK_K"] = "32"
        plan = _ready_value_round()
        self.assertEqual(plan.fixed_depth, 5)
        self.assertEqual(plan.locked_k, 32)

    def test_fallback_round_carries_the_depth(self):
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        plan = policy.make_fallback_round(SimpleNamespace(_clear_ledger=False), [req])
        self.assertTrue(plan.fallback)
        self.assertEqual(plan.fixed_depth, 5)

    def test_grow_stops_at_the_fixed_depth(self):
        plan = _value_plan()
        plan.fixed_depth = 5
        self.assertTrue(plan.should_grow(self._state(4)))
        self.assertFalse(plan.should_grow(self._state(5)))
        # A row cap that is shallower still wins.
        self.assertFalse(plan.should_grow(self._state(3, max_depth=4)))

    def test_cover_depth_follows_the_fixed_depth(self):
        sched = SimpleNamespace(server_args=SimpleNamespace(clear_tree_max_depth=10))
        self.assertEqual(policy._round_max_depth(sched), 10)
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        self.assertEqual(policy._round_max_depth(sched), 6)
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "12"
        self.assertEqual(policy._round_max_depth(sched), 10)

    def test_startup_rejects_a_bad_depth(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            _check_served_width_env,
        )

        for bad in ("0", "-1", "abc", "2.5"):
            os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = bad
            with self.assertRaises(ValueError):
                _check_served_width_env([2, 4, 8, 16], width_mod)
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "9"
        _check_served_width_env([2, 4, 8, 16], width_mod, 10)
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "10"
        with self.assertRaises(ValueError):
            _check_served_width_env([2, 4, 8, 16], width_mod, 10)

    def test_startup_rejects_stop_rule_switches_with_a_fixed_depth(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_width as width_mod,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
            _check_served_width_env,
        )

        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        for name in ("SGLANG_CLEAR_STOP_PRESET_K", "SGLANG_CLEAR_GROUP_SELECT"):
            os.environ[name] = "1"
            with self.assertRaises(ValueError):
                _check_served_width_env([2, 4, 8, 16], width_mod, 10)
            os.environ.pop(name)
        # The default whole-batch rule is not a switch, so a fixed depth passes.
        _check_served_width_env([2, 4, 8, 16], width_mod, 10)

    def test_effective_depth_skips_prefit_rounds(self):
        sched = SimpleNamespace(_clear_round_plan=None)
        self.assertEqual(policy.effective_max_depth(sched, 10), 10)
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        self.assertEqual(policy.effective_max_depth(sched, 10), 6)
        self.assertEqual(policy.effective_max_depth(None, 10), 6)
        sched._clear_round_plan = SimpleNamespace(prefit={"phase": "keep"})
        self.assertEqual(policy.effective_max_depth(sched, 10), 10)

    def test_effective_depth_reads_the_bound_plan(self):
        # A bound plan wins over the environment: it is what should_grow reads.
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
        sched = SimpleNamespace(
            _clear_round_plan=SimpleNamespace(prefit=None, fixed_depth=None)
        )
        self.assertEqual(policy.effective_max_depth(sched, 10), 10)
        os.environ.pop("SGLANG_CLEAR_FIXED_DEPTH")
        sched._clear_round_plan = SimpleNamespace(prefit=None, fixed_depth=3)
        self.assertEqual(policy.effective_max_depth(sched, 10), 4)

    def test_locked_tau_round_grows_to_the_fixed_depth(self):
        # LOCK_K rounds use tau; a fixed depth must still skip the tau rule.
        plan = RoundPlan(
            width=8,
            k=32,
            use_tau=True,
            locked_k=32,
            theta_value=None,
            layer_ms=None,
            max_ell=10,
            batch=1,
            buckets=(256, 512, 1024, 2048, 4096),
        )
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_ops.depth_rule",
            return_value=False,
        ) as rule:
            self.assertFalse(plan.should_grow(self._state(1)))
            self.assertEqual(rule.call_count, 1)
            plan.fixed_depth = 5
            for depth in range(1, 5):
                self.assertTrue(plan.should_grow(self._state(depth)))
            self.assertFalse(plan.should_grow(self._state(5)))
            self.assertEqual(rule.call_count, 1)

    def test_row_cap_counts_only_rows_tighter_than_the_fixed_depth(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_forward as forward_mod,
        )

        sched = SimpleNamespace(_clear_round_plan=None)
        config = SimpleNamespace(width=8, max_depth=10)
        runners = [SimpleNamespace(prefix_len=100)]
        with patch.object(forward_mod, "_req_row_width", return_value=1000), patch.object(
            forward_mod, "row_layer_cap", return_value=5
        ):
            # The row allows 5 layers: max_depth 6 for the tree.
            self.assertEqual(forward_mod.row_max_depths(sched, runners, config), [6])
            os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "3"
            self.assertIsNone(forward_mod.row_max_depths(sched, runners, config))
            os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "7"
            self.assertEqual(forward_mod.row_max_depths(sched, runners, config), [6])

    def test_lookahead_reserves_only_the_fixed_layers(self):
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_forward as forward_mod,
        )

        sched = SimpleNamespace(
            server_args=SimpleNamespace(clear_tree_max_depth=10),
            _clear_round_plan=None,
        )
        with patch.object(forward_mod, "_round_width", return_value=8):
            self.assertEqual(forward_mod._lookahead_tree_need(sched, 3), 3 + 9 * 8)
            os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "5"
            self.assertEqual(forward_mod._lookahead_tree_need(sched, 3), 3 + 5 * 8)
            sched._clear_round_plan = SimpleNamespace(prefit={"phase": "keep"})
            self.assertEqual(forward_mod._lookahead_tree_need(sched, 3), 3 + 9 * 8)

    def test_fallback_cover_follows_the_fixed_depth(self):
        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        sched = SimpleNamespace(
            _clear_ledger=False,
            server_args=SimpleNamespace(clear_tree_max_depth=10),
        )
        online = policy.make_fallback_round(sched, [req])
        os.environ["SGLANG_CLEAR_FIXED_DEPTH"] = "1"
        fixed = policy.make_fallback_round(sched, [req])
        # b=1 serves W=8: one layer is 8 nodes, so the cover drops to 8.
        self.assertEqual(fixed.width, 8)
        self.assertEqual(fixed.cover_k, 8)
        self.assertEqual(fixed.flat_k, 8)
        self.assertGreater(online.cover_k, 8)

    def test_depth_cap_clamps_ordinary_rounds_not_prefit(self):
        plan = _value_plan()
        state = SimpleNamespace(config=SimpleNamespace(max_depth=10))
        self.assertEqual(plan._depth_cap(state), 9)
        plan.fixed_depth = 5
        self.assertEqual(plan._depth_cap(state), 5)
        plan.fixed_depth = 12
        self.assertEqual(plan._depth_cap(state), 9)
        plan.fixed_depth = 5
        plan.prefit = {"phase": "keep"}
        self.assertEqual(plan._depth_cap(state), 9)


class TestWidthPairedGain(CustomTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"})
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_GAIN_RATIO",
            "SGLANG_CLEAR_STOP_PRESET_K",
            "SGLANG_CLEAR_GROUP_SELECT",
            "SGLANG_CLEAR_LOCK_K",
            "SGLANG_CLEAR_FIXED_DEPTH",
            "SGLANG_CLEAR_SMART",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    def _plan(self, quotes, layer_cost, history=policy.WidthGain()):
        plan = _value_plan()
        plan.width = 4
        plan.w_pgc = plan.w_pgc_before = history
        plan._quoted = quotes.get
        plan._layer_cost = lambda *_: layer_cost
        return plan

    def _tree(self, rid="a"):
        return _rows_state([[0.5, 0.25, 0.125, 0.125]], rid, 16)

    def _append(self, state, weights):
        state.weight = torch.cat((state.weight, torch.tensor([weights])))
        state.depth += 1

    def test_unscaled_pair_bounds_multi_child_gain(self):
        old = [0.5, 0.25, 0.125, 0.125, 0.25, 0.25, 0.125, 0.0625]
        latest = sorted(old[-4:], reverse=True)
        ordered = sorted(old, reverse=True)
        # Two siblings from the first parent, one each from the second and third.
        merged = sorted(old + [0.1875, 0.0625, 0.1875, 0.125], reverse=True)
        for k in (2, 4, 6, 8, 10, 16):
            with self.subTest(k=k):
                delta = sum(merged[:k]) - sum(ordered[:k])
                paired = policy._paired_marginal_for(ordered, latest, k, 1.0)
                self.assertLessEqual(delta, paired)
                self.assertLessEqual(paired, policy._raw_marginal_for(ordered, latest, k))

    def test_ratio_multiplies_the_bound_not_the_parent_score_or_accept_ratio(self):
        state = self._tree()
        with patch.object(policy, "accept_ratio", return_value=0.5):
            plan = self._plan({2: 0.0}, 0.03125, policy.WidthGain(0.0, 3.0))
            plan.bind_states([state])
            self.assertEqual(plan._choose_keep([state]), [state])
            self.assertEqual(plan._w_pgc_pending[id(state)], (1, 2, 0.75, 0.25, 0.5))
            plan._layer_cost = lambda *_: 0.0625
            self.assertEqual(plan._choose_keep([state]), [])
            self.assertFalse(plan._w_pgc_pending)
            plan.w_pgc = None
            plan.top1_ema = policy.Top1EMA(0.5)
            plan._layer_cost = lambda *_: 0.03125
            self.assertEqual(plan._choose_keep([state]), [])

    def test_unquoted_cover_does_not_let_an_oversized_k_drive_growth(self):
        for estimator, cost in (
            ("gamma", 0.125),
            ("gamma", None),
            ("w_pgc", 0.125),
            ("w_pgc", None),
            ("top1", 0.125),
            ("top1", None),
        ):
            with self.subTest(estimator=estimator, cost=cost):
                a = _rows_state([[0.25] * 4], "a", 16)
                quotes = {4: 1.0, 16: 1.3125}
                plan = self._plan(quotes, cost, policy.WidthGain(0.0, 3.0))
                plan.layer_ms = 0.125
                plan.cover_k = 16
                if estimator != "w_pgc":
                    plan.w_pgc = None
                if estimator == "top1":
                    plan.top1_ema = policy.Top1EMA(0.5)
                plan.bind_states([a])
                with (
                    patch.object(policy, "accept_ratio", return_value=1.0),
                    patch.object(plan, "_quoted", wraps=quotes.get) as quoted,
                ):
                    self.assertEqual(plan._choose_keep([a]), [])
                    self.assertNotIn(16, [call.args[0] for call in quoted.call_args_list])
                    self.assertFalse(plan._w_pgc_pending)
                    self.assertEqual(plan.verify_k(a), 4)
                    quotes[8] = 1.25
                    self.assertEqual(plan._choose_keep([a]), [a])
                    if estimator == "w_pgc":
                        self.assertEqual(plan._w_pgc_pending[id(a)][1], 8)
                    self._append(a, [0.1875] * 4)
                    plan.begin_layer([a])
                    self.assertEqual(plan.verify_k(a), 8)

    def test_stop_and_grow_do_not_share_the_larger_cover(self):
        a = _rows_state([[0.25] * 4], "a", 16)
        plan = self._plan({4: 1.0, 8: 0.5}, 0.75, policy.WidthGain(0.0, 3.0))
        plan.bind_states([a])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a]), [a])
        self.assertEqual(plan._w_pgc_pending[id(a)][1], 8)

    def test_growth_cover_rounds_up_to_a_configured_tier(self):
        a = _rows_state([[0.25] * 4], "a", 16)
        plan = self._plan({4: 1.0, 10: 1.25, 16: 1.0}, 0.125, policy.WidthGain(0.0, 3.0))
        plan.cover_k = 16
        plan.bind_states([a])
        with (
            patch.object(policy, "VERIFY_KS", [2, 4, 6, 10, 16]),
            patch.object(policy, "accept_ratio", return_value=1.0),
        ):
            self.assertEqual(plan._choose_keep([a]), [a])
            self.assertEqual(plan._w_pgc_pending[id(a)][1], 10)
            self._append(a, [0.1875] * 4)
            self.assertEqual(plan.verify_k(a), 10)

    def test_no_quoted_stop_uses_the_final_k_fallback_without_learning(self):
        a = self._tree()
        plan = self._plan({8: 0.25}, 0.0)
        plan.bind_states([a])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a]), [])
        self.assertFalse(plan._w_pgc_pending)
        self.assertEqual(plan.verify_k(a), plan.k)

    def test_completed_trees_keep_their_nodes_in_the_coverage_limit(self):
        a = _rows_state([[0.25] * 4], "a", 16)
        stopped = _rows_state([[0.25] * 4, [0.125] * 4, [0.0625] * 4], "b", 16)
        plan = self._plan({4: 1.0, 16: 1.3125}, 0.125, policy.WidthGain(0.0, 3.0))
        plan.bind_states([a, stopped])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a]), [a])
        self.assertEqual(set(plan._w_pgc_pending), {id(a)})
        self.assertEqual(plan._w_pgc_pending[id(a)][1], 16)

    def test_preset_k_ablation_remains_at_the_preset(self):
        a = _rows_state([[0.25] * 4], "a", 16)
        plan = self._plan({4: 1.0, 16: 1.3125}, 0.125, policy.WidthGain(0.0, 3.0))
        plan.k = 16
        plan.bind_states([a])
        with (
            patch.dict(os.environ, {"SGLANG_CLEAR_STOP_PRESET_K": "1"}),
            patch.object(policy, "accept_ratio", return_value=1.0),
        ):
            self.assertEqual(plan._choose_keep([a]), [a])
        self.assertEqual(plan._w_pgc_pending[id(a)][1], 16)
        self.assertEqual(plan.verify_k(a), 4)

    def test_tied_grow_chooses_larger_k_not_the_maximum_quoted_or_final_k(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay
        from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import pair_values

        state = self._tree()
        plan = self._plan({2: 0.0, 4: 0.5, 8: 2.0}, 0.125)
        plan.bind_states([state])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            plan.begin_layer([state])
            self.assertEqual(plan.w_pgc.samples, 0)
            self.assertTrue(plan.should_grow(state))
            self._append(state, [0.125, 0.125, 0.0625, 0.0625])
            plan.begin_layer([state])
            self.assertEqual(plan.verify_k(state), 2)
            self.assertEqual(plan.w_pgc, policy.WidthGain(0.0, 0.5, 1))
            self.assertEqual(plan._w_pgc_obs, [("a", 2, 4, 0.5, 0.0, 1.0)])
            plan.begin_layer([state])
            self.assertEqual(plan.w_pgc.samples, 1)

            state.tokens = torch.arange(8).reshape(2, 4)
            state.parents = torch.tensor([[-1] * 4, [0, 1, 2, 3]])
            plan._time = plan._quoted
            with patch.object(ledger_module, "predict_layer_ms", return_value=0.125):
                frozen = replay.hold_replay(SimpleNamespace(), [state], [state], plan, served=4)
            self.assertEqual(frozen["k"], 2)
            self.assertEqual(set(pair_values(frozen, [2, 4])), {2, 4})
            self.assertEqual(plan.w_pgc, policy.WidthGain(0.0, 0.5, 1))
            self.assertEqual(plan._w_pgc_obs, [("a", 2, 4, 0.5, 0.0, 1.0)])

    def test_scalar_fallback_keeps_stopped_tree_in_both_alternatives(self):
        a = self._tree()
        stopped = _rows_state([[0.375, 0.25, 0.25, 0.125]], "b", 16)
        plan = self._plan({2: 0.0, 4: 0.8125}, None)
        plan.layer_ms = 0.28125
        plan.bind_states([a, stopped])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a]), [a])
            self.assertEqual(set(plan._w_pgc_pending), {id(a)})
            self.assertEqual(plan._w_pgc_pending[id(a)][1], 4)
            plan._quoted = {}.get
            self.assertEqual(plan._choose_keep([a]), [])
        self.assertFalse(plan._w_pgc_pending)

    def test_group_selection_records_only_the_winning_group(self):
        a, b = self._tree(), self._tree("b")
        plan = self._plan({4: 0.0}, None)
        plan._layer_cost = lambda n, _: 0.25 if n == 1 else 1.0
        plan.bind_states([a, b])
        with (
            patch.object(policy, "accept_ratio", return_value=1.0),
            patch.object(policy, "group_select", return_value=True),
        ):
            self.assertEqual(plan._choose_keep([a, b]), [a])
        self.assertEqual(set(plan._w_pgc_pending), {id(a)})
        self.assertEqual(plan._w_pgc_pending[id(a)][1], 4)

    def test_multiple_requests_use_one_snapshot_and_update_in_row_order(self):
        a, b = self._tree(), self._tree("b")
        previous = policy.WidthGain(1.0, 5.0, 10)
        plan = self._plan({4: 0.0}, 0.0, previous)
        plan.bind_states([a, b])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a, b]), [a, b])
            self._append(a, [0.25, 0.1875, 0.0625, 0.0625])
            self._append(b, [0.125, 0.125, 0.0625, 0.0625])
            plan.begin_layer([a, b])
            self.assertEqual(
                plan._w_pgc_obs,
                [("a", 2, 4, 0.5, 0.1875, 0.5), ("b", 2, 4, 0.5, 0.0, 0.5)],
            )
            decay = ledger_module.FORGET
            self.assertEqual(
                plan.w_pgc,
                policy.WidthGain(decay * (decay + 0.1875), decay * (5 * decay + 0.5) + 0.5, 12),
            )
            self.assertEqual(plan._choose_keep([a, b]), [a, b])
            self.assertEqual(plan._w_pgc_pending[id(a)][-1], plan.w_pgc.ratio())

    def test_plan_reads_actual_build_width_not_served_width(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay

        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        four = policy.WidthGain(0.5, 2.0, 9)
        eight = policy.WidthGain(1.0, 5.0, 10)
        scheduler = SimpleNamespace(_clear_w_pgc={4: four, 8: eight})
        with (
            patch.object(policy, "persistent_width", return_value=4),
            patch.object(policy, "_take_probe", return_value=None) as k_probe,
            patch.object(policy, "theta", return_value=1.0),
            patch.object(policy, "_time_for", return_value=1.0),
            patch.object(ledger_module, "predict_layer_ms", return_value=1.0),
            patch.object(replay, "_cached_build_width") as build,
        ):
            for width, kind, history in (
                (8, "superset", eight),
                (2, "probe_w", policy.WidthGain()),
                (4, "ordinary", four),
                (8, "superset", eight),
            ):
                build.return_value = width, kind
                plan = make_round(scheduler, [req])
                self.assertEqual((plan.width, plan.replay_kind), (width, kind))
                self.assertEqual(plan.w_pgc, history)
                self.assertIs(plan.w_pgc, plan.w_pgc_before)
            for switch in ("SGLANG_CLEAR_LOCK_K", "SGLANG_CLEAR_FIXED_DEPTH"):
                with patch.dict(os.environ, {switch: "4"}):
                    self.assertIsNone(make_round(scheduler, [req]).w_pgc)
            k_probe.return_value = 8
            self.assertIsNone(make_round(scheduler, [req]).w_pgc)
            with patch(
                "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.prefit_plan",
                return_value={"use_tau": True, "width": 8, "k": 8},
            ):
                self.assertIsNone(make_round(scheduler, [req]).w_pgc)
        self.assertEqual(scheduler._clear_w_pgc, {4: four, 8: eight})

    def test_only_valid_new_reply_commits_learning_to_the_actual_width(self):
        for complete, status, tokens, extra, grown, commit, failure in (
            (True, "ok", [7], None, True, True, None),
            (True, "ok", [], None, True, False, "draft_reply_failed"),
            (True, "idempotent", [7], None, True, False, "draft_reply_failed"),
            (False, "ok", [7], None, True, False, "draft_reply_failed"),
            (True, "ok", [7], "empty", True, False, None),
            (True, "ok", [7], "idempotent", True, False, None),
            (True, "ok", [7], None, False, False, None),
        ):
            with self.subTest(
                complete=complete, status=status, tokens=tokens, extra=extra, grown=grown
            ):
                ledger = ClearLedger(active_rids=["a"])
                _step(ledger, ["a"], [16], 1, 1.0)
                other = policy.WidthGain(1.0, 5.0, 10)
                scheduler = SimpleNamespace(
                    _clear_w_pgc={8: other},
                    _clear_ledger=ledger,
                    tp_rank=0,
                    _clear_build_token=1,
                    _clear_replay_packet=("sess", 1),
                )
                plan = self._plan({4: 0.0}, 0.0)
                plan._scheduler = scheduler
                policy._bind_round(scheduler, plan, [SimpleNamespace(rid="a")])
                a = self._tree()
                plan.begin_layer([a])
                if grown:
                    with patch.object(policy, "accept_ratio", return_value=1.0):
                        self.assertEqual(plan._choose_keep([a]), [a])
                    self._append(a, [0.125, 0.125, 0.0625, 0.0625])
                    plan.begin_layer([a])
                plan.stage_round_learning(("a",))
                self.assertEqual(scheduler._clear_w_pgc, {8: other})
                rows = [SimpleNamespace(rid="a", status=status, draft_tokens=tokens)]
                if extra is not None:
                    rows.append(
                        SimpleNamespace(
                            rid="b",
                            status=extra,
                            draft_tokens=[] if extra == "empty" else [9],
                        )
                    )
                batch = SimpleNamespace(
                    session_id="sess",
                    rpc_seq=1,
                    reqs=[SimpleNamespace(rid=row.rid) for row in rows],
                )
                reply = SimpleNamespace(reqs=rows)
                policy.settle_round_learning_reply(scheduler, batch, reply, complete)
                self.assertIsNone(scheduler._clear_learning_pending)
                self.assertEqual(scheduler._clear_w_pgc[8], other)
                self.assertEqual(scheduler._clear_w_pgc.get(4), plan.w_pgc if commit else None)
                ledger.mark_stop(1.05)
                ledger.mark_send(1.1)
                ledger.mark_post(1.2)
                record = _step(ledger, ["a"], [16], 2, 1.4)
                self.assertEqual(record["policy_estimator"], "w_pgc")
                self.assertIsNone(record["gain_ratio"])
                self.assertEqual(record["w_pgc_committed"], commit)
                self.assertEqual(record["draft_failure"], failure)
                if commit:
                    self.assertEqual(
                        record["w_pgc"],
                        {
                            "width": 4,
                            "before": (0.0, 0.0, 0),
                            "after": (0.0, 0.5, 1),
                            "observations": [("a", 2, 4, 0.5, 0.0, 1.0)],
                        },
                    )
                else:
                    self.assertNotIn("w_pgc", record)

    def test_target_regime_change_drops_width_history_but_reconnect_keeps_it(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit

        greedy = {"verify_mode": "greedy"}
        rpd = {"verify_mode": "rpd", "rpd_tau": 0.4}
        other_tau = {"verify_mode": "rpd", "rpd_tau": 0.5}
        history = {
            4: policy.WidthGain(0.5, 2.0, 9),
            8: policy.WidthGain(1.0, 5.0, 10),
        }
        for previous, incoming, reset in (
            (greedy, rpd, True),
            (rpd, greedy, True),
            (rpd, other_tau, True),
            (rpd, dict(rpd), False),
            (greedy, {**greedy, "page_size": 128}, False),
        ):
            with self.subTest(previous=previous, incoming=incoming):
                scheduler = SimpleNamespace(
                    _clear_target_header=previous, _clear_w_pgc=history.copy()
                )
                with patch.object(clear_tree_fit, "on_target_info"):
                    policy.on_external_event(
                        scheduler, SimpleNamespace(target_info=incoming)
                    )
                self.assertEqual(scheduler._clear_w_pgc, {} if reset else history)

    def test_pin_does_not_prevent_updates(self):
        state = self._tree()
        plan = self._plan({2: 0.0}, 0.125, policy.WidthGain(0.0, 21.0, 10))
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([state]), [])
            with patch.dict(os.environ, {"SGLANG_CLEAR_GAIN_RATIO": "1"}):
                self.assertEqual(plan._choose_keep([state]), [state])
                self._append(state, [0.125, 0.125, 0.0625, 0.0625])
                plan.begin_layer([state])
                self.assertEqual(plan.w_pgc.samples, 11)
                self.assertEqual(plan.w_pgc.ratio(), 1.0)
            self.assertLess(plan.w_pgc.ratio(), 1.0)


class TestWidthChildGain(CustomTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"})
        env.start()
        self.addCleanup(env.stop)
        for name in (
            "SGLANG_CLEAR_GAIN_RATIO",
            "SGLANG_CLEAR_STOP_PRESET_K",
            "SGLANG_CLEAR_GROUP_SELECT",
            "SGLANG_CLEAR_LOCK_K",
            "SGLANG_CLEAR_FIXED_DEPTH",
            "SGLANG_CLEAR_SMART",
        ):
            os.environ.pop(name, None)
        reset_policy()
        self.addCleanup(reset_policy)

    def _plan(self, quotes, layer_cost, gamma=1.0):
        plan = _value_plan()
        plan.width = 4
        plan.w_cpg_gamma = gamma
        plan._quoted = quotes.get
        plan._layer_cost = lambda *_: layer_cost
        return plan

    def _tree(self, rid="a"):
        return _rows_state([[0.5, 0.25, 0.125, 0.125]], rid, 16)

    def _append(self, state, weights):
        state.weight = torch.cat((state.weight, torch.tensor([weights])))
        state.depth += 1

    def test_reply_eligibility_does_not_depend_on_the_estimator_or_commit(self):
        batch = ClearBatchRequest(
            session_id="s",
            rpc_seq=42,
            action=ClearAction.STEP,
            reqs=[ClearDraftRequest(rid=rid) for rid in ("a", "b")],
        )
        for kind, depth, fallback, use_tau, completed, status, tokens, expected in (
            ("ordinary", 2, None, False, True, "ok", [1], "eligible"),
            ("probe_w", 3, None, False, True, "ok", [1], "eligible"),
            ("superset", 4, "lookahead_retry", False, True, "ok", [1], "eligible"),
            ("ordinary", 1, None, False, True, "ok", [1], "seed_only"),
            ("superset", 2, None, True, True, "ok", [1], "tau"),
            ("ordinary", 3, None, False, True, "idempotent", [1], "reply_not_all_new"),
            ("ordinary", 3, None, False, True, "ok", [], "reply_not_all_new"),
            ("ordinary", 3, "partial_tau", False, True, "ok", [1], "fallback"),
            ("ordinary", 3, None, False, False, "ok", [1], "reply_failed"),
            (None, 0, None, False, True, "ok", [1], "no_tree"),
        ):
            with self.subTest(kind=kind, expected=expected):
                ledger = ClearLedger()
                ledger.on_packet(ClearAction.STEP, ["a", "b"], "s", 42, [8, 8], 4)
                rnd = ledger.open
                rnd.w_kind, rnd.tree_depth, rnd.draft_fallback = kind, depth, fallback
                plan = _value_plan()
                plan.use_tau = use_tau
                scheduler = SimpleNamespace(
                    _clear_ledger=ledger, _clear_round_plan=plan
                )
                reply = SimpleNamespace(
                    reqs=[
                        SimpleNamespace(rid="a", status="ok", draft_tokens=[1]),
                        SimpleNamespace(rid="b", status=status, draft_tokens=tokens),
                    ]
                )
                ledger_module.note_w_cpg_reply(scheduler, batch, reply, completed)
                self.assertEqual(rnd.w_cpg_eligibility, expected)
                self.assertEqual(rnd.policy_estimator, "none")
                self.assertIsNone(plan.w_cpg_gamma)
                self.assertIsNone(rnd.w_cpg)

    def test_gain_scales_the_parent_score_before_the_floor(self):
        # K=2 pairs 0.5 with the floor 0.25: inside 0.6*0.5-0.25, outside 0.6*0.25.
        tree = [0.5, 0.25, 0.125, 0.125]
        self.assertAlmostEqual(policy._paired_marginal_for(tree, tree, 2, 0.6), 0.05)
        self.assertEqual(policy._paired_marginal_for(tree, tree, 2, 0.5), 0.0)
        for gamma, grows in ((1.0, True), (0.6, False)):
            with self.subTest(gamma=gamma):
                state = self._tree()
                plan = self._plan({2: 0.0}, 0.1, gamma)
                with patch.object(policy, "accept_ratio", return_value=1.0):
                    kept = plan._choose_keep([state])
                self.assertEqual(kept, [state] if grows else [])
                self.assertEqual(
                    plan._w_cpg_grown, [(state, 1, 2)] if grows else []
                )

    def test_solve_is_the_binned_root_and_starts_at_one(self):
        self.assertEqual(policy.WidthPairs().solve(), 1.0)
        pairs_w = policy.WidthPairs()
        pairs_w.observe(0.0, [(0.5, 0.125), (0.25, 0.125)], ledger_module.FORGET)
        # Bins 50 and 100; root of 0.75*g - 0.25 + 3g = 3 is 13/15.
        self.assertAlmostEqual(pairs_w.solve(), 13 / 15, places=12)
        pairs_w = policy.WidthPairs()
        pairs_w.observe(3.0, [(1.0, 0.0)], 1.0)
        self.assertAlmostEqual(pairs_w.solve(), 1.0)
        pairs_w.observe(0.0, [(1.0, 0.0)] * 8, 1.0)
        # Every pair sits in bin 0, so 9g + 3g = 3 + 3 and g = 0.5.
        self.assertAlmostEqual(pairs_w.solve(), 0.5, places=12)

    def test_lazy_decay_matches_eager_decay_across_a_fold(self):
        pairs_w = policy.WidthPairs()
        sa = [0.0] * policy.W_CPG_BINS
        act = 0.0
        decay = 0.99
        for step in range(2000):
            a, b = 0.5 + step % 7 / 20, step % 5 / 20
            pairs_w.observe(0.25, [(a, b)], decay)
            sa = [value * decay for value in sa]
            sa[min(policy.W_CPG_BINS - 1, int(policy.W_CPG_BINS * b / a))] += a
            act = act * decay + 0.25
        self.assertGreater(pairs_w.scale, policy.W_CPG_FOLD_BELOW)
        for got, want in zip(pairs_w.sa, sa):
            self.assertAlmostEqual(got * pairs_w.scale, want, places=9)
        self.assertAlmostEqual(pairs_w.act * pairs_w.scale, act, places=9)
        self.assertEqual(pairs_w.n, 2000)

    def test_round_reads_one_gamma_and_learns_nothing_before_the_reply(self):
        a = self._tree()
        plan = self._plan({4: 0.0}, 0.0, 0.75)
        scheduler = SimpleNamespace(_clear_w_cpg={}, _clear_w_cpg_gamma={})
        plan._scheduler = scheduler
        with patch.object(policy, "accept_ratio", return_value=1.0):
            plan.begin_layer([a])
            self.assertEqual(plan._choose_keep([a]), [a])
            self._append(a, [0.125, 0.125, 0.0625, 0.0625])
            plan.begin_layer([a])
            plan._choose_keep([a])
        self.assertEqual(plan.w_cpg_gamma, 0.75)
        self.assertEqual(plan._w_cpg_grown[0], (a, 1, 4))
        self.assertEqual(scheduler._clear_w_cpg, {})
        self.assertEqual(scheduler._clear_w_cpg_gamma, {})

    def test_observation_is_rebuilt_from_the_final_tree(self):
        scores = [0.5, 0.25, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.05, 0.05, 0.0, 0.0]
        delta, pairs, bound, predicted = policy._child_observation(scores, 4, 1, 4, 1.0)
        self.assertEqual((delta, pairs, bound, predicted), (0.0, [(0.5, 0.125), (0.25, 0.125)], 0.5, 0.5))
        delta, pairs, bound, predicted = policy._child_observation(scores, 4, 2, 8, 0.5)
        grown = sorted(scores, reverse=True)
        before = sorted(scores[:8], reverse=True)
        self.assertAlmostEqual(delta, sum(grown[:8]) - sum(before[:8]))
        # K=8 holds the whole tree: 0.125 pairs with the two 0.0625 floors.
        self.assertEqual(pairs, [(0.125, 0.0625), (0.125, 0.0625)])
        self.assertEqual((bound, predicted), (0.125, 0.0))
        self.assertIsNone(policy._child_observation(scores, 4, 3, 8, 1.0))

    def test_only_valid_new_reply_commits_learning_to_the_actual_width(self):
        for complete, status, tokens, extra, grown, commit, failure in (
            (True, "ok", [7], None, True, True, None),
            (True, "ok", [], None, True, False, "draft_reply_failed"),
            (False, "ok", [7], None, True, False, "draft_reply_failed"),
            (True, "ok", [7], "empty", True, False, None),
            (True, "ok", [7], None, False, False, None),
        ):
            with self.subTest(
                complete=complete, status=status, tokens=tokens, extra=extra, grown=grown
            ):
                ledger = ClearLedger(active_rids=["a"])
                _step(ledger, ["a"], [16], 1, 1.0)
                other = (0.8, 10)
                scheduler = SimpleNamespace(
                    _clear_w_cpg={},
                    _clear_w_cpg_gamma={8: other},
                    _clear_w_cpg_trace_left=1,
                    _clear_ledger=ledger,
                    tp_rank=0,
                    _clear_build_token=1,
                    _clear_replay_packet=("sess", 1),
                )
                plan = self._plan({4: 0.0}, 0.0)
                plan._scheduler = scheduler
                policy._bind_round(scheduler, plan, [SimpleNamespace(rid="a")])
                a = self._tree()
                plan.begin_layer([a])
                if grown:
                    with patch.object(policy, "accept_ratio", return_value=1.0):
                        self.assertEqual(plan._choose_keep([a]), [a])
                    self._append(a, [0.125, 0.125, 0.0625, 0.0625])
                    plan.begin_layer([a])
                plan.stage_round_learning(("a",))
                self.assertEqual(scheduler._clear_w_cpg, {})
                rows = [SimpleNamespace(rid="a", status=status, draft_tokens=tokens)]
                if extra is not None:
                    rows.append(SimpleNamespace(rid="b", status=extra, draft_tokens=[]))
                batch = SimpleNamespace(
                    session_id="sess",
                    rpc_seq=1,
                    reqs=[SimpleNamespace(rid=row.rid) for row in rows],
                )
                reply = SimpleNamespace(reqs=rows)
                policy.settle_round_learning_reply(scheduler, batch, reply, complete)
                self.assertIsNone(scheduler._clear_learning_pending)
                self.assertEqual(scheduler._clear_w_cpg_gamma[8], other)
                if commit:
                    self.assertAlmostEqual(scheduler._clear_w_cpg_gamma[4][0], 13 / 15)
                    self.assertEqual(scheduler._clear_w_cpg_gamma[4][1], 1)
                    self.assertEqual(scheduler._clear_w_cpg[4].n, 1)
                    self.assertEqual(scheduler._clear_w_cpg_trace_left, 0)
                else:
                    self.assertNotIn(4, scheduler._clear_w_cpg_gamma)
                    self.assertEqual(scheduler._clear_w_cpg, {})
                ledger.mark_stop(1.05)
                ledger.mark_send(1.1)
                ledger.mark_post(1.2)
                record = _step(ledger, ["a"], [16], 2, 1.4)
                self.assertEqual(record["policy_estimator"], "w_cpg")
                self.assertIsNone(record["gain_ratio"])
                self.assertEqual(record["w_cpg_committed"], commit)
                self.assertEqual(record["draft_failure"], failure)
                self.assertNotIn("w_pgc_committed", record)
                if commit:
                    body = record["w_cpg"]
                    self.assertEqual(body["width"], 4)
                    self.assertEqual(body["before"], [1.0, 0.0, 0.0, 0])
                    self.assertAlmostEqual(body["after"][0], 13 / 15)
                    self.assertEqual(body["after"][3], 1)
                    self.assertEqual(
                        body["observations"], [["a", 2, 4, 0.5, 0.5, 0.0, 1.0, 2]]
                    )
                    self.assertEqual(body["pairs"], [[[0.5, 0.125], [0.25, 0.125]]])
                else:
                    self.assertNotIn("w_cpg", record)

    def _settle_one_grown_round(self, appended, existing):
        """One grown layer, a valid full reply, then the closed round's record."""
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 1.0)
        scheduler = SimpleNamespace(
            _clear_w_cpg={4: existing},
            _clear_w_cpg_gamma={4: (existing.gamma, existing.n)},
            _clear_w_cpg_trace_left=1,
            _clear_ledger=ledger,
            tp_rank=0,
            _clear_build_token=1,
            _clear_replay_packet=("sess", 1),
        )
        plan = self._plan({4: 0.0}, 0.0)
        plan._scheduler = scheduler
        policy._bind_round(scheduler, plan, [SimpleNamespace(rid="a")])
        a = self._tree()
        plan.begin_layer([a])
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a]), [a])
        self._append(a, appended)
        plan.begin_layer([a])
        plan.stage_round_learning(("a",))
        rows = [SimpleNamespace(rid="a", status="ok", draft_tokens=[7])]
        batch = SimpleNamespace(
            session_id="sess", rpc_seq=1, reqs=[SimpleNamespace(rid="a")]
        )
        policy.settle_round_learning_reply(
            scheduler, batch, SimpleNamespace(reqs=rows), True
        )
        self.assertIsNone(scheduler._clear_learning_pending)
        ledger.mark_stop(1.05)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        return scheduler, _step(ledger, ["a"], [16], 2, 1.4)

    def _history(self):
        history = policy.WidthPairs()
        history.observe(0.25, [(0.5, 0.0)], ledger_module.FORGET)
        history.gamma = history.solve()
        return history

    def test_non_finite_scores_skip_the_layer(self):
        scores = [0.5, 0.25, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625]
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                broken = scores[:5] + [bad] + scores[6:]
                self.assertIsNone(policy._child_observation(broken, 4, 1, 4, 1.0))
                # A bad score above the rebuilt layers does not matter.
                self.assertIsNotNone(
                    policy._child_observation(scores + [bad] * 4, 4, 1, 4, 1.0)
                )
        history = self._history()
        summary = history.summary()
        scheduler, record = self._settle_one_grown_round(
            [0.125, float("nan"), 0.0625, 0.0625], history
        )
        self.assertIs(scheduler._clear_w_cpg[4], history)
        self.assertEqual(history.summary(), summary)
        self.assertEqual(scheduler._clear_w_cpg_gamma[4], (history.gamma, 1))
        self.assertFalse(record["w_cpg_committed"])
        self.assertIsNone(record["draft_failure"])

    def test_failed_update_keeps_state_and_lets_settle_return(self):
        history = self._history()
        summary = history.summary()
        with (
            patch.object(
                policy, "_child_observation", side_effect=RuntimeError("boom")
            ),
            self.assertLogs(policy.logger, level="WARNING") as logs,
        ):
            scheduler, record = self._settle_one_grown_round(
                [0.125, 0.125, 0.0625, 0.0625], history
            )
        self.assertIn("W-CPG update skipped", logs.output[0])
        self.assertIs(scheduler._clear_w_cpg[4], history)
        self.assertEqual(scheduler._clear_w_cpg_trace_left, 1)
        self.assertEqual(history.summary(), summary)
        self.assertEqual(scheduler._clear_w_cpg_gamma[4], (history.gamma, 1))
        self.assertFalse(record["w_cpg_committed"])
        self.assertIsNone(record["draft_failure"])
        self.assertNotIn("w_cpg", record)

    def test_failure_while_building_the_record_keeps_state(self):
        history = self._history()
        summary = history.summary()
        with (
            patch.object(
                policy.WidthPairs, "summary", side_effect=[summary, RuntimeError("boom")]
            ),
            self.assertLogs(policy.logger, level="WARNING"),
        ):
            scheduler, record = self._settle_one_grown_round(
                [0.125, 0.125, 0.0625, 0.0625], history
            )
        self.assertIs(scheduler._clear_w_cpg[4], history)
        self.assertEqual(scheduler._clear_w_cpg_gamma[4], (history.gamma, 1))
        self.assertEqual(scheduler._clear_w_cpg_trace_left, 1)
        self.assertFalse(record["w_cpg_committed"])

    def test_commit_replaces_state_only_after_the_whole_fold(self):
        history = self._history()
        summary = history.summary()
        scheduler, record = self._settle_one_grown_round(
            [0.125, 0.125, 0.0625, 0.0625], history
        )
        self.assertIsNot(scheduler._clear_w_cpg[4], history)
        self.assertEqual(history.summary(), summary)
        self.assertEqual(scheduler._clear_w_cpg[4].n, 2)
        self.assertEqual(record["w_cpg"]["before"], summary)
        self.assertTrue(record["w_cpg_committed"])
        self.assertEqual(scheduler._clear_w_cpg_trace_left, 0)
        self.assertIn("pairs", record["w_cpg"])

    def test_plan_reads_the_actual_build_width_and_pin(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay

        req = SimpleNamespace(rid="a", origin_input_ids=[1] * 10, output_ids=[])
        scheduler = SimpleNamespace(_clear_w_cpg_gamma={4: (0.7, 9), 8: (0.8, 10)})
        with (
            patch.object(policy, "persistent_width", return_value=4),
            patch.object(policy, "_take_probe", return_value=None) as k_probe,
            patch.object(policy, "theta", return_value=1.0),
            patch.object(policy, "_time_for", return_value=1.0),
            patch.object(ledger_module, "predict_layer_ms", return_value=1.0),
            patch.object(replay, "_cached_build_width") as build,
        ):
            for width, kind, gamma in (
                (8, "superset", 0.8),
                (2, "probe_w", 1.0),
                (4, "ordinary", 0.7),
            ):
                build.return_value = width, kind
                plan = make_round(scheduler, [req])
                self.assertEqual(plan.width, width)
                self.assertEqual(plan.w_cpg_gamma, gamma)
                self.assertIsNone(plan.w_pgc)
            with patch.dict(os.environ, {"SGLANG_CLEAR_GAIN_RATIO": "1"}):
                self.assertEqual(make_round(scheduler, [req]).w_cpg_gamma, 1.0)
            with patch.dict(os.environ, {"SGLANG_CLEAR_LOCK_K": "4"}):
                self.assertIsNone(make_round(scheduler, [req]).w_cpg_gamma)
            k_probe.return_value = 8
            self.assertIsNone(make_round(scheduler, [req]).w_cpg_gamma)

    def test_target_regime_change_drops_width_history(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit

        greedy = {"verify_mode": "greedy"}
        rpd = {"verify_mode": "rpd", "rpd_tau": 0.4}
        for incoming, reset in ((rpd, True), (dict(greedy), False)):
            with self.subTest(incoming=incoming):
                bins = policy.WidthPairs()
                scheduler = SimpleNamespace(
                    _clear_target_header=greedy,
                    _clear_w_cpg={4: bins},
                    _clear_w_cpg_gamma={4: (0.7, 9)},
                )
                with patch.object(clear_tree_fit, "on_target_info"):
                    policy.on_external_event(
                        scheduler, SimpleNamespace(target_info=incoming)
                    )
                self.assertEqual(scheduler._clear_w_cpg, {} if reset else {4: bins})
                self.assertEqual(
                    scheduler._clear_w_cpg_gamma, {} if reset else {4: (0.7, 9)}
                )

    def test_late_header_still_drops_width_history_once(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit

        greedy = {"verify_mode": "greedy"}
        rpd = {"verify_mode": "rpd", "rpd_tau": 0.4}
        for previous, late, reset in (
            (greedy, rpd, True),
            (rpd, greedy, True),
            (rpd, dict(rpd, rpd_tau=0.2), True),
            (greedy, dict(greedy), False),
            (rpd, dict(rpd), False),
        ):
            with self.subTest(previous=previous, late=late):
                reset_policy()
                observe_accept("a", 1.0, 4.0)
                bins = policy.WidthPairs()
                scheduler = SimpleNamespace(
                    _clear_target_header=dict(previous),
                    _clear_ledger=None,
                    _clear_w_cpg={4: bins},
                    _clear_w_cpg_gamma={4: (0.7, 9)},
                )
                # The new session's first packet (CONTROL or STEP) has no header.
                policy.on_external_event(
                    scheduler, SimpleNamespace(target_info=None)
                )
                self.assertEqual(scheduler._clear_w_cpg, {4: bins})
                self.assertEqual(scheduler._clear_target_header, previous)
                if reset:
                    with self.assertLogs(policy.logger, level="INFO") as logs:
                        clear_tree_fit.on_target_info(scheduler, dict(late))
                else:
                    clear_tree_fit.on_target_info(scheduler, dict(late))
                self.assertEqual(scheduler._clear_target_header, late)
                self.assertEqual(scheduler._clear_w_cpg, {} if reset else {4: bins})
                self.assertEqual(
                    scheduler._clear_w_cpg_gamma, {} if reset else {4: (0.7, 9)}
                )
                # The default gamma path loses its pooled state the same way.
                if reset:
                    self.assertEqual(accept_ratio("a"), 1.0)
                    dropped = [
                        line for line in logs.output if "target verify changed" in line
                    ]
                    self.assertEqual(len(dropped), 1)
                else:
                    self.assertAlmostEqual(accept_ratio("a"), 4.0 / 7.0)
                # Later PREFILLs repeat the header: nothing is dropped again.
                scheduler._clear_w_cpg[8] = bins
                observe_accept("a", 1.0, 4.0)
                clear_tree_fit.on_target_info(scheduler, dict(late))
                self.assertEqual(scheduler._clear_w_cpg.get(8), bins)
                self.assertNotEqual(accept_ratio("a"), 1.0)

    def test_session_and_late_header_drop_once_for_one_switch(self):
        greedy = {"verify_mode": "greedy"}
        rpd = {"verify_mode": "rpd", "rpd_tau": 0.4}
        scheduler = SimpleNamespace(
            _clear_target_header=dict(greedy),
            _clear_ledger=None,
            _clear_w_cpg={},
            _clear_w_cpg_gamma={},
        )
        with self.assertLogs(policy.logger, level="INFO") as logs:
            self.assertTrue(policy.note_verify_regime(scheduler, rpd))
            # The same switch seen again, e.g. by on_target_info right after
            # on_external_event, while the stored header is still greedy.
            self.assertFalse(policy.note_verify_regime(scheduler, dict(rpd)))
        dropped = [line for line in logs.output if "target verify changed" in line]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(scheduler._clear_verify_regime, ("rpd", 0.4))
        # Missing or empty headers say nothing.
        for info in (None, {}):
            self.assertFalse(policy.note_verify_regime(scheduler, info))
        self.assertEqual(scheduler._clear_verify_regime, ("rpd", 0.4))
        # The first header ever only records its regime.
        fresh = SimpleNamespace(_clear_w_cpg={4: policy.WidthPairs()})
        self.assertFalse(policy.note_verify_regime(fresh, rpd))
        self.assertEqual(fresh._clear_verify_regime, ("rpd", 0.4))
        self.assertEqual(len(fresh._clear_w_cpg), 1)

    def test_settle_folds_one_layer_in_batch_order_not_rank_order(self):
        a = _rows_state([[0.5, 0.25, 0.125, 0.125]], "a", 16)
        b = _rows_state([[0.4, 0.3, 0.2, 0.1]], "b", 16)
        self._append(a, [0.25, 0.25, 0.0625, 0.0625])
        self._append(b, [0.15, 0.05, 0.05, 0.0])
        gamma = 0.8

        def fold(trees):
            pairs_w = policy.WidthPairs()
            for tree in trees:
                seen = policy._child_observation(
                    policy._path_scores(tree), 4, 1, 4, gamma
                )
                delta, pairs, _bound, _predicted = seen
                pairs_w.observe(delta, pairs, ledger_module.FORGET)
            pairs_w.gamma = min(1.0, pairs_w.solve())
            return pairs_w

        def real(pairs_w):
            return (
                [value * pairs_w.scale for value in pairs_w.sa]
                + [value * pairs_w.scale for value in pairs_w.sb]
                + [pairs_w.act * pairs_w.scale, pairs_w.gamma, pairs_w.n]
            )

        want = real(fold([a, b]))
        other = real(fold([b, a]))
        # FORGET < 1, so the order inside one layer does change the state.
        self.assertGreater(max(abs(x - y) for x, y in zip(want, other)), 1e-6)
        for bound, grown in (
            ([a, b], [(b, 1, 4), (a, 1, 4)]),  # a subgroup ranked b first
            ([a, b], [(a, 1, 4), (b, 1, 4)]),
            ([], [(a, 1, 4), (b, 1, 4)]),  # unbound: recording order
        ):
            with self.subTest(bound=[s.rid for s in bound], grown=[g[0].rid for g in grown]):
                plan = self._plan({4: 0.0}, 0.0, gamma)
                scheduler = SimpleNamespace(_clear_w_cpg={}, _clear_w_cpg_gamma={})
                plan._scheduler = scheduler
                plan.bind_states(bound)
                plan._w_cpg_grown = list(grown)
                plan._commit_w_cpg(None)
                got = real(scheduler._clear_w_cpg[4])
                for x, y in zip(got, want):
                    self.assertAlmostEqual(x, y, places=12)

    @staticmethod
    def _brute_child_gain(ordered, latest, k, gamma):
        """sum(gamma*a - b)+ with parents descending against window floors ascending."""
        window = ordered[:k]
        floors = [0.0] * (k - len(window)) + sorted(window)
        parents = sorted(latest, reverse=True)
        return sum(
            max(0.0, gamma * parent - floor) for parent, floor in zip(parents, floors)
        )

    @staticmethod
    def _random_trees(rng, size):
        trees = []
        for index in range(size):
            count = rng.randint(1, 24)
            ordered = sorted((rng.random() ** 2 for _ in range(count)), reverse=True)
            latest = rng.sample(ordered, min(4, count))
            trees.append(
                SimpleNamespace(
                    rid=f"r{index}",
                    prefix=rng.randint(8, 400),
                    ordered=ordered,
                    latest=latest,
                )
            )
        return trees

    def test_grow_choice_matches_brute_force_over_quoted_k(self):
        import random

        child_gain = self._brute_child_gain
        rng = random.Random(20261214)
        decided = {True: 0, False: 0}
        for trial in range(400):
            states = self._random_trees(rng, rng.choice((1, 2, 4)))
            eligible = [s for s in states if rng.random() < 0.8] or [states[0]]
            gamma = rng.uniform(0.3, 1.0)
            theta = rng.uniform(0.02, 0.3)
            layer_ms = rng.uniform(0.5, 6.0)
            times = {
                k: 4.0 + 0.2 * k + rng.uniform(0.0, 2.0)
                for k in policy.VERIFY_KS
                if rng.random() < 0.85
            } or {8: 6.0}
            ratios = {s.rid: rng.uniform(0.5, 1.0) for s in states}

            joint = {
                k: sum(ratios[s.rid] * sum(s.ordered[:k]) for s in states) - theta * t
                for k, t in times.items()
            }
            stop = max(joint.values())
            growing = [s for s in states if s in eligible]
            charge = theta * layer_ms
            value, best_k = max(
                (
                    base
                    + sum(
                        ratios[s.rid] * child_gain(s.ordered, s.latest, k, gamma)
                        for s in growing
                    )
                    - charge,
                    k,
                )
                for k, base in joint.items()
            )
            grows = value > stop
            decided[grows] += 1

            recorded = []
            with self.subTest(trial=trial), patch.object(
                policy,
                "accept_ratio",
                side_effect=lambda rid, _mass: ratios[rid],
            ):
                kept = select_continuing(
                    states,
                    eligible,
                    theta=theta,
                    verify_times=dict(times),
                    layer_cost=lambda *_: layer_ms,
                    kappa=None,
                    scores_for=lambda s: (None, list(s.ordered), list(s.latest)),
                    whole_batch=True,
                    w_cpg_gamma=gamma,
                    record_child_growth=lambda s, k: recorded.append((s.rid, k)),
                )
                if grows:
                    self.assertEqual([s.rid for s in kept], [s.rid for s in growing])
                    self.assertEqual(recorded, [(s.rid, best_k) for s in growing])
                else:
                    self.assertEqual(kept, [])
                    self.assertEqual(recorded, [])
        # Both outcomes are exercised.
        self.assertGreater(decided[True], 20)
        self.assertGreater(decided[False], 20)

    def test_group_choice_matches_brute_force_over_subsets(self):
        """SGLANG_CLEAR_GROUP_SELECT under W-CPG.

        With a layer cost a_m + beta_m * sum(ell) and kappa(m) = beta_m, the
        ranked prefix of each size m is the best subset of that size, so the
        rule must pick the best (value, K, m) over every non-empty subset of
        the growing requests. Sizes without a layer cost are skipped; if none
        has one, the whole group is priced at the fallback layer time, or the
        rule reports None without it.
        """
        import itertools
        import random

        child_gain = self._brute_child_gain
        rng = random.Random(20261215)
        decided = {"grow": 0, "stop": 0, "fallback": 0, "none": 0, "subset": 0}
        for trial in range(400):
            states = self._random_trees(rng, rng.choice((2, 3, 4)))
            growing = [s for s in states if rng.random() < 0.85]
            if len(growing) < 2:
                growing = states[:2]
            gamma = rng.uniform(0.3, 1.0)
            theta = rng.uniform(0.02, 0.3)
            times = {
                k: 4.0 + 0.2 * k + rng.uniform(0.0, 2.0)
                for k in policy.VERIFY_KS
                if rng.random() < 0.85
            } or {8: 6.0}
            ratios = {s.rid: rng.uniform(0.5, 1.0) for s in states}
            sizes = range(1, len(growing) + 1)
            intercept = {m: rng.uniform(0.5, 4.0) + 0.3 * m for m in sizes}
            if rng.random() < 0.5:
                beta = rng.uniform(0.0, 0.004)
                slopes = {m: beta for m in sizes}
                kappa = beta
            else:
                slopes = {m: rng.uniform(0.0, 0.004) for m in sizes}
                kappa = slopes.__getitem__
            if trial % 10 == 0:
                unpriced = set(sizes)
            else:
                unpriced = {m for m in sizes if rng.random() < 0.15}
            fallback = None if rng.random() < 0.5 else rng.uniform(0.5, 6.0)

            def layer_cost(m, sum_ell, unpriced=unpriced, slopes=slopes, intercept=intercept):
                if m in unpriced:
                    return None
                return intercept[m] + slopes[m] * sum_ell

            gains = {
                (s.rid, k): ratios[s.rid] * child_gain(s.ordered, s.latest, k, gamma)
                for s in growing
                for k in times
            }
            joint = {
                k: sum(ratios[s.rid] * sum(s.ordered[:k]) for s in states) - theta * t
                for k, t in times.items()
            }
            stop = max(joint.values())
            best = None
            for m in sizes:
                if m in unpriced:
                    continue
                for subset in itertools.combinations(growing, m):
                    cost = layer_cost(m, sum(s.prefix for s in subset))
                    for k, base in joint.items():
                        value = (
                            base
                            + sum(gains[(s.rid, k)] for s in subset)
                            - theta * cost
                        )
                        choice = (value, k, m)
                        if best is None or choice > best[0]:
                            best = (choice, subset)
            if best is None and fallback is None:
                want, want_k = None, None
                decided["none"] += 1
            elif best is None:
                value, want_k = max(
                    (
                        base
                        + sum(gains[(s.rid, k)] for s in growing)
                        - theta * fallback,
                        k,
                    )
                    for k, base in joint.items()
                )
                want = list(growing) if value > stop else []
                decided["fallback"] += 1
            else:
                (value, want_k, _m), subset = best
                want = list(subset) if value > stop else []
                if want and len(want) < len(growing):
                    decided["subset"] += 1
            if want is not None:
                decided["grow" if want else "stop"] += 1

            recorded = []
            with self.subTest(trial=trial), patch.object(
                policy,
                "accept_ratio",
                side_effect=lambda rid, _mass: ratios[rid],
            ):
                kept = select_continuing(
                    states,
                    growing,
                    theta=theta,
                    verify_times=dict(times),
                    layer_cost=layer_cost,
                    kappa=kappa,
                    scores_for=lambda s: (None, list(s.ordered), list(s.latest)),
                    whole_batch=False,
                    fallback_layer_ms=fallback,
                    w_cpg_gamma=gamma,
                    record_child_growth=lambda s, k: recorded.append((s.rid, k)),
                )
                if want is None:
                    self.assertIsNone(kept)
                    self.assertEqual(recorded, [])
                elif want:
                    self.assertEqual(
                        sorted(s.rid for s in kept), sorted(s.rid for s in want)
                    )
                    # One record per kept tree, in the order it was kept.
                    self.assertEqual(recorded, [(s.rid, want_k) for s in kept])
                else:
                    self.assertEqual(kept, [])
                    self.assertEqual(recorded, [])
        # Every branch is exercised, including a strict subgroup.
        for outcome in ("grow", "stop", "fallback", "none", "subset"):
            self.assertGreater(decided[outcome], 0, outcome)
        self.assertGreater(decided["grow"], 20)
        self.assertGreater(decided["stop"], 20)

    def test_abandoned_attempt_rolls_back_the_grown_layers(self):
        a = self._tree()
        plan = self._plan({4: 0.0}, 0.0)
        learning = policy.snapshot_round_learning(plan)
        with patch.object(policy, "accept_ratio", return_value=1.0):
            self.assertEqual(plan._choose_keep([a]), [a])
        self.assertEqual(len(plan._w_cpg_grown), 1)
        policy.restore_round_learning(plan, learning)
        self.assertEqual(plan._w_cpg_grown, [])
        self.assertEqual(plan.w_cpg_gamma, 1.0)


class TestWCPGWidthAcceptance(CustomTestCase):
    def setUp(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "test_sglang_liujg/clear_tree/validate/_template/tools/check_wcpg_widths.py"
        )
        self.check = runpy.run_path(str(path))["check_widths"]

    @staticmethod
    def _round(
        rpc, width, *, eligibility="eligible", kind="ordinary", rid="r", excluded=False
    ):
        return {
            "rpc_seq": rpc,
            "session_id": "s",
            "rids": [rid],
            "b": 4,
            "w": width,
            "w_kind": kind,
            "w_cpg_eligibility": eligibility,
            "policy_estimator": "none",
            "excluded": excluded,
        }

    @classmethod
    def _commit(cls, rpc, width, *, before=None, gamma=0.8, **kwargs):
        record = cls._round(rpc, width, **kwargs)
        if before is None:
            before = [1, 0, 0, 0]
        record.update(
            policy_estimator="w_cpg",
            w_cpg_committed=True,
            w_cpg={
                "width": width,
                "before": before,
                "after": [gamma, 0.3, 0.5, before[3] + 1],
                "observations": [
                    [record["rids"][0], 2, 8, 0.5, 0.4, 0.3, before[0], 1]
                ],
            },
        )
        return record

    def test_another_width_cannot_hide_missing_or_stalled_learning(self):
        narrow = self._commit(1, 4)
        wider = self._commit(2, 8, kind="superset")
        missing = self._round(3, 8, kind="superset")
        for rounds in ([narrow, missing], [narrow, wider, missing]):
            with self.subTest(rounds=len(rounds)):
                report = self.check(rounds, {"r"})
                self.assertFalse(report["passed"])
                self.assertEqual(report["eligible_widths"], [4, 8])
                self.assertIn(
                    "W=8: eligible superset round did not commit", report["errors"][0]
                )

    def test_only_actual_eligible_widths_must_commit(self):
        narrow = self._commit(1, 4)
        wider = self._commit(2, 8, kind="probe_w", gamma=0.9)
        skipped = self._round(3, 16, kind="superset", eligibility="tau")
        report = self.check([narrow, wider, skipped], {"r"})
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(report["eligible_widths"], [4, 8])
        self.assertEqual(report["by_width"][4]["after"][0], 0.8)
        self.assertEqual(report["by_width"][8]["after"][0], 0.9)
        self.assertEqual(report["by_width"][8]["by_kind"]["probe_w"]["committed"], 1)
        self.assertEqual(report["by_width"][16]["skips"], {"tau": 1})

    def test_nonformal_and_excluded_commits_bridge_state_but_not_coverage(self):
        warm = self._commit(1, 8, rid="warm")
        first = self._commit(2, 8, before=warm["w_cpg"]["after"])
        excluded = self._commit(3, 8, before=first["w_cpg"]["after"], excluded=True)
        last = self._commit(4, 8, before=excluded["w_cpg"]["after"])
        report = self.check([warm, first, excluded, last], {"r"})
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(report["by_width"][8]["committed"], 2)
        self.assertEqual(report["by_width"][8]["before"][3], 1)
        self.assertEqual(report["by_width"][8]["after"][3], 4)
        self.assertFalse(self.check([warm, first, last], {"r"})["passed"])
        self.assertFalse(self.check([warm, excluded], {"r"})["passed"])


class TestTop1Continuation(CustomTestCase):
    def test_paired_gain_matches_topk_merge(self):
        for old, latest in (
            ([0.9, 0.7, 0.5, 0.3, 0.1], [0.7, 0.3, 0.1]),
            ([0.6, 0.4, 0.4, 0.4, 0.2], [0.4, 0.4, 0.2]),
        ):
            for k in (1, 2, 4, 8):
                for p in (0.3, 0.8, 1.0):
                    with self.subTest(old=old, k=k, p=p):
                        merged = sorted(old + [p * a for a in latest], reverse=True)
                        self.assertAlmostEqual(
                            policy._paired_marginal_for(old, latest, k, p),
                            sum(merged[:k]) - sum(old[:k]),
                        )

    def test_joint_and_fallback_use_the_same_gain_without_gamma(self):
        plan = _value_plan()
        plan.top1_ema = policy.Top1EMA(0.8)
        state = _score_state([0.6, 0.3])
        plan.bind_states([state])
        with (
            patch.object(policy, "gain_ratio", side_effect=AssertionError),
            patch.object(policy, "accept_ratio", return_value=1.0),
            patch.object(policy, "VERIFY_KS", [2, 4, 8]),
            patch.object(
                plan, "_quoted", side_effect=lambda k: {2: 0.0, 4: 0.15}.get(k)
            ),
        ):
            plan.begin_layer([state])
            for layer_ms, expected in ((0.5, True), (0.6, False)):
                plan.layer_ms = layer_ms
                with patch.object(plan, "_layer_cost", return_value=layer_ms):
                    joint = plan._choose_keep([state])
                with patch.object(plan, "_layer_cost", return_value=None):
                    fallback = plan._choose_keep([state])
                self.assertEqual(joint, [state] if expected else [])
                self.assertEqual(fallback, joint)

    def test_samples_once_at_maximum_priced_k_with_stable_ties(self):
        plan = _value_plan()
        plan.top1_ema = policy.Top1EMA(0.5)
        plan._top1_trace = []
        state = _rows_state([[0.8, 0.2, 0.15, 0.1], [0.6, 0.2, 0.2, 0.06]], "a", 4)
        plan.bind_states([state])
        plan.begin_layer([state])
        with (
            patch.object(policy, "VERIFY_KS", [2, 4, 8]),
            patch.object(plan, "_quoted", side_effect=lambda k: 0.0 if k < 8 else None),
            patch.object(plan, "_layer_cost", return_value=0.0),
            patch.object(policy, "accept_ratio", return_value=1.0),
        ):
            self.assertEqual(plan._choose_keep([state]), [state])
        plan.observe_top1(state, torch.tensor([0.3, 0.7, 0.99, 0.99]))
        self.assertEqual(plan._top1_trace[0]["quoted_ks"], (2, 4))
        beta = 999 / 1001
        self.assertEqual(plan.top1_ema.samples, 2)
        self.assertAlmostEqual(
            plan.top1_ema.p, beta * (beta * 0.5 + (1 - beta) * 0.3) + (1 - beta) * 0.7
        )

    def test_parent_columns_match_stable_full_tree_sort(self):
        for older, latest in (
            ([], [0.3, 0.5, 0.2, 0.5]),
            ([0.58, 0.12, 0.09, 0.08], [0.19, 0.12, 0.12, 0.07]),
            ([0.7, 0.6, 0.55, 0.4], [0.05, 0.15, 0.1, 0.2]),
            ([0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]),
        ):
            scores = older + latest
            ordered = sorted(scores, reverse=True)
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            for k in range(1, len(scores) + 2):
                with self.subTest(older=older, latest=latest, k=k):
                    expected = sorted(
                        i - len(older) for i in ranked[:k] if i >= len(older)
                    )
                    self.assertEqual(
                        list(policy._top1_parent_cols(scores, ordered, latest, k)),
                        expected,
                    )

    def test_top1_converts_noncontiguous_row_once_and_only_with_samples(self):
        plan = _value_plan()
        plan.top1_ema = policy.Top1EMA(0.5)
        plan._top1_trace = []
        state = _rows_state([[0.8, 0.5, 0.12, 0.04], [0.44, 0.2, 0.1, 0.06]], "a", 4)
        row = torch.tensor([[0.3, 0.9], [0.7, 0.1], [0.55, 0.2], [0.6, 0.3]])[:, 0]
        self.assertFalse(row.is_contiguous())
        top1 = Mock(wraps=row)

        plan._top1_k = 2
        plan.observe_top1(state, top1)
        top1.tolist.assert_not_called()
        self.assertEqual(plan.top1_ema, policy.Top1EMA(0.5))
        self.assertEqual(plan._top1_trace[0]["parents"], [])

        plan._top1_k = 4
        plan.observe_top1(state, top1)
        top1.tolist.assert_called_once_with()
        p = 0.5
        for col in (0, 1):
            p += (1 - policy.TOP1_EMA_DECAY) * (float(row[col]) - p)
        self.assertEqual(plan.top1_ema, policy.Top1EMA(p, 2))
        self.assertEqual(
            plan._top1_trace[1]["parents"], [(0, float(row[0])), (1, float(row[1]))]
        )

    def setUp(self):
        env = patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"})
        env.start()
        self.addCleanup(env.stop)
        reset_policy()
        self.addCleanup(reset_policy)

    def _opened(self, trace_rounds=0, ema=policy.Top1EMA(0.7, 12)):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 1.0)
        sched = SimpleNamespace(
            _clear_ledger=ledger,
            tp_rank=0,
            _clear_build_token=1,
            _clear_replay_packet=("sess", 1),
            _clear_top1_ema=ema,
            _clear_top1_trace_left=trace_rounds,
        )
        plan = _value_plan()
        plan._scheduler = sched
        plan.top1_ema = ema
        policy._bind_round(sched, plan, [SimpleNamespace(rid="a")])
        return sched, plan

    def _close(self, ledger):
        ledger.mark_stop(1.05)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        return _step(ledger, ["a"], [16], 2, 1.4)

    def test_top1_round_does_not_report_legacy_gamma(self):
        sched, plan = self._opened(trace_rounds=1)
        ledger = sched._clear_ledger
        self.assertEqual(ledger.open.policy_estimator, "top1_ema")
        plan.stage_round_learning(("a",))
        self.assertIsNone(ledger.open.top1_ema)
        batch = SimpleNamespace(session_id="sess", rpc_seq=1)
        reply = SimpleNamespace(
            reqs=[SimpleNamespace(rid="a", status="ok", draft_tokens=[7])]
        )
        policy.settle_round_learning_reply(sched, batch, reply, reply_completed=True)
        self.assertIsNone(sched._clear_learning_pending)
        with patch.object(ledger_module, "_gain_ratio", side_effect=AssertionError):
            record = self._close(ledger)
        self.assertIsNone(record["gain_ratio"])
        self.assertTrue(record["top1_ema_committed"])
        self.assertEqual(record["top1_ema_p"], 0.7)
        self.assertEqual(record["top1_ema_samples"], 12)
        self.assertNotIn("top1_ema_trace", record)
        self.assertEqual(sched._clear_top1_trace_left, 1)

    def test_tau_rebuild_clears_round_ema_but_not_the_process_ema(self):
        req = SimpleNamespace(rid="a")
        for partial, prior, estimator, kind in (
            (False, "top1_ema", "none", "full_tau"),
            (True, "top1_ema", "mixed", "partial_tau"),
            (True, "w_pgc", "mixed", "partial_tau"),
            (True, "gamma", "mixed", "partial_tau"),
            (True, "none", "none", "partial_tau"),
        ):
            with self.subTest(partial=partial, prior=prior):
                ema = policy.Top1EMA(0.7, 12) if prior == "top1_ema" else None
                sched, plan = self._opened(ema=ema)
                if prior == "top1_ema":
                    plan.commit_round_learning()
                    plan.top1_ema = policy.Top1EMA(0.9, 20)
                elif prior == "w_pgc":
                    sched._clear_w_pgc = {8: policy.WidthGain()}
                    plan.w_pgc = plan.w_pgc_before = sched._clear_w_pgc[8]
                    policy._bind_round(sched, plan, [req])
                    plan.w_pgc = policy.WidthGain(1.0, 5.0, 10)
                elif prior == "none":
                    plan.use_tau = True
                    policy._bind_round(sched, plan, [req])
                self.assertEqual(sched._clear_ledger.open.policy_estimator, prior)
                tau = _value_plan()
                tau.use_tau = True
                with patch.object(policy, "make_fallback_round", return_value=tau):
                    policy.install_fallback_plan(sched, [req], partial=partial)
                    policy.attach_round(sched, [req])
                record = self._close(sched._clear_ledger)
                self.assertEqual(record["policy_estimator"], estimator)
                self.assertEqual(record["draft_fallback"], kind)
                self.assertIn("fallback", record["exclude_reason"])
                self.assertFalse(record["top1_ema_committed"])
                self.assertNotIn("top1_ema_p", record)
                self.assertNotIn("top1_ema_samples", record)
                if estimator == "mixed":
                    self.assertIsNone(record["gain_ratio"])
                else:
                    self.assertIsInstance(record["gain_ratio"], float)
                self.assertEqual(sched._clear_top1_ema, ema)
                if prior == "w_pgc":
                    self.assertEqual(sched._clear_w_pgc, {8: policy.WidthGain()})
                    self.assertNotIn("w_pgc", record)

    def test_draft_failure_excludes_round_without_target_fallback_report(self):
        for reason in ("draft_build_failed", "draft_reply_failed"):
            with self.subTest(reason=reason):
                sched, plan = self._opened(trace_rounds=1)
                if reason == "draft_build_failed":
                    ledger_module.mark_draft_failure(sched, reason)
                else:
                    plan._top1_k = 2
                    plan._top1_quoted_ks = (2,)
                    plan.observe_top1(_score_state([0.6, 0.5]), torch.full((8,), 0.9))
                    self.assertEqual(plan.top1_ema.samples, 14)
                    plan.stage_round_learning(("a",))
                    batch = SimpleNamespace(session_id="sess", rpc_seq=1)
                    policy.settle_round_learning_reply(
                        sched, batch, None, reply_completed=False
                    )
                record = self._close(sched._clear_ledger)
                self.assertTrue(record["excluded"])
                self.assertEqual(record["draft_failure"], reason)
                self.assertIn(reason, record["exclude_reason"])
                self.assertNotIn("target_fallback", record["exclude_reason"])
                self.assertFalse(record["top1_ema_committed"])
                self.assertNotIn("top1_ema_samples", record)
                self.assertEqual(sched._clear_top1_ema, policy.Top1EMA(0.7, 12))
                self.assertEqual(sched._clear_top1_trace_left, 1)

    def test_published_estimator_is_not_borrowed_from_the_next_round(self):
        sched, plan = self._opened()
        ledger = sched._clear_ledger
        plan.commit_round_learning()
        ledger.mark_stop(1.05)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.on_packet("step", ["a"], "sess", 2, [16], 8, now=1.4, defer=True)
        policy._bind_round(sched, _value_plan(), [SimpleNamespace(rid="a")])
        record = ledger.run_deferred()
        self.assertEqual(record["policy_estimator"], "top1_ema")
        self.assertEqual(record["top1_ema_samples"], 12)
        self.assertEqual(ledger.open.policy_estimator, "gamma")
        self.assertFalse(ledger.open.top1_ema_committed)

    def test_trace_replays_committed_samples_and_its_capture_is_not_timed(self):
        sched, plan = self._opened(trace_rounds=1)
        ledger = sched._clear_ledger
        first = _rows_state([[0.6, 0.3, 0.1, 0, 0, 0, 0, 0]], "a", 16)
        second = _rows_state(
            [[0.6, 0.3, 0.1, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0, 0, 0]], "a", 16
        )
        backup = policy.snapshot_round_learning(plan)
        plan._top1_k = 2
        plan.observe_top1(first, torch.full((8,), 0.99))
        policy.restore_round_learning(plan, backup)
        ledger_module.mark_round_fallback(sched, "lookahead_retry")
        plan._top1_k = 2
        plan._top1_quoted_ks = (2,)
        previous_ms = ledger.open.policy_grow_ms
        with patch.object(
            ledger_module.time, "perf_counter", side_effect=[2.0, 2.005]
        ) as clock:
            plan.observe_top1(
                first, torch.tensor([0.4, 0.8] + [0.5] * 6, dtype=torch.float64)
            )
        self.assertEqual(clock.call_count, 2)
        self.assertAlmostEqual(ledger.open.policy_grow_ms - previous_ms, 5.0)
        self.assertAlmostEqual(ledger.open.policy_ms, ledger.open.policy_grow_ms)
        plan._top1_k = 3
        plan._top1_quoted_ks = (2, 3)
        plan.observe_top1(second, torch.tensor([0.3, 0.6] + [0.5] * 6))
        plan.commit_round_learning()
        record = json.loads(json.dumps(self._close(ledger)))
        self.assertEqual(sched._clear_top1_trace_left, 0)
        self.assertEqual(record["draft_fallback"], "lookahead_retry")
        self.assertEqual(record["top1_ema_samples"], 16)
        self.assertEqual(record["top1_ema_trace"][0]["parents"], [[0, 0.4], [1, 0.8]])
        self.assertEqual(len(record["top1_ema_trace"]), 2)
        next_plan = _value_plan()
        next_plan.top1_ema = sched._clear_top1_ema
        policy._bind_round(sched, next_plan, [SimpleNamespace(rid="a")])
        self.assertIsNone(next_plan._top1_trace)

        script = (
            Path(__file__).resolve().parents[4]
            / ".cursor/skills/clear-tree-e2e-validation/scripts/accept_logs.py"
        )
        check = runpy.run_path(str(script))["check_ema_round"]
        self.assertTrue(check(record))
        first_row, last_row = record["top1_ema_trace"]
        one_parent = last_row["parents"][:1]
        p, n = last_row["before"]
        p += (1 - policy.TOP1_EMA_DECAY) * (one_parent[0][1] - p)
        smaller_k = dict(last_row, k=2, parents=one_parent, after=[p, n + 1])
        with self.assertRaisesRegex(ValueError, "largest quoted K"):
            check(
                dict(
                    record,
                    top1_ema_trace=[first_row, smaller_k],
                    top1_ema_p=p,
                    top1_ema_samples=n + 1,
                )
            )
        for corrupted in (
            dict(record, k_mode="tau"),
            dict(record, top1_ema_samples=17),
            dict(record, top1_ema_committed=False),
        ):
            with self.assertRaises(ValueError):
                check(corrupted)
        for parents in ([[0, 0.4]], [[0, 0.4], [0, 0.8]], [[0, 0.41], [1, 0.8]]):
            corrupted = dict(
                record,
                top1_ema_trace=[
                    dict(record["top1_ema_trace"][0], parents=parents),
                    record["top1_ema_trace"][1],
                ],
            )
            with self.assertRaises(ValueError):
                check(corrupted)
        for estimator, kind, k_mode in (
            ("none", None, "tau"),
            ("none", "full_tau", "fallback"),
            ("none", "partial_tau", "probe"),
            ("mixed", "partial_tau", "value"),
        ):
            clean = dict(
                policy_estimator=estimator,
                draft_fallback=kind,
                k_mode=k_mode,
                top1_ema_committed=False,
                gain_ratio=None if estimator == "mixed" else 0.8,
                excluded=kind is not None,
                exclude_reason=["fallback"] if kind else [],
            )
            self.assertFalse(check(clean))
            with self.assertRaisesRegex(ValueError, "carries EMA data"):
                check(dict(clean, top1_ema_p=0.7, top1_ema_samples=12))

    def test_strict_ema_checks_prefit_even_before_latest_fit_generation(self):
        script = (
            Path(__file__).resolve().parents[4]
            / ".cursor/skills/clear-tree-e2e-validation/scripts/accept_logs.py"
        )
        report = runpy.run_path(str(script))["server_report"]
        clean = dict(
            rpc_seq=2,
            rids=["a"],
            prefit=None,
            k_mode="tau",
            policy_estimator="none",
            draft_fallback=None,
            excluded=False,
            exclude_reason=[],
            top1_ema_committed=False,
            gain_ratio=0.8,
        )
        prefit = dict(clean, rpc_seq=1, prefit={"phase": "keep"}, k_mode="prefit")
        bad_prefit = dict(
            prefit, top1_ema_committed=True, top1_ema_p=0.8, top1_ema_samples=1
        )
        stamp = "[2026-01-01 00:00:00] "

        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            path = Path(directory) / "draft.log"
            for before_fit in (prefit, bad_prefit):
                path.write_text(
                    stamp
                    + "[CLEAR ledger d_round] "
                    + json.dumps(before_fit)
                    + "\n"
                    + stamp
                    + "[CLEAR] wrote fit file\n"
                    + stamp
                    + "[CLEAR ledger d_round] "
                    + json.dumps(clean)
                    + "\n"
                )
                report(path, "draft")
                if before_fit is bad_prefit:
                    with self.assertRaisesRegex(
                        SystemExit, "rpc_seq=1: prefit round used or committed EMA"
                    ):
                        report(path, "draft", check_ema="summary")
                else:
                    report(path, "draft", check_ema="summary")


class TestAblationLogs(CustomTestCase):
    """Log-only fields: ``gain_obs``, ``bonus_ready_rids`` and ``w_kind``."""

    def setUp(self):
        env = patch.dict(os.environ, {"SGLANG_CLEAR_LEDGER": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SGLANG_CLEAR_GAIN_RATIO", None)
        reset_policy()
        self.addCleanup(reset_policy)

    @staticmethod
    def _two_layers(plan, between=None):
        state = _rows_state([[0.4, 0.2, 0.1, 0.05, 0, 0, 0, 0]], "live", 4)
        plan.bind_states([state])
        plan.begin_layer([state])
        snapshot = between(plan) if between is not None else None
        state.weight = torch.cat(
            [state.weight, torch.tensor([[0.2, 0.1, 0, 0, 0, 0, 0, 0]])], dim=0
        )
        state.depth = 2
        plan.begin_layer([state])
        return snapshot

    def test_gain_obs_records_the_bound_the_actual_and_the_ratio(self):
        plan = _value_plan()
        self._two_layers(plan)
        rows = plan._gain_obs["live"]
        self.assertEqual(len(rows), 1)
        depth, raw, actual, ratio = rows[0]
        self.assertEqual(depth, 2)
        self.assertAlmostEqual(raw, 0.75, places=5)
        self.assertAlmostEqual(actual, 0.3, places=5)
        self.assertAlmostEqual(ratio, 1.0)

    def test_abandoned_attempt_rolls_back_gain_obs(self):
        plan = _value_plan()
        snapshot = self._two_layers(plan, between=policy.snapshot_round_learning)
        self.assertTrue(plan._gain_obs)
        policy.restore_round_learning(plan, snapshot)
        self.assertEqual(plan._gain_obs, {})

    def test_rid_detail_passes_gain_obs_through(self):
        rows = [[2, 0.75, 0.3, 1.0]]
        detail = {
            "ordered": [0.5],
            "depth": 1,
            "scores": [0.5],
            "width": 1,
            "gain_obs": rows,
        }
        out = ledger_module._rid_detail(detail, 0, None)
        self.assertEqual(out["gain_obs"], rows)

    def _closed(self, between):
        ledger = ClearLedger(active_rids=["a"])
        _step(ledger, ["a"], [16], 1, 1.0)
        between(ledger)
        ledger.mark_stop(1.0)
        ledger.mark_send(1.1)
        ledger.mark_post(1.2)
        ledger.note_idle()
        return _step(ledger, ["a"], [16], 2, 1.4)

    def test_bonus_ready_and_hit_share_the_round(self):
        def notes(ledger):
            ledger.note_bonus_ready("a")
            ledger.note_bonus_hit("a")

        record = self._closed(notes)
        self.assertEqual(record["bonus_ready_rids"], ["a"])
        self.assertEqual(record["bonus_hit_rids"], ["a"])

    def test_consume_notes_a_request_with_guesses(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_lease import (
            consume_clear_tree_lease,
        )

        sched = SimpleNamespace()
        ready = SimpleNamespace(rid="a", opt_bonus_guesses=[object()])
        bare = SimpleNamespace(rid="b", opt_bonus_guesses=None)
        with patch.object(ledger_module, "note_bonus_ready") as note:
            consume_clear_tree_lease(sched, ready)
            consume_clear_tree_lease(sched, bare)
        note.assert_called_once_with(sched, ready)

    def test_w_kind_follows_the_bound_plan(self):
        def choose(ledger):
            sched = SimpleNamespace(
                _clear_ledger=ledger,
                _clear_round_plan=SimpleNamespace(replay_kind="superset"),
            )
            policy.remember_choice(sched, 8, 16)

        record = self._closed(choose)
        self.assertEqual(record["w_kind"], "superset")
        self.assertEqual(record["w"], 16)
        self.assertIsNone(record["width_kv"])

    def test_width_kv_follows_the_bound_plan(self):
        # Pass-through only: d_round copies the bound plan's width_kv. It does
        # not check how make_round computes it, nor the verify kv_bucket.
        def choose(ledger):
            sched = SimpleNamespace(
                _clear_ledger=ledger,
                _clear_round_plan=SimpleNamespace(
                    replay_kind="ordinary", width_kv=256
                ),
            )
            policy.remember_choice(sched, 32, 8)

        record = self._closed(choose)
        self.assertEqual(record["width_kv"], 256)
        self.assertEqual(record["w"], 8)


if __name__ == "__main__":
    unittest.main()
