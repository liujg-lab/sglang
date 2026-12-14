"""CPU checks for ClearTree H + Q prefit.

These tests stay on the protocol, the ledger split, and the fit file.
They do not start a server.
"""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import torch
import zmq

from sglang.srt.speculative.clear_tree_remote import clear_tree_fit as fit
from sglang.srt.speculative.clear_tree_remote import clear_tree_ledger as ledger_module
from sglang.srt.speculative.clear_tree_remote import clear_tree_policy as policy
from sglang.srt.speculative.clear_tree_remote import clear_tree_prefit as prefit
from sglang.srt.speculative.clear_tree_remote import clear_tree_transport as transport
from sglang.srt.speculative.clear_tree_remote.clear_tree_config import ClearTreeConfig
from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
    ClearLedger,
    _new_layer_model,
    complete_verify_report,
    note_packet,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import (
    ClearTreeState,
    finish,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
    keep_by_net_benefit,
    make_round,
    remember_choice,
    reset_policy,
    select_k,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
    ClearAction,
    ClearBatchReply,
    ClearBatchRequest,
    ClearDraftRequest,
    clear_batch_reply,
    attach_verify_report,
    parse_target_info,
)
from sglang.test.ci.ci_register import register_cpu_ci

try:
    from sglang.test.test_utils import CustomTestCase
except Exception:
    CustomTestCase = unittest.TestCase

register_cpu_ci(est_time=15, suite="stage-a-test-cpu")



def _layer_points(count=None):
    """Prefit layer samples on one line, enough to fill a layer cell.

    The line rises 20x across the prefixes: the long-prefix end is far above
    1.5x the median but on the fit, so the spike filter keeps every point.
    """
    total = fit._LAYER_CELL_SAMPLES if count is None else int(count)
    return [(4.0 * step, 0.6 + 0.4 * step) for step in range(1, total + 1)]

class _Sock:
    def __init__(self, *responses):
        self.recv_multipart = Mock(side_effect=list(responses))
        self.setsockopt = Mock()
        self.send_multipart = Mock()


def _reply(session, rpc):
    batch = ClearBatchReply(session_id=session, rpc_seq=rpc)
    return transport._pack_reply(batch)


def _begin_scan(scheduler, run, session="s"):
    """Open a run the way CONTROL.begin does, so sampling has a registered group."""
    scheduler.sr_session_id = session
    plan = fit.draft_plan(scheduler)
    status = fit.begin_prefit(scheduler, run, plan.fingerprint, session, 0)
    if status.get("reason") != "begun":
        raise AssertionError(status)
    return status


def _args():
    return SimpleNamespace(
        host="0.0.0.0",
        port=30000,
        clear_tree_max_depth=8,
        clear_tree_ks=[2, 4, 8, 16, 32, 64],
        clear_tree_widths=[2, 4, 8, 16, 32, 64],
        clear_tree_width=8,
        max_running_requests=4,
        device="cpu",
        model_path="draft-model",
        served_model_name="draft-model",
        dtype="auto",
        quantization=None,
        page_size=1,
    )


class _Thread:
    def __init__(self, target, name, daemon):
        self.target = target
        self.name = name
        self.daemon = daemon
        self._alive = False

    def start(self):
        self._alive = True

    def is_alive(self):
        return self._alive


class ClearTreeFitProtocolTest(CustomTestCase):
    def test_residence_and_fit_ready_round_trip(self):
        request = ClearBatchRequest(
            session_id="s",
            rpc_seq=2,
            action=ClearAction.STEP,
            target_residence_ns=20,
            target_residence_rpc_seq=1,
            target_queued=False,
            target_info={"backend": "cpu", "tp": 1, "extra": "drop", "device": 1.5},
        )
        decoded = ClearBatchRequest.from_dict(request.to_dict())
        self.assertEqual(decoded.target_residence_ns, 20)
        self.assertEqual(decoded.target_residence_rpc_seq, 1)
        self.assertFalse(decoded.target_queued)
        shaped = ClearBatchRequest(
            session_id="s",
            rpc_seq=3,
            action=ClearAction.STEP,
            target_verify_rpc_seq=2,
            target_verify_b=1,
            target_verify_k=16,
            target_verify_bucket=512,
            target_verify_fallback=False,
            target_verify_path="graph",
        )
        shaped_wire = shaped.to_dict()
        self.assertEqual(shaped_wire["target_verify_k"], 16)
        self.assertEqual(shaped_wire["target_verify_path"], "graph")
        decoded_shape = ClearBatchRequest.from_dict(shaped_wire)
        self.assertEqual(decoded_shape.target_verify_rpc_seq, 2)
        self.assertEqual(decoded_shape.target_verify_b, 1)
        self.assertEqual(decoded_shape.target_verify_bucket, 512)
        self.assertFalse(decoded_shape.target_verify_fallback)
        self.assertEqual(decoded_shape.target_verify_path, "graph")
        dropped_shape = ClearBatchRequest.from_dict(
            {
                "session_id": "s",
                "rpc_seq": 3,
                "action": "step",
                "target_verify_rpc_seq": 1.5,
                "target_verify_b": True,
                "target_verify_fallback": "no",
            }
        )
        self.assertIsNone(dropped_shape.target_verify_rpc_seq)
        self.assertIsNone(dropped_shape.target_verify_b)
        self.assertIsNone(dropped_shape.target_verify_fallback)
        self.assertEqual(decoded.target_info["backend"], "cpu")
        self.assertEqual(decoded.target_info["tp"], 1)
        self.assertNotIn("extra", decoded.target_info)
        self.assertNotIn("device", decoded.target_info)

        illegal = ClearBatchRequest(
            session_id="s",
            rpc_seq=1,
            action=ClearAction.STEP,
            target_residence_ns=-1,
            target_queued=True,
        )
        self.assertNotIn("target_residence_ns", illegal.to_dict())
        dropped = ClearBatchRequest.from_dict(
            {
                "session_id": "s",
                "rpc_seq": 1,
                "action": "step",
                "target_residence_ns": True,
            }
        )
        self.assertIsNone(dropped.target_residence_ns)
        old = ClearBatchRequest.from_dict(
            {"session_id": "s", "rpc_seq": 1, "action": "step", "reqs": []}
        )
        self.assertIsNone(old.target_residence_ns)
        self.assertIsNone(old.target_info)

        reply = clear_batch_reply(
            ClearBatchReply(session_id="s", rpc_seq=1, fit_ready=None)
        )
        reply.fit_ready = False
        again = ClearBatchReply.from_dict(reply.to_dict())
        self.assertIs(reply, clear_batch_reply(reply))
        self.assertFalse(again.fit_ready)
        self.assertIsNone(
            ClearBatchReply.from_dict(
                {"session_id": "s", "rpc_seq": 1, "reqs": [], "fit_ready": "yes"}
            ).fit_ready
        )
        self.assertEqual(
            parse_target_info({"kv_buckets": [256, True], "model": None}),
            {"model": None},
        )
        header = parse_target_info(
            {
                "disable_cuda_graph": True,
                "attention_backend": "ascend",
                "page_size": 128,
                "cuda_graph_bs": [1, 2, 4],
                "tp": True,
            }
        )
        self.assertIs(header["disable_cuda_graph"], True)
        self.assertEqual(header["attention_backend"], "ascend")
        self.assertEqual(header["page_size"], 128)
        self.assertEqual(header["cuda_graph_bs"], [1, 2, 4])
        self.assertIs(header["tp"], True)
        request = ClearBatchRequest(
            session_id="s",
            rpc_seq=3,
            action=ClearAction.PREFILL,
            target_info={
                "disable_cuda_graph": False,
                "attention_backend": "triton",
                "page_size": 128,
                "cuda_graph_bs": [1, 4],
            },
        )
        decoded = ClearBatchRequest.from_dict(request.to_dict())
        self.assertIs(decoded.target_info["disable_cuda_graph"], False)
        self.assertEqual(decoded.target_info["attention_backend"], "triton")
        self.assertEqual(decoded.target_info["page_size"], 128)
        self.assertEqual(decoded.target_info["cuda_graph_bs"], [1, 4])


class ClearTreeTargetResidenceTest(CustomTestCase):
    def _client(self, *responses):
        client = transport.ClearTargetClient.__new__(transport.ClearTargetClient)
        client._socket = _Sock(*responses)
        client._comm_pending = None
        client.comm_metrics = Mock()
        client.timeout_ms = 1000
        client.drop_callback = None
        client.rebuild_on_timeout = False
        client._last_reply_ns = None
        client._last_reply_key = None
        client._last_reply_queued = False
        return client

    def _step(self, session="sess", rpc=2):
        return ClearBatchRequest(session_id=session, rpc_seq=rpc, action=ClearAction.STEP)

    def test_recv_then_send_uses_one_reply(self):
        client = self._client(_reply("sess", 1), zmq.Again())
        reply = client.recv_batch("sess", 1)
        self.assertEqual(reply.rpc_seq, 1)
        self.assertTrue(client._last_reply_queued)
        first = self._step()
        client.send_batch(first)
        self.assertEqual(first.target_residence_rpc_seq, 1)
        self.assertIsInstance(first.target_residence_ns, int)
        self.assertGreaterEqual(first.target_residence_ns, 0)
        self.assertTrue(first.target_queued)
        self.assertIsNone(client._last_reply_ns)
        second = self._step(rpc=3)
        client.send_batch(second)
        self.assertIsNone(second.target_residence_ns)
        self.assertIsNone(second.target_residence_rpc_seq)

    def test_finish_keeps_survivors_reply_until_the_next_step(self):
        client = self._client(_reply("sess", 42), zmq.Again(), zmq.Again(), zmq.Again())
        client.recv_batch("sess", 42)
        received_ns = client._last_reply_ns
        for rpc, rid in ((43, "a"), (44, "c")):
            finish = ClearBatchRequest(
                session_id="sess",
                rpc_seq=rpc,
                action=ClearAction.FINISH,
                reqs=[ClearDraftRequest(rid=rid)],
            )
            client.send_batch(finish)
            self.assertIsNone(finish.target_residence_rpc_seq)
            self.assertEqual(client._last_reply_key, ("sess", 42))
            self.assertEqual(client._last_reply_ns, received_ns)
            self.assertTrue(client._last_reply_queued)

        next_step = self._step(rpc=45)
        next_step.reqs = [ClearDraftRequest(rid="b")]
        client.send_batch(next_step)
        self.assertEqual(next_step.target_residence_rpc_seq, 42)
        self.assertTrue(next_step.target_queued)
        self.assertIsNone(client._last_reply_key)
        later = self._step(rpc=46)
        client.send_batch(later)
        self.assertIsNone(later.target_residence_rpc_seq)

    def test_finish_only_preserves_a_successful_same_session_reply_context(self):
        for session, action, failed in (
            ("other", ClearAction.FINISH, False),
            ("sess", ClearAction.FINISH, True),
            ("sess", ClearAction.ABORT, False),
        ):
            with self.subTest(session=session, action=action, failed=failed):
                client = self._client(_reply("sess", 1), zmq.Again())
                client.recv_batch("sess", 1)
                batch = ClearBatchRequest(session_id=session, rpc_seq=2, action=action)
                if failed:
                    client._socket.send_multipart.side_effect = OSError("send failed")
                    with self.assertRaises(OSError):
                        client.send_batch(batch)
                else:
                    client.send_batch(batch)
                self.assertIsNone(client._last_reply_key)
                self.assertIsNone(client._last_reply_ns)
                self.assertFalse(client._last_reply_queued)

    def test_other_session_does_not_fill_residence(self):
        client = self._client(zmq.Again())
        client._last_reply_ns = 10
        client._last_reply_key = ("other", 1)
        client._last_reply_queued = True
        batch = self._step()
        client.send_batch(batch)
        self.assertIsNone(batch.target_residence_ns)
        self.assertIsNone(client._last_reply_key)

    def test_prefill_consumes_the_reply(self):
        client = self._client(zmq.Again(), zmq.Again())
        client._last_reply_ns = 10
        client._last_reply_key = ("sess", 1)
        client._last_reply_queued = False
        prefill = ClearBatchRequest(
            session_id="sess", rpc_seq=2, action=ClearAction.PREFILL
        )
        client.send_batch(prefill)
        self.assertIsNone(prefill.target_residence_ns)
        step = self._step(rpc=3)
        client.send_batch(step)
        self.assertIsNone(step.target_residence_ns)

    def test_stale_probe_does_not_mark_the_match_queued(self):
        client = self._client(_reply("sess", 1), _reply("sess", 2))
        reply = client.recv_batch("sess", 2)
        self.assertEqual(reply.rpc_seq, 2)
        self.assertFalse(client._last_reply_queued)

    def test_draft_records_packet_bytes(self):
        batch = ClearBatchRequest(
            session_id="session",
            rpc_seq=3,
            action=ClearAction.STEP,
            reqs=[ClearDraftRequest(rid="r", committed_ids=[1, 2])],
        )
        frames = [b"target", *transport._pack_request(batch)]
        server = transport.ClearDraftServer.__new__(transport.ClearDraftServer)
        server._socket = _Sock(frames)
        server._comm_pending = None
        server.comm_metrics = Mock()
        server._last_identity = None
        server.last_recv_queued = False
        server.recv_batch(timeout_ms=17)
        self.assertGreater(server.last_request_bytes, 0)


class ClearTreeHoldCurveTest(CustomTestCase):
    def setUp(self):
        reset_policy()
        self._curve_env = os.environ.pop("SGLANG_CLEAR_H_CURVE", None)

    def tearDown(self):
        if self._curve_env is None:
            os.environ.pop("SGLANG_CLEAR_H_CURVE", None)
        else:
            os.environ["SGLANG_CLEAR_H_CURVE"] = self._curve_env
        reset_policy()

    @staticmethod
    def _row(batch, k, bucket, hold, ell, n=4):
        return {
            "b": batch,
            "k": k,
            "bucket": bucket,
            "samples_ms": [float(hold)] * n,
            "ells": [int(ell)] * n,
        }

    def _two_buckets(self):
        policy.replace_hold_cells(
            [
                self._row(1, 16, 512, 40.0, 320),
                self._row(1, 16, 4096, 48.0, 2560),
            ]
        )

    def test_curve_interpolates_between_bucket_anchors(self):
        self._two_buckets()
        self.assertEqual(
            policy._hold_anchors[(1, 16)], [(320.0, 40.0), (2560.0, 48.0)]
        )
        expected = 40.0 + 8.0 * (2200 - 320) / (2560 - 320)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2200), expected)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2560), 48.0)
        # Without a prefix the bucket mean is unchanged.
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096), 48.0)

    def test_switch_off_keeps_the_bucket_mean(self):
        self._two_buckets()
        os.environ["SGLANG_CLEAR_H_CURVE"] = "0"
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2200), 48.0)
        self.assertAlmostEqual(policy.predict_verify_ms(1, 16, 4096, 2200), 48.0)

    def test_curve_extrapolates_with_a_non_negative_end_slope(self):
        policy.replace_hold_cells(
            [
                self._row(1, 8, 512, 37.0, 320),
                self._row(1, 8, 4096, 42.0, 2560),
                self._row(1, 4, 512, 40.0, 320),
                self._row(1, 4, 4096, 38.0, 2560),
                self._row(1, 2, 4096, 35.0, 2560),
            ]
        )
        self.assertAlmostEqual(
            policy.predict_hold_ms(1, 8, 4096, 3000), 42.0 + 5.0 * 440 / 2240
        )
        rising = policy._hold_anchors[(1, 8)]
        self.assertAlmostEqual(
            policy._interp_anchor(rising, 100), 37.0 - 5.0 * 220 / 2240
        )
        # A falling end segment does not extrapolate downward or upward.
        falling = policy._hold_anchors[(1, 4)]
        self.assertAlmostEqual(policy._interp_anchor(falling, 3000), 38.0)
        self.assertAlmostEqual(policy._interp_anchor(falling, 100), 40.0)
        # One anchor is a constant.
        single = policy._hold_anchors[(1, 2)]
        self.assertAlmostEqual(policy._interp_anchor(single, 500), 35.0)

    def test_online_offset_moves_only_its_own_cell(self):
        self._two_buckets()
        base = policy.predict_hold_ms(1, 16, 4096, 2200)
        for _ in range(16):
            policy.observe_verify(1, 16, 4096, base - 1.0, 2200)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2200), base - 1.0)
        # The other bucket still prices from the curve alone.
        expected = 40.0 + 8.0 * (372 - 320) / (2560 - 320)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 512, 372), expected)
        # Anchors do not move with online samples.
        self.assertEqual(
            policy._hold_anchors[(1, 16)], [(320.0, 40.0), (2560.0, 48.0)]
        )

    def test_offset_uses_the_spike_filter(self):
        self._two_buckets()
        base = policy.predict_hold_ms(1, 16, 4096, 2200)
        for _ in range(15):
            policy.observe_verify(1, 16, 4096, base, 2200)
        policy.observe_verify(1, 16, 4096, 400.0, 2200)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2200), base)

    def test_samples_without_prefix_do_not_move_the_offset(self):
        self._two_buckets()
        base = policy.predict_hold_ms(1, 16, 4096, 2200)
        for _ in range(16):
            policy.observe_verify(1, 16, 4096, base + 5.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2200), base)

    def test_k_stays_monotone_at_the_queried_prefix(self):
        policy.replace_hold_cells(
            [
                self._row(1, 8, 512, 40.0, 320),
                self._row(1, 8, 4096, 50.0, 2560),
                self._row(1, 16, 512, 41.0, 320),
                self._row(1, 16, 4096, 45.0, 2560),
            ]
        )
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 4096, 2560), 47.5)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2560), 47.5)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 512, 320), 40.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 512, 320), 41.0)

    def test_a_cell_without_samples_is_not_priced(self):
        self._two_buckets()
        self.assertIsNone(policy.predict_hold_ms(1, 16, 1024, 700))

    def test_rows_without_prefixes_give_no_curve(self):
        policy.replace_hold_cells(
            [
                {"b": 1, "k": 16, "bucket": 512, "samples_ms": [40.0] * 4},
                {
                    "b": 1,
                    "k": 16,
                    "bucket": 4096,
                    "samples_ms": [48.0] * 4,
                    "ells": [None] * 4,
                },
            ]
        )
        self.assertEqual(policy._hold_anchors, {})
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 4096, 2200), 48.0)

    def test_external_reset_drops_prefixes_and_anchors(self):
        self._two_buckets()
        policy.observe_verify(1, 16, 4096, 47.0, 2200)
        reset_policy()
        self.assertEqual(policy._clock_ell, {})
        self.assertEqual(policy._hold_anchors, {})

    def test_spikes_do_not_move_a_full_window(self):
        for _ in range(14):
            policy.observe_verify(1, 8, 256, 50.0)
        policy.observe_verify(1, 8, 256, 230.0)
        policy.observe_verify(1, 8, 256, 230.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 256), 50.0)

    def test_pava_pools_by_sample_weight(self):
        policy.observe_verify(1, 8, 256, 49.8)
        policy.observe_verify(1, 16, 256, 238.0)
        policy.observe_verify(1, 32, 256, 81.4)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 256), 49.8)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 256), 159.7)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 32, 256), 159.7)

        reset_policy()
        for _ in range(3):
            policy.observe_verify(1, 8, 256, 30.0)
        policy.observe_verify(1, 4, 256, 20.0)
        policy.observe_verify(1, 32, 256, 10.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 4, 256), 20.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 256), 25.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 32, 256), 25.0)

    def test_q_shift_does_not_change_the_choice(self):
        def fill(shift):
            reset_policy()
            policy.observe_verify(1, 8, 256, 20.0)
            policy.observe_verify(1, 16, 256, 40.0)
            for k in (8, 16, 8, 16, 8, 16, 8, 16):
                policy.observe_q(1, k, 5.0 + 0.1 * k + shift)
            return (
                policy.predict_verify_ms(1, 8, 256),
                policy.predict_verify_ms(1, 16, 256),
            )

        base = fill(0.0)
        shifted = fill(10.0)
        self.assertAlmostEqual(shifted[0] - base[0], 10.0, places=4)
        self.assertAlmostEqual(shifted[1] - base[1], 10.0, places=4)
        request = {
            "e": {8: 2.0, 16: 2.2},
            "g": {8: 0.4, 16: 0.5},
            "ell": 2,
            "c": 1.0,
            "item": "a",
            "growing": True,
        }

        def choice(times):
            picked = select_k({k: request["e"][k] - 0.05 * times[k] for k in times})
            kept = keep_by_net_benefit(
                [request],
                theta=0.05,
                verify_times=times,
                layer_cost=lambda _m, _ell: 1.0,
                kappa=0.0,
            )
            return picked, kept

        self.assertEqual(choice({8: base[0], 16: base[1]}), choice({8: shifted[0], 16: shifted[1]}))

    def test_q_fits_on_observe_not_on_query(self):
        with patch.object(policy, "_fit_q_line", wraps=policy._fit_q_line) as fit_q:
            self.assertEqual(policy.predict_q_ms(1, 8), 0.0)
            policy.observe_q(1, 0, 20.0)
            policy.observe_q(1, 8, None)
            fit_q.assert_not_called()

            policy.observe_q(1, 8, 20.0)
            fit_q.assert_called_once()
            policy.observe_q(4, 8, 40.0)
            self.assertEqual(fit_q.call_count, 2)
            self.assertEqual(policy.predict_q_ms(1, 16), 20.0)

            policy.observe_q(1, 16, 24.0)
            self.assertEqual(fit_q.call_count, 3)
            self.assertGreater(policy.predict_q_ms(1, 16), 20.0)
            self.assertLess(policy.predict_q_ms(1, 8), policy.predict_q_ms(1, 16))
            self.assertEqual(policy.predict_q_ms(4, 16), 40.0)
            self.assertEqual(fit_q.call_count, 3)

    def test_q_prediction_matches_window_after_eviction(self):
        policy.observe_q(1, 8, 1.0)
        for idx in range(policy.Q_RES_WINDOW):
            policy.observe_q(1, 8, 5.0 + idx / 32.0)
            policy.observe_q(1, 16, 7.0 + idx / 32.0)
        policy.observe_q(1, 16, 100.0)

        self.assertNotIn(1.0, policy._q_raw[(1, 8)])
        kept = policy._q_kept(1)
        _, slope = policy._fit_q_line(kept)
        residuals = [ms - slope * float(k) for k, ms in kept]
        for k in (2, 8, 16, 64):
            self.assertEqual(
                policy.predict_q_ms(1, k), policy._median(residuals) + slope * k
            )

    def test_q_prediction_follows_reset_policy(self):
        policy.observe_q(1, 8, 20.0)
        reset_policy(keep_fits=True)
        self.assertEqual(policy.predict_q_ms(1, 8), 20.0)
        self.assertEqual(list(policy._q_raw[(1, 8)]), [20.0])
        reset_policy()
        self.assertEqual(policy.predict_q_ms(1, 8), 0.0)
        self.assertEqual(policy._q_raw, {})

    def test_q_outlier_stays_out_of_the_regression(self):
        policy.observe_q(1, 8, 20.0)
        policy.observe_q(1, 8, 20.0)
        policy.observe_q(1, 8, 200.0)
        self.assertIn(200.0, list(policy._q_raw[(1, 8)]))
        self.assertAlmostEqual(policy.predict_q_ms(1, 8), 20.0, places=3)

    def test_q_keeps_a_stable_k_gap(self):
        for _ in range(32):
            policy.observe_q(1, 2, 1.0)
            policy.observe_q(1, 64, 10.0)
        self.assertAlmostEqual(policy.predict_q_ms(1, 2), 1.0, places=2)
        self.assertAlmostEqual(policy.predict_q_ms(1, 64), 10.0, places=2)

    def test_regressor_snapshot_continues(self):
        model = _new_layer_model()
        for length, target in ((4.0, 1.0), (8.0, 1.5), (12.0, 2.0), (16.0, 2.4)):
            model.update([1.0, length], target)
        other = _new_layer_model()
        other.from_dict(model.to_dict())
        self.assertIsNone(other._coef)
        model.update([1.0, 20.0], 3.0)
        other.update([1.0, 20.0], 3.0)
        self.assertAlmostEqual(
            model.predict([1.0, 20.0]), other.predict([1.0, 20.0])
        )


class ClearTreeCudaHoldModelTest(CustomTestCase):
    """CUDA Target H: mean-prefix x, one level per b, a decaying (b, K) offset."""

    CUDA = {"backend": "cuda", "cuda_graph_bs": [1, 2, 4], "graph_capture_bs": [1, 2, 4]}

    def setUp(self):
        reset_policy()
        self._curve_env = os.environ.pop("SGLANG_CLEAR_H_CURVE", None)
        policy.set_hold_axis(self.CUDA)
        policy.replace_hold_cells(
            [
                self._row(1, 8, 512, 40.0, 320),
                self._row(1, 8, 4096, 48.0, 2560),
                self._row(1, 16, 512, 44.0, 320),
                self._row(1, 16, 4096, 56.0, 2560),
                self._row(4, 8, 512, 60.0, 320),
                self._row(4, 8, 4096, 76.0, 2560),
            ]
        )

    def tearDown(self):
        if self._curve_env is None:
            os.environ.pop("SGLANG_CLEAR_H_CURVE", None)
        else:
            os.environ["SGLANG_CLEAR_H_CURVE"] = self._curve_env
        policy.set_hold_axis(None)
        reset_policy()

    @staticmethod
    def _row(batch, k, bucket, hold, ell, n=4):
        return {
            "b": batch,
            "k": k,
            "bucket": bucket,
            "samples_ms": [float(hold)] * n,
            "ells": [int(ell)] * n,
        }

    @staticmethod
    def _curve(low, high, x):
        return low + (high - low) * (x - 320) / (2560 - 320)

    @staticmethod
    def _share(count, prior):
        gamma = 1.0 - 1.0 / policy.HOLD_MEMORY
        held = prior * gamma**count
        return held / ((1.0 - gamma**count) / (1.0 - gamma) + held)

    def test_x_is_the_mean_prefix_per_graph_row(self):
        self.assertEqual(policy.hold_x(4, [1300, 900, 700, 400]), 825)
        # b=3 replays the b=4 graph: the padded row holds no prefix.
        self.assertEqual(policy.hold_x(3, [400, 400, 400]), 300)
        self.assertEqual(policy.hold_x(1, [700]), 700)
        self.assertEqual(policy.hold_graph_batch(3), 4)
        policy.set_hold_axis({**self.CUDA, "disable_cuda_graph": True})
        self.assertEqual(policy.hold_x(3, [400, 400, 400]), 400)
        policy.set_hold_axis({"backend": "npu", "cuda_graph_bs": [1, 2, 4]})
        self.assertEqual(policy.hold_x(4, [1300, 900, 700, 400]), 1300)

    def test_axis_prefers_the_batches_the_runner_captured(self):
        # --cuda-graph-bs 1 2 8 with four running requests captures 1, 2, 4.
        policy.set_hold_axis(
            {"backend": "cuda", "cuda_graph_bs": [1, 2, 8], "graph_capture_bs": [1, 2, 4]}
        )
        self.assertEqual(policy._hold_axis, (1, 2, 4))
        self.assertEqual(policy.hold_graph_batch(4), 4)
        self.assertEqual(policy.hold_x(4, [1300, 900, 700, 400]), 825)
        # A Target without the field does not say what it replays: the launch
        # list is not borrowed, so no batch has a graph and x is the largest
        # prefix, as in the bucket model.
        policy.set_hold_axis({"backend": "cuda", "cuda_graph_bs": [1, 2, 8]})
        self.assertIsNone(policy._hold_axis)
        self.assertIsNone(policy.hold_graph_batch(4))
        self.assertIsNone(policy.hold_graph_map([1, 2, 4]))
        self.assertEqual(policy.hold_x(4, [1300, 900, 700, 400]), 1300)
        self.assertIsNone(policy.hold_state(4, 8))
        # A default spec list captures b=3 on its own graph.
        policy.set_hold_axis(
            {"backend": "cuda", "cuda_graph_bs": [1, 2, 4], "graph_capture_bs": [1, 2, 3, 4]}
        )
        self.assertEqual(policy.hold_graph_batch(3), 3)

    def test_prefit_round_quotes_on_the_rounds_hold_x(self):
        info = {"use_tau": False, "width": 8, "k": 16, "depth": 4}
        with patch.object(fit, "prefit_plan", return_value=info):
            plan = policy._prefit_round(SimpleNamespace(), [], 1000, (1024, 2048), 2, 600)
            self.assertEqual(plan.hold_x, 600)
            self.assertEqual(plan.locked_k, 16)
            reqs = [
                SimpleNamespace(rid="a", origin_input_ids=[1] * 1000, output_ids=[]),
                SimpleNamespace(rid="b", origin_input_ids=[1] * 200, output_ids=[]),
            ]
            plan = make_round(SimpleNamespace(), reqs)
        self.assertEqual(plan.replay_kind, "prefit")
        self.assertEqual(plan.hold_x, 600)

    def test_prefit_batch_off_the_capture_list_keeps_its_own_anchors(self):
        # Captured 1, 2, 8: prefit b=4 replayed graph 8 and wrote x = sum / 8.
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [1, 2, 8]})
        self.assertEqual(policy.hold_graph_batch(4), 8)
        x = policy.hold_x(4, [1300, 900, 700, 400])
        self.assertEqual(x, 412)
        self.assertAlmostEqual(
            policy.predict_hold_ms(4, 8, 2048, x), self._curve(60.0, 76.0, x)
        )
        self.assertIsNotNone(policy.hold_state(4, 8))
        for _ in range(100):
            policy.observe_verify(4, 8, 2048, self._curve(60.0, 76.0, x) + 1.0, x)
        self.assertGreater(policy.hold_state(4, 8)["level"], 0.5)
        # Prefit-covered: never probed. b=3 replays graph 8, which has no
        # anchors, so it keeps the bucket rule and its cell mean.
        self.assertTrue(policy._graph_probe_done(4, 8))
        self.assertIsNone(policy._graph_probe_done(3, 8))
        self.assertIsNone(policy.predict_hold_ms(3, 8, 2048, 300))
        self.assertIsNone(policy.hold_state(3, 8))
        # On the default list b=3 borrows the b=4 anchors and is not probed.
        policy.set_hold_axis(self.CUDA)
        self.assertTrue(policy._graph_probe_done(3, 8))

    def test_without_padding_an_uncaptured_batch_runs_on_its_own(self):
        policy.set_hold_axis({**self.CUDA, "disable_cuda_graph_padding": True})
        self.assertFalse(policy._hold_padding)
        # b=3 runs eager: no graph, the largest prefix, and no price even
        # once its cell has a sample.
        self.assertIsNone(policy.hold_graph_batch(3))
        self.assertEqual(policy.hold_graph_batch(4), 4)
        self.assertEqual(policy.hold_x(3, [600, 600, 600]), 600)
        self.assertIsNone(policy.predict_hold_ms(3, 8, 1024, 600))
        policy.observe_verify(3, 8, 1024, 55.0, 600)
        self.assertIsNone(policy.predict_hold_ms(3, 8, 1024, 600))
        self.assertNotIn(3, policy._hold_level)
        self.assertIsNone(policy._take_probe(600, (1024,), 3, 64, 8))
        self.assertAlmostEqual(
            policy.predict_hold_ms(4, 8, 1024, 600), self._curve(60.0, 76.0, 600)
        )
        # Turning padding back on is a model change.
        policy.set_hold_axis(self.CUDA)
        self.assertTrue(policy._hold_padding)
        self.assertEqual(policy.hold_graph_batch(3), 4)

    def test_hold_state_is_null_for_a_k_without_anchors(self):
        self.assertIsNone(policy.hold_state(1, 32))
        self.assertIsNotNone(policy.hold_state(1, 8))
        reset_policy()
        self.assertIsNone(policy.hold_state(1, 8))

    def test_axis_log_names_the_model_actually_used(self):
        policy.set_hold_axis(None)
        os.environ["SGLANG_CLEAR_H_CURVE"] = "0"
        with self.assertLogs(policy.logger, level="INFO") as logs:
            policy.set_hold_axis(self.CUDA)
        # The curve switch only changes the price: x stays the mean prefix.
        self.assertIn("hold axis=mean_prefix", logs.output[-1])
        self.assertIn("curve=off", logs.output[-1])
        with self.assertLogs(policy.logger, level="INFO") as logs:
            policy.set_hold_axis({"backend": "cuda", "cuda_graph_bs": [1, 2, 4]})
        self.assertIn("hold axis=largest_prefix", logs.output[-1])
        self.assertIn("graph_batches=unknown", logs.output[-1])
        # Without graphs every batch is eager and unpriced; the log says so.
        with self.assertLogs(policy.logger, level="INFO") as logs:
            policy.set_hold_axis({**self.CUDA, "disable_cuda_graph": True})
        self.assertIn("hold axis=eager", logs.output[-1])
        self.assertIsNone(policy.predict_hold_ms(1, 8, 1024, 700))
        os.environ.pop("SGLANG_CLEAR_H_CURVE")
        with self.assertLogs(policy.logger, level="INFO") as logs:
            policy.set_hold_axis({**self.CUDA, "disable_cuda_graph_padding": True})
        self.assertIn("hold axis=mean_prefix", logs.output[-1])
        self.assertIn("padding=False", logs.output[-1])

    def test_prices_every_k_with_anchors_from_the_curve(self):
        self.assertAlmostEqual(
            policy.predict_hold_ms(4, 8, 2048, 825), self._curve(60.0, 76.0, 825)
        )
        # No sample in the 1024 bucket is needed: the anchors price it.
        self.assertAlmostEqual(
            policy.predict_hold_ms(1, 16, 1024, 700), self._curve(44.0, 56.0, 700)
        )
        self.assertIsNone(policy.predict_hold_ms(1, 32, 1024, 700))

    def test_level_reaches_a_k_that_never_had_a_sample(self):
        x = 1000
        for _ in range(300):
            policy.observe_verify(1, 8, 1024, self._curve(40.0, 48.0, x) + 2.0, x)
        state = policy.hold_state(1, 16)
        self.assertAlmostEqual(state["level"], 2.0, places=2)
        self.assertEqual(state["cell"], 0.0)
        self.assertEqual(state["prefit_share"], 1.0)
        self.assertAlmostEqual(
            policy.predict_hold_ms(1, 16, 1024, x),
            self._curve(44.0, 56.0, x) + 2.0,
            places=1,
        )
        # Another batch keeps its own level.
        self.assertEqual(policy.hold_state(4, 8)["level"], 0.0)

    def test_prefit_share_decays_with_the_cells_own_samples(self):
        x = 1000
        for count in range(1, 65):
            policy.observe_verify(1, 16, 1024, self._curve(44.0, 56.0, x) + 1.0, x)
            if count in (16, 64):
                self.assertAlmostEqual(
                    policy.hold_state(1, 16)["prefit_share"],
                    self._share(count, policy.HOLD_CELL_PRIOR),
                    places=6,
                )
        self.assertAlmostEqual(self._share(16, 8.0), 0.304, places=3)
        self.assertAlmostEqual(self._share(64, 8.0), 0.067, places=3)
        # From a cold start the cell learns before the level does, so the two
        # overshoot for a while; the extra fades with the memory.
        for _ in range(236):
            policy.observe_verify(1, 16, 1024, self._curve(44.0, 56.0, x) + 1.0, x)
        self.assertAlmostEqual(
            policy.predict_hold_ms(1, 16, 1024, x),
            self._curve(44.0, 56.0, x) + 1.0,
            places=2,
        )

    def test_spike_is_clipped_at_one_and_a_half_times_the_price(self):
        x = 1000
        for _ in range(20):
            policy.observe_verify(1, 8, 1024, self._curve(40.0, 48.0, x) + 1.0, x)
        price = policy.predict_hold_ms(1, 8, 1024, x)
        level = {key: list(value) for key, value in policy._hold_level.items()}
        cell = {key: list(value) for key, value in policy._hold_cell.items()}
        policy.observe_verify(1, 8, 1024, 400.0, x)
        spiked = (dict(policy._hold_level), dict(policy._hold_cell))
        policy._hold_level.clear()
        policy._hold_level.update(level)
        policy._hold_cell.clear()
        policy._hold_cell.update(cell)
        policy.observe_verify(1, 8, 1024, 1.5 * price, x)
        self.assertEqual(spiked, (policy._hold_level, policy._hold_cell))
        # The clipped sample still moves the price, but far less than 400 ms.
        self.assertLess(policy.predict_hold_ms(1, 8, 1024, x), 1.1 * price)

    def test_a_lasting_step_up_is_learned(self):
        # Every sample is above 1.5 times the prefit price. Dropping them
        # would hold the price at the curve for good; clipping climbs.
        x = 1000
        real = 1.7 * self._curve(40.0, 48.0, x)
        for _ in range(200):
            policy.observe_verify(1, 8, 1024, real, x)
        # Within 2%: the cold-start overshoot of level plus offset is still fading.
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 1024, x) / real, 1.0, delta=0.02)

    def test_batch_above_every_prefit_batch_uses_its_cell_mean(self):
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [1, 2, 4, 8]})
        policy.replace_hold_cells(
            [self._row(1, 8, 512, 40.0, 320), self._row(4, 8, 512, 60.0, 320)]
        )
        x = policy.hold_x(6, [700] * 6)
        self.assertEqual(policy.hold_graph_batch(6), 8)
        # No anchors at graph batch 8: unpriced until the cell has a sample.
        self.assertIsNone(policy.predict_hold_ms(6, 8, 1024, x))
        policy.observe_verify(6, 8, 1024, 90.0, x)
        policy.observe_verify(6, 8, 1024, 94.0, x)
        self.assertAlmostEqual(policy.predict_hold_ms(6, 8, 1024, x), 92.0)
        # Those samples have no curve to sit on, so no level is learned and
        # the log terms stay null.
        self.assertNotIn(6, policy._hold_level)
        self.assertIsNone(policy.hold_state(6, 8))
        # A batch with anchors keeps the curve.
        self.assertAlmostEqual(policy.predict_hold_ms(4, 8, 1024, 320), 60.0)

    def test_captured_batch_three_without_prefit_uses_its_cell_mean(self):
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [1, 2, 3, 4]})
        policy.replace_hold_cells(
            [self._row(1, 8, 512, 40.0, 320), self._row(4, 8, 512, 60.0, 320)]
        )
        x = policy.hold_x(3, [600, 600, 600])
        self.assertEqual(x, 600)
        self.assertIsNone(policy.predict_hold_ms(3, 8, 1024, x))
        policy.observe_verify(3, 8, 1024, 55.0, x)
        self.assertAlmostEqual(policy.predict_hold_ms(3, 8, 1024, x), 55.0)

    def test_k_without_anchors_uses_its_cell_mean_beside_the_curve(self):
        x = 700
        self.assertIsNone(policy.predict_hold_ms(1, 32, 1024, x))
        policy.observe_verify(1, 32, 1024, 70.0, x)
        policy.observe_verify(1, 32, 1024, 72.0, x)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 32, 1024, x), 71.0)
        # Its cell belongs to one KV bucket, like the bucket model.
        self.assertIsNone(policy.predict_hold_ms(1, 32, 2048, x))
        # The anchored K keep their curve price.
        self.assertAlmostEqual(
            policy.predict_hold_ms(1, 16, 1024, x), self._curve(44.0, 56.0, x)
        )

    def test_batch_three_prices_from_the_batch_four_curve(self):
        x = policy.hold_x(3, [1000, 800, 600])
        self.assertEqual(x, 600)
        self.assertAlmostEqual(
            policy.predict_hold_ms(3, 8, 1024, x), self._curve(60.0, 76.0, 600)
        )
        # Its samples teach b=3's own level, not b=4's.
        for _ in range(100):
            policy.observe_verify(3, 8, 1024, self._curve(60.0, 76.0, 600) - 1.0, x)
        self.assertLess(policy.hold_state(3, 8)["level"], -0.5)
        self.assertEqual(policy.hold_state(4, 8)["level"], 0.0)

    def test_k_stays_monotone(self):
        policy.replace_hold_cells(
            [
                self._row(1, 8, 512, 50.0, 320),
                self._row(1, 8, 4096, 50.0, 2560),
                self._row(1, 16, 512, 45.0, 320),
                self._row(1, 16, 4096, 45.0, 2560),
            ]
        )
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 512, 320), 47.5)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 512, 320), 47.5)

    def test_samples_without_x_do_not_move_the_terms(self):
        # The Target device fit calls observe_verify without a prefix.
        policy.observe_verify(1, 8, 1024, 90.0)
        self.assertEqual(policy._hold_level, {})
        self.assertEqual(policy._hold_cell, {})

    def test_reset_clears_and_keep_fits_keeps(self):
        for _ in range(10):
            policy.observe_verify(1, 8, 1024, self._curve(40.0, 48.0, 1000) + 1.0, 1000)
        reset_policy(keep_fits=True)
        self.assertIn(1, policy._hold_level)
        reset_policy()
        self.assertEqual(policy._hold_level, {})
        self.assertEqual(policy._hold_cell, {})

    def test_other_headers_keep_the_bucket_model(self):
        for header in ({"backend": "npu", "cuda_graph_bs": [1, 2, 4]}, None, {}):
            policy.set_hold_axis(header)
            self.assertIsNone(policy.hold_state(1, 16))
            # The bucket model prices only a cell that has a sample.
            self.assertIsNone(policy.predict_hold_ms(1, 16, 1024, 700))

    # Round pricing on the CUDA curve (the paste's two regression cases).

    def _short_anchors(self):
        policy.replace_hold_cells(
            [
                self._row(1, 8, 2048, 10.0, 1000),
                self._row(1, 8, 4096, 22.0, 2000),
            ]
        )

    def test_short_prefix_keeps_the_first_anchor(self):
        self._short_anchors()
        # The left segment's slope would give 10 - 0.012 * 900 = -0.8 ms.
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 2048, 100), 10.0)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 2048, 1500), 16.0)
        # Online terms that pull the raw price below zero quote 0, not less.
        policy._hold_level[1] = [100.0, -3000.0, 100]
        self.assertEqual(policy.predict_hold_ms(1, 8, 2048, 100), 0.0)
        self.assertEqual(
            policy._time_for(1, 100, 8, (256, 2048, 4096), 100), 0.0
        )

    def test_spike_clip_falls_back_to_the_curve_below_zero(self):
        self._short_anchors()
        policy._hold_level[1] = [100.0, -3000.0, 100]
        level = {key: list(value) for key, value in policy._hold_level.items()}
        policy.observe_verify(1, 8, 2048, 400.0, 100)
        spiked = (
            {key: list(value) for key, value in policy._hold_level.items()},
            {key: list(value) for key, value in policy._hold_cell.items()},
        )
        policy._hold_level.clear()
        policy._hold_level.update(level)
        policy._hold_cell.clear()
        # The raw price is below zero: the clip is 1.5 times the curve, 15 ms.
        policy.observe_verify(1, 8, 2048, 15.0, 100)
        self.assertEqual(
            spiked,
            (
                {key: list(value) for key, value in policy._hold_level.items()},
                {key: list(value) for key, value in policy._hold_cell.items()},
            ),
        )
        # Ordinary samples bring the price back above zero.
        for _ in range(400):
            policy.observe_verify(1, 8, 2048, 12.0, 100)
        self.assertGreater(policy.predict_hold_ms(1, 8, 2048, 100), 10.0)

    def _split_buckets(self, with_anchor=True):
        policy.replace_hold_cells(
            [
                self._row(1, 8, 512, 20.0, 400, n=1)
                if with_anchor
                else {"b": 1, "k": 8, "bucket": 512, "samples_ms": [20.0], "ells": [None]},
                {"b": 1, "k": 16, "bucket": 1024, "samples_ms": [5.0], "ells": [None]},
            ]
        )

    def test_one_round_prices_every_k_on_one_curve(self):
        buckets = (256, 512, 1024, 2048)
        for with_anchor in (True, False):
            self._split_buckets(with_anchor)
            # K=8 needs 509 (bucket 512, 20 ms), K=16 needs 517 (bucket 1024,
            # 5 ms): one pass at equal weight prices both at 12.5.
            self.assertEqual(policy.round_buckets(500, buckets)[8], 512)
            self.assertEqual(policy.round_buckets(500, buckets)[16], 1024)
            first = policy._time_for(1, 500, 8, buckets, 500)
            second = policy._time_for(1, 500, 16, buckets, 500)
            policy._curve_cache.clear()
            again = (
                policy._time_for(1, 500, 16, buckets, 500),
                policy._time_for(1, 500, 8, buckets, 500),
            )
            self.assertAlmostEqual(first, 12.5)
            self.assertAlmostEqual(second, 12.5)
            self.assertEqual(again, (second, first))
            # K with a bucket but no sample, or without a bucket: no price.
            self.assertIsNone(policy._time_for(1, 500, 32, buckets, 500))
            self.assertIsNone(policy._time_for(1, 2000, 64, buckets, 2000))

    def test_round_cache_follows_each_ks_bucket(self):
        self._split_buckets()
        buckets = (512, 1024)
        self.assertAlmostEqual(policy._time_for(1, 500, 8, buckets, 500), 12.5)
        # Same x, but K=16 now fits bucket 512, which has no sample.
        self.assertAlmostEqual(policy._time_for(1, 490, 8, buckets, 500), 20.0)
        self.assertAlmostEqual(policy._time_for(1, 500, 8, buckets, 500), 12.5)

    def test_round_plan_and_replay_read_the_new_price(self):
        self._split_buckets()
        buckets = (512, 1024)
        plan = SimpleNamespace(batch=1, max_ell=500, buckets=buckets, hold_x=500)
        before = policy.RoundPlan._time(plan, 16)
        self.assertAlmostEqual(before, 12.5)
        # The K=16 cell becomes 5.5 ms over two samples: (20 + 2 * 5.5) / 3.
        policy.observe_verify(1, 16, 1024, 6.0, 500)
        self.assertAlmostEqual(policy.RoundPlan._time(plan, 16), 31.0 / 3.0)
        self.assertAlmostEqual(policy.RoundPlan._time(plan, 8), 31.0 / 3.0)

    def test_close_prediction_uses_the_rounds_curve(self):
        self._split_buckets()
        ledger = ClearLedger()
        for k in (8, 16):
            rnd = ledger_module._Round("s", 1, ["a"], [500], k, False, 0.0)
            hold, _q = ledger._predict_split(rnd)
            self.assertAlmostEqual(hold, 12.5)

    def test_npu_keeps_its_bucket_price(self):
        policy.set_hold_axis({"backend": "npu"})
        self._split_buckets(with_anchor=False)
        buckets = (512, 1024)
        # Each K stays on its own bucket's cells, as before this change.
        self.assertAlmostEqual(policy._time_for(1, 500, 8, buckets, 500), 20.0)
        self.assertAlmostEqual(policy._time_for(1, 500, 16, buckets, 500), 5.0)
        self.assertEqual(policy.predict_hold_ms(1, 8, 512, 500), 20.0)
        # And its prefix curve still extrapolates left of the first anchor.
        policy.replace_hold_cells(
            [self._row(1, 8, 2048, 10.0, 1000), self._row(1, 8, 4096, 22.0, 2000)]
        )
        self.assertAlmostEqual(policy.predict_hold_ms(1, 8, 2048, 100), -0.8)

    def test_curve_switch_off_keeps_the_bucket_model(self):
        os.environ["SGLANG_CLEAR_H_CURVE"] = "0"
        self.assertIsNone(policy.hold_state(1, 16))
        # Only the price changes: x and the graph map stay, so a file written
        # with the curve off has the same coordinates.
        self.assertEqual(policy.hold_x(4, [1300, 900, 700, 400]), 825)
        self.assertEqual(policy.hold_graph_map([1, 2, 3]), {"1": 1, "2": 2, "3": 4})
        policy.observe_verify(1, 8, 1024, 50.0, 1000)
        self.assertEqual(policy._hold_level, {})


class ClearTreePrefitPlanTest(CustomTestCase):
    def _scheduler(self):
        return SimpleNamespace(
            server_args=_args(),
            _clear_fit_ready=False,
            _clear_prefit=None,
            _clear_target_prefix={},
        )

    def test_verify_group_locks_depth_and_pads_to_k(self):
        scheduler = self._scheduler()
        _begin_scan(scheduler, "abcd12341")
        reqs = [
            SimpleNamespace(
                rid="clearfit-abcd12341-v-1-128-64-0",
                origin_input_ids=[1] * 128,
                output_ids=[],
            )
        ]
        phases = []
        plan = None
        for _ in range(3):
            plan = make_round(scheduler, reqs)
            phases.append(plan.prefit["phase"])
        self.assertEqual(phases, ["warmup", "warmup", "keep"])
        self.assertEqual(plan.fixed_depth, 7)
        self.assertEqual(plan.locked_k, 64)
        self.assertEqual(plan.replay_kind, "prefit")
        self.assertFalse(plan.replay_eligible)
        self.assertFalse(plan.fallback)
        from sglang.srt.speculative.clear_tree_remote.clear_tree_wpair import (
            width_kv_bucket,
        )

        # A prefit plan keys its width like every other round.
        self.assertEqual(plan.width_kv, width_kv_bucket(plan.max_ell, plan.buckets))
        state = SimpleNamespace(depth=6, config=SimpleNamespace(max_depth=8))
        self.assertTrue(plan.should_grow(state))
        state.depth = 7
        self.assertFalse(plan.should_grow(state))

        config = ClearTreeConfig(width=4, tau=0.1, max_depth=8)
        tree = ClearTreeState.create(config)
        tree.depth = 1
        tree.weight[0] = torch.tensor([0.4, 0.3, 0.2, 0.1])
        tree.tokens[0] = torch.tensor([11, 12, 13, 14])
        verified = finish(tree, keep=8)
        self.assertEqual(len(verified.tokens), 8)
        self.assertIn(-2, [int(item) for item in verified.parents.tolist()])
        ledger = ClearLedger()
        ledger.open = SimpleNamespace(k=0, w=0)
        remember_choice(SimpleNamespace(_clear_ledger=ledger), len(verified.tokens), 4)
        self.assertEqual(ledger.open.k, 8)

    def test_width_group_rotates_every_four_rounds(self):
        scheduler = self._scheduler()
        _begin_scan(scheduler, "abcd12341")
        reqs = [SimpleNamespace(rid="clearfit-abcd12341-w-1-128-0")]
        widths = []
        phases = []
        for _ in range(5):
            info = fit.prefit_plan(scheduler, reqs, 1, 0, (256, 512))
            widths.append(info["width"])
            phases.append(info["phase"])
        self.assertEqual(widths, [4, 4, 4, 4, 16])
        self.assertEqual(phases, ["warmup", "keep", "keep", "keep", "warmup"])

    def test_ready_file_does_not_lock_clearfit_rids(self):
        scheduler = self._scheduler()
        scheduler._clear_fit_ready = True
        reqs = [SimpleNamespace(rid="clearfit-abcd12341-warm-1-0")]
        self.assertIsNone(fit.prefit_plan(scheduler, reqs, 1, 0, (256,)))

    def test_schedule_covers_the_tight_cell(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:30000",
            buckets=(256, 512, 1024, 2048, 4096),
            max_depth=8,
            ks=(2, 4, 8, 16, 32, 64),
            widths=(2, 4, 8, 16, 32, 64),
            batches=(1, 2, 4),
            token_range=(1000, 30000),
        )
        plan = prefit.build_plan(
            prefit.PlanInputs(
                batches=cfg.batches,
                ks=cfg.ks,
                widths=cfg.widths,
                buckets=cfg.buckets,
                max_depth=cfg.max_depth,
            )
        )
        groups = plan.groups
        self.assertEqual(len(groups), 108)
        self.assertEqual(groups[0]["kind"], "warm")
        self.assertEqual(groups[1]["kind"], "v")
        self.assertEqual(groups[1]["k"], 16)
        self.assertNotEqual(groups[-1]["kind"], "done")
        self.assertEqual(len(plan.required_h), 90)
        verify = [item for item in groups if item["kind"] == "v"]
        for item in verify:
            self.assertGreater(item["max_new"], 1 + 7 * (item["depth"] + 1))
            previous = max((b for b in cfg.buckets if b < item["bucket"]), default=0)
            lo, hi = prefit.recorded_span(item["prefix"], item["k"], item["max_new"])
            self.assertLess(previous, lo)
            self.assertLessEqual(hi, item["bucket"])
        tight = next(
            item
            for item in verify
            if item["b"] == 1 and item["bucket"] == 256 and item["k"] == 64
        )
        self.assertEqual(tight["prefix"], 128)
        self.assertEqual(tight["max_new"], 60)
        self.assertEqual(tight["depth"], 7)
        roomy = next(
            item
            for item in verify
            if item["b"] == 4 and item["bucket"] == 4096 and item["k"] == 2
        )
        self.assertEqual(roomy["max_new"], 8 * (roomy["depth"] + 1))
        width_groups = [item for item in groups if item["kind"] == "w" and item["b"] == 1]
        # Five other widths, two cycles of four rounds: each width keeps at
        # least 2 x 3 rounds x 2 fitted layers in each of the five buckets.
        self.assertEqual(width_groups[0]["rounds"], 40)
        self.assertEqual(width_groups[0]["depth"], 7)
        # Widths 4, 16, 2, 32, 64 at depths 4, 4, 7, 4, 4: two cycles of
        # 4 x (5 + 5 + 8 + 5 + 5) tokens plus the prefill token and a spare.
        self.assertEqual(width_groups[0]["max_new"], 226)
        wide = [item for item in groups if item["kind"] == "w" and item["b"] == 4]
        self.assertEqual(wide[0]["rounds"], 40)
        self.assertEqual(wide[0]["max_new"], 202)
        self.assertGreaterEqual(
            2 * 3 * (prefit.PREFIT_WIDTH_MIN_DEPTH - 2) * len(cfg.buckets),
            prefit.PREFIT_WIDTH_SAMPLE_TARGET,
        )
        self.assertEqual(prefit.width_keep_rounds(40, 5), 6)
        # The layer sample rule is part of the plan identity on both roles.
        for name, delta in (
            ("_LAYER_SAMPLE_VERSION", 1),
            ("PREFIT_LAYER_SAMPLES", 10),
            ("PREFIT_WIDTH_SAMPLE_TARGET", 10),
            ("PREFIT_WIDTH_MIN_DEPTH", 1),
            ("PREFIT_WIDTH_ROUNDS_PER_WIDTH", 1),
        ):
            value = getattr(prefit, name)
            with patch.object(prefit, name, value + delta):
                self.assertNotEqual(
                    prefit._fingerprint(plan.inputs), plan.fingerprint, name
                )
        self.assertEqual(prefit._fingerprint(plan.inputs), plan.fingerprint)

    def test_verify_group_moves_prefix_down_to_fit_budget(self):
        plan = prefit.build_plan(prefit.PlanInputs((1,), (8,), (8,), (52,), 8))
        group = next(group for group in plan.groups if group["kind"] == "v")
        self.assertEqual(plan.required_h, [(1, 8, 52)])
        self.assertEqual((group["prefix"], group["max_new"]), (24, 16))
        self.assertEqual(prefit.recorded_span(24, 8, 16), (33, 49))

    def test_width_group_retries_until_it_has_its_planned_rounds(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(4, 8),
            batches=(1,),
            token_range=(1, 2),
        )
        group = next(g for g in prefit.plan_from_config(cfg).groups if g["kind"] == "w")
        # One other width at depth four over one bucket: the 60-sample plan
        # (50 plus 20%) needs ceil(60 / (3 x 2)) = 10 cycles of four rounds.
        self.assertEqual(prefit.PREFIT_WIDTH_SAMPLE_TARGET, 60)
        self.assertEqual(group["rounds"], 40)
        self.assertEqual(group["max_new"], prefit.max_new_for_width([4], 40))
        self.assertEqual(group["max_new"], 2 + 40 * (group["depth"] + 1))
        responses = [
            [{"meta_info": {"spec_verify_ct": 39}}],
            [{"meta_info": {"spec_verify_ct": 40}}],
        ]
        with patch.object(prefit, "_request", side_effect=responses):
            result = prefit._run_group(cfg, group, random.Random(0), "run", 0)
        self.assertEqual((result["steps"], result["retries"]), (40, 2))
        self.assertTrue(result["step_target_met"])

    def test_width_budget_lasts_exactly_the_planned_rounds(self):
        depths = [4, 4, 7, 4, 4]
        budget = prefit.max_new_for_width(depths, 40)
        self.assertEqual(budget, 226)
        per = prefit.PREFIT_WIDTH_ROUNDS_PER_WIDTH
        # Full acceptance: round r commits its width's depth + 1 tokens after
        # the prefill token. Forty rounds fit; the request then stops.
        used = 1
        for r in range(40):
            self.assertLess(used, budget)
            used += depths[(r // per) % len(depths)] + 1
        self.assertLessEqual(used, budget)
        self.assertEqual(budget - used, 1)
        self.assertEqual(prefit.max_new_for_width([], 40), 0)

    def test_verify_group_retries_until_every_request_has_eight_verifies(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(4,),
            batches=(2,),
            token_range=(1, 2),
        )
        group = next(g for g in prefit.plan_from_config(cfg).groups if g["kind"] == "v")
        responses = [
            [{"meta_info": {"completion_tokens": 20}}] * 2,
            [{"meta_info": {"spec_verify_ct": count}} for count in (8, 7)],
            [{"meta_info": {"spec_verify_ct": 8}}] * 2,
        ]
        with patch.object(prefit, "_request", side_effect=responses) as request:
            result = prefit._run_group(cfg, group, random.Random(0), "run", 0)
        self.assertEqual((result["steps"], result["retries"]), (8, 3))
        sent = [call.args[2] for call in request.call_args_list]
        rids = [rid for payload in sent for rid in payload["rid"]]
        self.assertEqual(len(set(rids)), 6)
        self.assertTrue(
            all(p["sampling_params"]["max_new_tokens"] == group["max_new"] for p in sent)
        )

    def test_retry_attempt_restarts_warmup(self):
        scheduler = self._scheduler()
        _begin_scan(scheduler, "abcd12341")
        reqs = [SimpleNamespace(rid="clearfit-abcd12341-v-1-128-16-0")]
        phases = [
            fit.prefit_plan(scheduler, reqs, 1, 0, (256,))["phase"] for _ in range(3)
        ]
        self.assertEqual(phases, ["warmup", "warmup", "keep"])
        retry = [SimpleNamespace(rid="clearfit-abcd12341-v-1-128-16-1")]
        info = fit.prefit_plan(scheduler, retry, 1, 0, (256,))
        self.assertEqual(info["phase"], "warmup")

    def test_body_error_does_not_commit(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(8,),
            batches=(1,),
            token_range=(1, 2),
        )
        plan = prefit.PrefitPlan(
            inputs=prefit.PlanInputs((1,), (8,), (8,), (256,), 8),
            groups=[{"kind": "v", "b": 1, "max_new": 8, "prefix": 8, "k": 8, "bucket": 256}],
            required_h=[(1, 8, 256)],
            skipped_h=[],
            fingerprint="abcd1234",
        )
        seen = []

        def fake_group(group_cfg, group, rng, run, n0):
            del group_cfg, rng, run, n0
            seen.append(group["kind"])
            raise RuntimeError("boom")

        def fake_control(group_cfg, run, kind, seq, rng, fingerprint=""):
            del group_cfg, run, seq, rng, fingerprint
            seen.append(kind)
            return True

        with patch.object(prefit, "_wait_until"), patch.object(
            prefit, "_run_group", side_effect=fake_group
        ), patch.object(prefit, "_post_control", side_effect=fake_control):
            result = prefit.run_prefit(cfg, plan=plan, wait_status=lambda *args: None)
        self.assertEqual(result, "request_error")
        self.assertEqual(seen, ["begin", "v", "abandon", "begin", "v", "abandon"])

    def test_graph_unsupported_begin_ends_the_driver(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(8,),
            batches=(1,),
            token_range=(1, 2),
        )
        plan = prefit.PrefitPlan(
            inputs=prefit.PlanInputs((1,), (8,), (8,), (256,), 8),
            groups=[{"kind": "v", "b": 1, "max_new": 8, "prefix": 8, "k": 8, "bucket": 256}],
            required_h=[(1, 8, 256)],
            skipped_h=[],
            fingerprint="abcd1234",
        )
        sent = []

        def control(op, run, seq, fingerprint):
            sent.append(op)
            return {"reason": "graph_unsupported", "ready": False}

        with patch.object(prefit, "_wait_until"), patch.object(prefit, "_run_group") as group:
            result = prefit.run_prefit(cfg, plan=plan, submit_control=control)
        self.assertEqual(result, "graph_unsupported")
        # One begin, no sweep and no second attempt.
        self.assertEqual(sent, ["begin"])
        group.assert_not_called()

    def test_prefit_waits_for_health_then_idle(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(8,),
            batches=(1,),
            token_range=(1, 2),
            ready_timeout_s=2.0,
            api_key="test-key",
        )
        idle = {"num_running_reqs": 0, "num_waiting_reqs": 0}
        for eventually_ready in (False, True):
            with self.subTest(eventually_ready=eventually_ready):
                events = []
                now = 0.0
                loads = iter(
                    [dict(idle, num_running_reqs=1), dict(idle, num_waiting_reqs=1), idle]
                )

                def request(url, method, _payload, _timeout, api_key):
                    self.assertEqual((method, api_key), ("GET", "test-key"))
                    path = url.removeprefix(cfg.url)
                    events.append(path)
                    if path == "/model_info":
                        return {}
                    if path == "/health":
                        if not eventually_ready or events.count(path) == 1:
                            raise HTTPError(url, 503, "Starting", None, None)
                        return {}
                    return {"loads": [next(loads) if eventually_ready else idle]}

                def sleep(delay):
                    nonlocal now
                    now += delay

                def exchange(_cfg, _plan, _run, op, *_args, **_kwargs):
                    events.append(op)
                    return {"reason": "begun"} if op == "begin" else {"ready": True}

                def group(*_args):
                    events.append("group")
                    return {"retries": 1}

                with patch.object(prefit, "_request", side_effect=request), patch.object(
                    prefit.time, "monotonic", side_effect=lambda: now
                ), patch.object(prefit.time, "sleep", side_effect=sleep), patch.object(
                    prefit, "_exchange", side_effect=exchange
                ), patch.object(prefit, "_run_group", side_effect=group):
                    if eventually_ready:
                        self.assertEqual(prefit.run_prefit(cfg), "ready")
                    else:
                        with self.assertRaises(TimeoutError):
                            prefit.run_prefit(cfg)
                if eventually_ready:
                    self.assertEqual(
                        events,
                        ["/health"] * 2 + ["/v1/loads"] * 3 + ["begin", "group", "group", "commit"],
                    )
                else:
                    self.assertEqual(events, ["/health"] * 4)

    def test_idle_requires_valid_counts_from_every_load_shard(self):
        idle = {"num_running_reqs": 0, "num_waiting_reqs": 0}
        cases = [
            ({}, False),
            ({"loads": []}, False),
            ({"loads": [idle, {}]}, False),
            ({"loads": [idle, "invalid"]}, False),
            ({"loads": [dict(idle, num_waiting_reqs=None)]}, False),
            ({"loads": [dict(idle, num_running_reqs=False)]}, False),
            ({"loads": [idle, dict(idle, num_waiting_reqs=1)]}, False),
            ({"loads": [idle, idle]}, True),
        ]
        for body, expected in cases:
            with self.subTest(body=body), patch.object(prefit, "_request", return_value=body):
                self.assertEqual(prefit._server_idle("http://127.0.0.1:9"), expected)

    def test_wait_timeout_does_not_send_done(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(8,),
            batches=(1,),
            token_range=(1, 2),
        )
        seen = []

        def fail_wait(url, timeout_s, ready):
            del url, timeout_s, ready
            raise TimeoutError("not ready")

        with patch.object(prefit, "_wait_until", side_effect=fail_wait), patch.object(
            prefit, "_run_group", side_effect=lambda *args, **kwargs: seen.append("ran")
        ):
            with self.assertRaises(TimeoutError):
                prefit.run_prefit(cfg)
        self.assertEqual(seen, [])

    def test_request_sends_bearer_only_when_set(self):
        captured = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(req, timeout):
            captured["headers"] = {key.lower(): value for key, value in req.header_items()}
            captured["timeout"] = timeout
            return _Resp()

        with patch.object(prefit.urllib.request, "urlopen", fake_urlopen):
            prefit._request("http://127.0.0.1/generate", "POST", {"rid": "a"}, 1.0, "secret")
        self.assertEqual(captured["headers"].get("authorization"), "Bearer secret")
        with patch.object(prefit.urllib.request, "urlopen", fake_urlopen):
            prefit._request("http://127.0.0.1/model_info", "GET", None, 1.0, "")
        self.assertNotIn("authorization", captured["headers"])


class ClearTreeFitFileTest(CustomTestCase):
    def setUp(self):
        reset_policy()
        self._saved = {
            name: os.environ.get(name)
            for name in (
                "SGLANG_CLEAR_LEDGER",
                "SGLANG_CLEAR_FIT_PATH",
                "SGLANG_CLEAR_AUTO_PREFIT",
                "SGLANG_CLEAR_NPU_KV_BUCKETS",
                "SGLANG_CLEAR_LAYER_SLOPE_PRIOR",
                "SGLANG_CLEAR_PREFIT_LAYER_WEIGHT",
                "SGLANG_CLEAR_LAYER_SPIKE_CLIP",
            )
        }
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        os.environ.pop("SGLANG_CLEAR_LAYER_SLOPE_PRIOR", None)
        os.environ.pop("SGLANG_CLEAR_PREFIT_LAYER_WEIGHT", None)
        os.environ.pop("SGLANG_CLEAR_LAYER_SPIKE_CLIP", None)
        self._dir = tempfile.TemporaryDirectory()
        self._path = str(Path(self._dir.name) / "clear_tree_fit.json")
        os.environ["SGLANG_CLEAR_FIT_PATH"] = self._path
        # Keep the file tests independent of the low_yield rule: with few
        # buckets the flat cell's planned yield (6 keep rounds x 2 layers a
        # K=32 group) can fall below the cell target. Lift the estimate; the
        # low_yield tests patch it back.
        self._keep_patch = patch.object(prefit, "PREFIT_VERIFY_KEEP_ROUNDS", 25)
        self._keep_patch.start()
        # The graph map mismatch logs once per pair: start each test fresh.
        fit._graph_map_logged = None

    def tearDown(self):
        self._keep_patch.stop()
        self._dir.cleanup()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        reset_policy()

    def _scheduler(self):
        ledger = ClearLedger()
        return SimpleNamespace(
            server_args=_args(),
            tp_size=1,
            tp_rank=0,
            _clear_ledger=ledger,
            _clear_layer_capture_bs=(),
            model_worker=None,
            max_running_requests=4,
            model_config=SimpleNamespace(vocab_size=32000),
        )

    def _tiny(self, scheduler, *, batches=1, ks=None, capture=()):
        os.environ["SGLANG_CLEAR_NPU_KV_BUCKETS"] = "256"
        scheduler.max_running_requests = int(batches)
        scheduler.server_args.clear_tree_ks = list(ks or [8])
        scheduler.server_args.clear_tree_widths = [8]
        scheduler._clear_layer_capture_bs = tuple(capture)
        scheduler._clear_layer_capture_pairs = tuple(
            (int(width), int(bs))
            for bs in capture
            for width in scheduler.server_args.clear_tree_widths
        )
        scheduler._clear_target_header = fit.target_info(scheduler)
        scheduler._clear_fit_ready = False
        scheduler._clear_fit_installed = False
        scheduler._clear_prefit = None
        scheduler._clear_prefit_seen = []
        return fit.draft_plan(scheduler).fingerprint + "1"

    def _fill(self, scheduler, run, hold=12.5):
        state, stale = fit._adopt_run(scheduler, run)
        self.assertFalse(stale)
        for cell in state.required_h:
            for _ in range(4):
                fit.prefit_record_h(scheduler, *cell, hold)
        for cell in state.required_layers:
            for length, target in _layer_points():
                fit.prefit_record_layer(
                    scheduler, cell[0], cell[1], cell[2], [1.0, length], target
                )
        return state

    def test_file_round_trip_keeps_h_and_layers(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        model = scheduler._clear_prefit.layers[(8, "graph", 1)]
        layer = model.predict([1.0, 16.0])
        status = fit.commit_prefit(scheduler, run, 1)
        self.assertTrue(status["ready"])
        self.assertTrue(status["written"])
        payload = json.loads(Path(self._path).read_text())
        self.assertEqual(payload["schema"], fit._FIT_SCHEMA)
        self.assertEqual(fit._FIT_SCHEMA, 5)
        self.assertNotIn("q", payload)
        for row in payload["h"]:
            self.assertEqual(len(row["ells"]), len(row["samples_ms"]))
        self.assertEqual(payload["run"], run)
        self.assertIn("plan", payload)
        self.assertIn("coverage", payload)
        held = policy.predict_hold_ms(1, 16, 256)

        reset_policy()
        scheduler._clear_ledger.layer_models = {}
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, scheduler._clear_target_header)
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertAlmostEqual(policy.predict_hold_ms(1, 16, 256), held)
        loaded = scheduler._clear_ledger.layer_models[(8, "graph", 1)]
        self.assertAlmostEqual(loaded.predict([1.0, 16.0]), layer)

    def test_file_round_trip_keeps_prefixes_and_anchors(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        state, stale = fit._adopt_run(scheduler, run)
        self.assertFalse(stale)
        for cell in state.required_h:
            for step in range(4):
                fit.prefit_record_h(scheduler, *cell, 12.5, ell=100 + 2 * step)
        for cell in state.required_layers:
            for length, target in _layer_points():
                fit.prefit_record_layer(
                    scheduler, cell[0], cell[1], cell[2], [1.0, length], target
                )
        status = fit.commit_prefit(scheduler, run, 1)
        self.assertTrue(status["ready"])
        payload = json.loads(Path(self._path).read_text())
        row = payload["h"][0]
        self.assertEqual(row["ells"], [100, 102, 104, 106])
        anchors = dict(policy._hold_anchors)
        self.assertEqual(anchors[(1, 16)], [(103.0, 12.5)])

        reset_policy()
        scheduler._clear_ledger.layer_models = {}
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, scheduler._clear_target_header)
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertEqual(policy._hold_anchors, anchors)
        self.assertEqual(policy._clock_ell[(1, 16, 256)], [100, 102, 104, 106])

    def test_fit_path_per_verify_mode(self):
        rpd_path = str(Path(self._dir.name) / "clear_tree_fit.rpd.json")
        self.assertEqual(fit.fit_path(), self._path)
        self.assertEqual(fit.fit_path("greedy"), self._path)
        self.assertEqual(fit.fit_path("rpd"), rpd_path)
        os.environ["SGLANG_CLEAR_FIT_PATH"] = "/x/fit"
        self.assertEqual(fit.fit_path("rpd"), "/x/fit.rpd")
        os.environ.pop("SGLANG_CLEAR_FIT_PATH")
        default = fit.fit_path()
        self.assertEqual(os.path.basename(default), "clear_tree_fit.json")
        self.assertEqual(
            fit.fit_path("rpd"),
            os.path.join(os.path.dirname(default), "clear_tree_fit.rpd.json"),
        )
        os.environ["SGLANG_CLEAR_FIT_PATH"] = self._path
        self.assertEqual(fit._fit_mode({"verify_mode": "rpd"}), "rpd")
        for info in ({"verify_mode": "auto"}, {"verify_mode": "greedy"}, {}, None):
            self.assertEqual(fit._fit_mode(info), "greedy")

    def test_target_info_rpd_tau_and_verify_regime(self):
        scheduler = self._scheduler()
        self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self.assertIsNone(fit.target_info(scheduler)["rpd_tau"])
        scheduler.server_args.speculative_verify_mode = "rpd"
        scheduler.server_args.speculative_rpd_tau = 0.4
        info = fit.target_info(scheduler)
        self.assertEqual(info["verify_mode"], "rpd")
        self.assertEqual(info["rpd_tau"], 0.4)
        # The written fit identity carries the mode but not tau.
        self.assertNotIn("rpd_tau", fit._target_identity(info))
        self.assertTrue(
            fit.target_headers_match(info, dict(info, rpd_tau=0.2))
        )
        for mode in ("greedy", "auto"):
            scheduler.server_args.speculative_verify_mode = mode
            self.assertIsNone(fit.target_info(scheduler)["rpd_tau"])

        cases = (
            (None, ("greedy", None), "greedy"),
            ({}, ("greedy", None), "greedy"),
            ({"verify_mode": "auto"}, ("greedy", None), "greedy"),
            ({"verify_mode": "greedy", "rpd_tau": 0.4}, ("greedy", None), "greedy"),
            ({"verify_mode": "rpd"}, ("rpd", None), "rpd(tau=?)"),
            ({"verify_mode": "rpd", "rpd_tau": None}, ("rpd", None), "rpd(tau=?)"),
            ({"verify_mode": "rpd", "rpd_tau": 0.4}, ("rpd", 0.4), "rpd(tau=0.4)"),
            ({"verify_mode": "rpd", "rpd_tau": 0}, ("rpd", 0.0), "rpd(tau=0)"),
            ({"verify_mode": "rpd", "rpd_tau": True}, ("rpd", None), "rpd(tau=?)"),
            ({"verify_mode": "rpd", "rpd_tau": "0.4"}, ("rpd", None), "rpd(tau=?)"),
        )
        for header, regime, label in cases:
            with self.subTest(header=header):
                self.assertEqual(fit.verify_regime(header), regime)
                self.assertEqual(fit.regime_label(regime), label)

    def _commit_mode(self, mode, hold):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        if mode == "rpd":
            scheduler._clear_target_header = dict(
                scheduler._clear_target_header, verify_mode="rpd"
            )
        self._fill(scheduler, run, hold=hold)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        return scheduler

    def test_rpd_prefit_writes_its_own_file(self):
        rpd_path = Path(fit.fit_path("rpd"))
        self._commit_mode("greedy", 12.5)
        greedy_bytes = Path(self._path).read_bytes()
        self.assertFalse(rpd_path.exists())
        reset_policy()
        scheduler = self._commit_mode("rpd", 13.5)
        # The greedy file is untouched; the RPD file carries the RPD identity.
        self.assertEqual(Path(self._path).read_bytes(), greedy_bytes)
        payload = json.loads(rpd_path.read_text())
        self.assertEqual(payload["header"]["target"]["verify_mode"], "rpd")
        self.assertNotIn(
            "verify_mode", json.loads(greedy_bytes)["header"]["target"]
        )
        self.assertIs(
            scheduler._clear_fit_files["rpd"], scheduler._clear_fit_pending
        )

    def test_target_header_reports_the_captured_graph_batches(self):
        scheduler = self._scheduler()
        self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self.assertIsNone(fit.target_info(scheduler)["graph_capture_bs"])
        scheduler.model_worker = SimpleNamespace(
            model_runner=SimpleNamespace(graph_runner=SimpleNamespace(capture_bs=[4, 1, 2]))
        )
        header = fit.target_info(scheduler)
        self.assertEqual(header["graph_capture_bs"], [1, 2, 4])
        # Not part of the fit identity: a file written without it still matches.
        self.assertNotIn("graph_capture_bs", fit._TARGET_KEYS)
        older = {key: value for key, value in header.items() if key != "graph_capture_bs"}
        self.assertTrue(fit.target_headers_match(header, older))
        self.assertTrue(
            fit.target_headers_match(header, dict(header, graph_capture_bs=[1, 2]))
        )

    def _cuda_header(self, scheduler, captured):
        return dict(
            scheduler._clear_target_header,
            backend="cuda",
            cuda_graph_bs=[1, 2, 4],
            graph_capture_bs=list(captured),
        )

    def test_cuda_fit_file_records_and_checks_the_graph_map(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        header = self._cuda_header(scheduler, [1, 2, 4])
        scheduler._clear_target_header = header
        self.addCleanup(policy.set_hold_axis, None)
        policy.set_hold_axis(header)
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        self.assertEqual(payload["hold_graph"], {"1": 1})
        self.assertNotIn("graph_capture_bs", payload["header"]["target"])

        # Same Target, same graphs: the file installs.
        reset_policy()
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, header)
        self.assertTrue(scheduler._clear_fit_ready)

        # Same identity, but b=1 now replays graph 2: a cache miss.
        reset_policy()
        fresh = self._scheduler()
        self._tiny(fresh, ks=[16, 32], capture=(1,))
        fit.load_draft_part(fresh)
        moved = self._cuda_header(fresh, [2, 4])
        with self.assertLogs(fit.logger, level="INFO") as logs:
            fit.on_target_info(fresh, moved)
        self.assertFalse(fresh._clear_fit_ready)
        self.assertTrue(any("graph map" in line for line in logs.output))

    def test_graph_map_check_binds_only_a_cuda_target(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        # Off a CUDA Target no map is written and none is checked.
        self.assertNotIn("hold_graph", payload)
        self.assertTrue(fit._hold_graph_matches(None, [1]))
        self.addCleanup(policy.set_hold_axis, None)
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [2, 4]})
        # On one every batch must be in the map, with this Target's graph.
        self.assertFalse(fit._hold_graph_matches(None, [1]))
        self.assertFalse(fit._hold_graph_matches({"1": 1}, [1]))
        self.assertFalse(fit._hold_graph_matches({"1": "x"}, [1]))
        self.assertFalse(fit._hold_graph_matches({"2": 2}, [1, 2]))
        self.assertFalse(fit._hold_graph_matches({"1": 2, "x": 2}))
        self.assertTrue(fit._hold_graph_matches({"1": 2}, [1]))
        # Only the batches asked for are read: b=4's entry does not match
        # this Target, but a plan without b=4 does not care.
        self.assertTrue(fit._hold_graph_matches({"1": 2, "4": 8}, [1]))
        self.assertFalse(fit._hold_graph_matches({"1": 2, "4": 8}, [1, 4]))
        # A header without its capture list cannot be checked.
        policy.set_hold_axis({"backend": "cuda", "cuda_graph_bs": [2, 4]})
        self.assertFalse(fit._hold_graph_matches({"1": 2}, [1]))

    def test_curve_off_file_records_the_map_and_loads_with_the_curve_on(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        header = self._cuda_header(scheduler, [1, 2, 4])
        scheduler._clear_target_header = header
        self.addCleanup(policy.set_hold_axis, None)
        policy.set_hold_axis(header)
        with patch.dict(os.environ, {"SGLANG_CLEAR_H_CURVE": "0"}):
            self._fill(scheduler, run)
            self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        self.assertEqual(payload["hold_graph"], {"1": 1})

        # Same graphs with the curve on: the file installs.
        reset_policy()
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, header)
        self.assertTrue(scheduler._clear_fit_ready)

        # The curve off still refuses another graph.
        reset_policy()
        fresh = self._scheduler()
        self._tiny(fresh, ks=[16, 32], capture=(1,))
        fit.load_draft_part(fresh)
        fit._graph_map_logged = None
        with patch.dict(os.environ, {"SGLANG_CLEAR_H_CURVE": "0"}):
            with self.assertLogs(fit.logger, level="INFO") as logs:
                fit.on_target_info(fresh, self._cuda_header(fresh, [2, 4]))
        self.assertFalse(fresh._clear_fit_ready)
        self.assertTrue(any("graph map differs" in line for line in logs.output))

    def test_file_without_a_graph_map_is_prefit_again(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        header = self._cuda_header(scheduler, [1, 2, 4])
        scheduler._clear_target_header = header
        self.addCleanup(policy.set_hold_axis, None)
        policy.set_hold_axis(header)
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        # An older file: same cells, no map. b=1 on its own graph today
        # does not show which graph it sampled then.
        payload = json.loads(Path(self._path).read_text())
        payload.pop("hold_graph")
        Path(self._path).write_text(json.dumps(payload))
        reset_policy()
        fresh = self._scheduler()
        self._tiny(fresh, ks=[16, 32], capture=(1,))
        fit.load_draft_part(fresh)
        fit._graph_map_logged = None
        with self.assertLogs(fit.logger, level="INFO") as logs:
            fit.on_target_info(fresh, header)
        self.assertFalse(fresh._clear_fit_ready)
        self.assertTrue(any("no graph map" in line for line in logs.output))

    def test_graph_map_mismatch_logs_once(self):
        self.addCleanup(policy.set_hold_axis, None)
        self.addCleanup(setattr, fit, "_graph_map_logged", None)
        fit._graph_map_logged = None
        policy.set_hold_axis({"backend": "cuda", "graph_capture_bs": [1, 2, 8]})
        with self.assertLogs(fit.logger, level="INFO") as logs:
            for _ in range(3):
                self.assertFalse(fit._hold_graph_matches({"1": 1, "2": 2, "4": 4}))
            for _ in range(2):
                self.assertFalse(fit._hold_graph_matches(None, [1, 2, 4]))
            fit.logger.info("end")
        self.assertEqual(sum("graph map" in line for line in logs.output), 2)
        self.assertTrue(fit._hold_graph_matches({"1": 1, "2": 2, "4": 8}))
        self.assertFalse(fit._hold_graph_matches(None, [1, 2]))
        policy.set_hold_axis(None)
        self.assertTrue(fit._hold_graph_matches(None, [1, 2, 4]))

    # A verify graph change under the same Target identity.

    def _graph_fit(self, captured, **extra):
        """Commit a b = 1, 2, 4 fit on a CUDA Target that captured ``captured``."""
        scheduler = self._scheduler()
        run = self._tiny(scheduler, batches=4, ks=[16, 32], capture=(1,))
        header = dict(self._cuda_header(scheduler, captured), **extra)
        self.addCleanup(policy.set_hold_axis, None)
        fit.on_target_info(scheduler, header)
        scheduler._clear_target_header = header
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        return scheduler, header

    def test_batch_that_turns_eager_drops_its_price_and_prefit(self):
        scheduler, header = self._graph_fit([1, 2, 8])
        payload = json.loads(Path(self._path).read_text())
        self.assertEqual(payload["hold_graph"], {"1": 1, "2": 2, "4": 8})
        self.assertAlmostEqual(policy.predict_hold_ms(4, 16, 256, 50), 12.5)
        epoch = policy.hold_epoch()
        # Same identity; padding off, so b=4 now runs eager. The map
        # {1: 1, 2: 2, 4: None} is not {1: 1, 2: 2, 4: 4}.
        eager = dict(header, disable_cuda_graph_padding=True)
        self.assertEqual(policy.hold_graph_map([1, 2, 4], header=eager), {"1": 1, "2": 2, "4": None})
        fit.on_target_info(scheduler, eager)
        self.assertEqual(policy.hold_epoch(), epoch + 1)
        self.assertFalse(scheduler._clear_fit_ready)
        self.assertFalse(scheduler._clear_fit_installed)
        # No H from the old graph prices, on any batch.
        self.assertIsNone(policy.predict_hold_ms(4, 16, 256, 50))
        self.assertIsNone(policy.predict_hold_ms(1, 16, 256, 50))
        self.assertEqual(policy._clock, {})
        # The FIT answer and a begin both say the graphs cannot hold a file.
        self.assertEqual(fit.fit_handshake_status(scheduler)["state"], "graph_unsupported")
        plan = fit.draft_plan(scheduler)
        status = fit.begin_prefit(scheduler, plan.fingerprint + "2", plan.fingerprint, "s", 0)
        self.assertEqual(status["reason"], "graph_unsupported")
        # The same header again changes nothing.
        policy.observe_verify(1, 16, 256, 30.0, 50)
        fit.on_target_info(scheduler, eager)
        self.assertEqual(policy.hold_epoch(), epoch + 1)
        self.assertEqual(policy._clock[(1, 16, 256)], [30.0])

    def test_smaller_plan_reuses_a_wider_file_without_its_extra_rows(self):
        self._graph_fit([1, 2, 4])
        written = json.loads(Path(self._path).read_text())
        self.assertEqual(written["hold_graph"], {"1": 1, "2": 2, "4": 4})
        # Same identity, request pool 2: graphs [1, 2], plan (1, 2). b=4
        # would run eager here, but this plan never runs it.
        reset_policy()
        fresh = self._scheduler()
        self._tiny(fresh, batches=2, ks=[16, 32], capture=(1,))
        fit.load_draft_part(fresh)
        header = self._cuda_header(fresh, [1, 2])
        fresh._clear_target_header = header
        fit.on_target_info(fresh, header)
        self.assertTrue(fresh._clear_fit_ready)
        self.assertEqual({key[0] for key in policy._clock}, {1, 2})
        self.assertNotIn((4, 16), policy._hold_anchors)
        # The file on disk keeps every batch.
        self.assertEqual(json.loads(Path(self._path).read_text()), written)

    def test_change_off_the_prefit_batches_keeps_the_checked_fit(self):
        scheduler, header = self._graph_fit([1, 2, 4, 8])
        layers = dict(scheduler._clear_ledger.layer_models)
        policy.observe_verify(1, 16, 256, 30.0, 50)
        policy.observe_q(1, 16, 2.0)
        self.assertEqual(len(policy._clock[(1, 16, 256)]), 5)
        q = policy.predict_q_ms(1, 16)
        # b=6 moves from graph 8 to graph 6; b = 1, 2, 4 keep their graphs.
        fit.on_target_info(scheduler, dict(header, graph_capture_bs=[1, 2, 4, 6]))
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertTrue(scheduler._clear_fit_installed)
        # The checked prefit rows are back; the online sample is gone.
        self.assertEqual(policy._clock[(1, 16, 256)], [12.5] * 4)
        self.assertEqual(policy.predict_q_ms(1, 16), q)
        self.assertEqual(scheduler._clear_ledger.layer_models, layers)

    def test_graph_change_without_a_capture_list_starts_no_prefit(self):
        scheduler = self._scheduler()
        self._tiny(scheduler, batches=4, ks=[16, 32], capture=(1,))
        self.addCleanup(policy.set_hold_axis, None)
        older = dict(
            scheduler._clear_target_header, backend="cuda", cuda_graph_bs=[1, 2, 4]
        )
        older.pop("graph_capture_bs", None)
        fit.on_target_info(scheduler, older)
        scheduler._clear_target_header = older
        self.assertEqual(fit.fit_handshake_status(scheduler)["state"], "graph_unsupported")
        # A legal list with every prefit batch on a graph scans as before.
        legal = dict(older, graph_capture_bs=[1, 2, 4])
        fit.on_target_info(scheduler, legal)
        scheduler._clear_target_header = legal
        self.assertEqual(fit.fit_handshake_status(scheduler)["state"], "need_prefit")

    def test_npu_fit_file_still_reloads(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, batches=4, ks=[16, 32], capture=(1,))
        header = dict(scheduler._clear_target_header, backend="npu")
        scheduler._clear_target_header = header
        fit.on_target_info(scheduler, header)
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        self.assertNotIn("hold_graph", json.loads(Path(self._path).read_text()))
        reset_policy()
        fresh = self._scheduler()
        self._tiny(fresh, batches=4, ks=[16, 32], capture=(1,))
        fit.load_draft_part(fresh)
        fit.on_target_info(fresh, header)
        self.assertTrue(fresh._clear_fit_ready)
        self.assertEqual(fit.fit_handshake_status(fresh)["state"], "ready")

    def test_old_rounds_and_reports_write_no_h_after_a_change(self):
        scheduler, header = self._graph_fit([1, 2, 4])
        ledger = scheduler._clear_ledger
        ledger.split_capable = True
        rnd = ledger_module._Round("s", 5, ["a"], [50], 16, False, 0.0)
        late = ledger_module._Round("s", 6, ["a"], [50], 16, False, 0.0)
        verify = {"b": 1, "k": 16, "bucket": 256, "rpc_seq": 5, "path": "graph", "fallback": False}
        ledger._stash_unpaired(late, 10.0, 1.0, None, 50)
        fit.on_target_info(scheduler, dict(header, graph_capture_bs=[1, 2, 4, 8]))
        ledger._park_report("s", dict(verify, rpc_seq=6))
        with patch.object(policy, "observe_verify") as hold, patch.object(
            policy, "observe_q"
        ) as q:
            ledger._observe_round_verify(
                rnd, 1000, False, hold_ms=10.0, q_ms=1.0, verify=verify, scheduler=scheduler
            )
            ledger.merge_pending(scheduler)
            ledger.split_capable = False
            ledger._observe_round_verify(rnd, 1000, False, scheduler=scheduler)
        hold.assert_not_called()
        self.assertEqual(q.call_count, 2)
        # A round opened now writes H again.
        fresh = ledger_module._Round("s", 7, ["a"], [50], 16, False, 0.0)
        with patch.object(policy, "observe_verify") as hold:
            ledger._observe_round_verify(fresh, 1000, False, scheduler=scheduler)
        hold.assert_called_once()

    def test_open_prefit_run_is_dropped_on_a_graph_change(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, batches=4, ks=[16, 32], capture=(1,))
        header = self._cuda_header(scheduler, [1, 2, 4])
        self.addCleanup(policy.set_hold_axis, None)
        fit.on_target_info(scheduler, header)
        scheduler._clear_target_header = header
        state, _ = fit._adopt_run(scheduler, run)
        fit.prefit_record_h(scheduler, 1, 16, 256, 12.5)
        fit.on_target_info(scheduler, dict(header, graph_capture_bs=[1, 2, 8]))
        self.assertIsNone(scheduler._clear_prefit)
        # Its samples, its begin and its commit are stale now.
        fit.prefit_record_h(scheduler, 1, 16, 256, 12.5)
        self.assertEqual(state.h[(1, 16, 256)], [12.5])
        self.assertEqual(fit.commit_prefit(scheduler, run, 1)["reason"], "stale_run")
        # b=4 pads to graph 8, so a new run may begin; the old id may not.
        plan = fit.draft_plan(scheduler)
        self.assertEqual(
            fit.begin_prefit(scheduler, run, plan.fingerprint, "s", 0)["reason"],
            "stale_run",
        )

    def test_replay_queued_before_a_graph_change_is_not_frozen(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay

        def queued_then(change):
            scheduler = SimpleNamespace(
                _clear_build_token=1,
                _clear_replay_packet=("s", 1),
                _clear_ledger=False,
            )
            plan = SimpleNamespace(batch=1, width_kv=None)
            replay.queue_hold_replay(scheduler, [SimpleNamespace(rid="a")], [object()], plan)
            if change:
                policy.bump_hold_epoch()
            with patch.object(replay, "hold_replay", return_value=None) as hold:
                replay.run_post_reply(scheduler)
            return hold.call_count

        self.assertEqual(queued_then(False), 1)
        self.assertEqual(queued_then(True), 0)

    def test_target_header_reports_padding(self):
        scheduler = self._scheduler()
        self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self.assertIs(fit.target_info(scheduler)["disable_cuda_graph_padding"], False)
        scheduler.server_args.disable_cuda_graph_padding = True
        header = fit.target_info(scheduler)
        self.assertIs(header["disable_cuda_graph_padding"], True)
        self.assertNotIn("disable_cuda_graph_padding", fit._TARGET_KEYS)

    def test_capture_failure_warns_once(self):
        class Broken:
            @property
            def capture_bs(self):
                raise RuntimeError("no graphs")

        scheduler = SimpleNamespace(
            model_worker=SimpleNamespace(model_runner=SimpleNamespace(graph_runner=Broken()))
        )
        fit._capture_warned = False
        self.addCleanup(setattr, fit, "_capture_warned", False)
        with self.assertLogs(fit.logger, level="WARNING") as logs:
            self.assertIsNone(fit.graph_capture_bs(scheduler))
            self.assertIsNone(fit.graph_capture_bs(scheduler))
            fit.logger.warning("end")
        self.assertEqual(sum("unavailable" in line for line in logs.output), 1)

    def test_empty_target_header_keeps_the_hold_model(self):
        scheduler = self._scheduler()
        self._tiny(scheduler, ks=[16, 32], capture=(1,))
        cuda = dict(
            scheduler._clear_target_header,
            backend="cuda",
            cuda_graph_bs=[1, 2, 4],
            graph_capture_bs=[1, 2, 4],
        )
        try:
            fit.on_target_info(scheduler, cuda)
            self.assertEqual(policy._hold_axis, (1, 2, 4))
            policy._hold_level[1] = [1.0, 2.0, 1]
            # An empty or unparsable header says nothing about the Target.
            for header in ({}, {"backend": 3.5}):
                fit.on_target_info(scheduler, header)
                self.assertEqual(policy._hold_axis, (1, 2, 4))
                self.assertIn(1, policy._hold_level)
            # A real header without the CUDA backend switches back.
            fit.on_target_info(scheduler, dict(cuda, backend="npu"))
            self.assertIsNone(policy._hold_axis)
        finally:
            policy.set_hold_axis(None)

    def test_each_verify_mode_installs_its_own_file(self):
        self._commit_mode("greedy", 12.5)
        reset_policy()
        self._commit_mode("rpd", 13.5)
        reset_policy()
        scheduler = self._scheduler()
        self._tiny(scheduler, ks=[16, 32], capture=(1,))
        greedy = dict(scheduler._clear_target_header)
        rpd = dict(greedy, verify_mode="rpd")
        fit.load_draft_part(scheduler)
        self.assertEqual(set(scheduler._clear_fit_files), {"greedy", "rpd"})
        fit.on_target_info(scheduler, greedy)
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertEqual(policy.predict_hold_ms(1, 16, 256), 12.5)
        # A mode switch is a header change: the policy drops the fits first.
        reset_policy()
        scheduler._clear_fit_installed = False
        fit.on_target_info(scheduler, rpd)
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertEqual(policy.predict_hold_ms(1, 16, 256), 13.5)
        reset_policy()
        scheduler._clear_fit_installed = False
        fit.on_target_info(scheduler, greedy)
        self.assertEqual(policy.predict_hold_ms(1, 16, 256), 12.5)
        self.assertIsNone(scheduler._clear_ledger.rpd_tau)

        # tau is not in the fit identity: an RPD Target with another tau
        # installs the same RPD file, and the ledger learns the tau.
        reset_policy()
        scheduler._clear_fit_installed = False
        fit.on_target_info(scheduler, dict(rpd, rpd_tau=0.4))
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertEqual(policy.predict_hold_ms(1, 16, 256), 13.5)
        self.assertEqual(scheduler._clear_ledger.rpd_tau, 0.4)
        self.assertEqual(scheduler._clear_rpd_logged, ("rpd", 0.4))
        fit.on_target_info(scheduler, greedy)
        self.assertIsNone(scheduler._clear_ledger.rpd_tau)

        # Only the greedy file: an RPD Target has to prefit.
        os.remove(fit.fit_path("rpd"))
        reset_policy()
        fresh = self._scheduler()
        self._tiny(fresh, ks=[16, 32], capture=(1,))
        fit.load_draft_part(fresh)
        self.assertEqual(set(fresh._clear_fit_files), {"greedy"})
        fit.on_target_info(fresh, rpd)
        self.assertFalse(fresh._clear_fit_ready)
        self.assertIsNone(fresh._clear_fit_pending)
        self.assertEqual(fit.fit_handshake_status(fresh)["state"], "need_prefit")

    def test_schema_four_file_is_a_cache_miss(self):
        # Schema 4 layer cells were fitted without dropping spikes.
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        payload["schema"] = 4
        payload["header"]["schema"] = 4
        Path(self._path).write_text(json.dumps(payload))
        reset_policy()
        scheduler._clear_ledger.layer_models = {}
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        scheduler._clear_fit_pending = None
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, scheduler._clear_target_header)
        self.assertFalse(scheduler._clear_fit_ready)

    def test_flat_layer_cell_needs_a_tree_three_deep(self):
        # K=16 at the flat width 8 is two layers: layer 2 is the last forward,
        # so no fitted sample; K=32 is four layers deep.
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16], capture=(1,))
        state, _stale = fit._adopt_run(scheduler, run)
        self.assertEqual(state.required_layers, [])
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        state, _stale = fit._adopt_run(scheduler, run)
        self.assertEqual([tuple(cell) for cell in state.required_layers], [(8, "graph", 1)])

    def test_low_yield_flat_cell_is_skipped_and_prefit_still_commits(self):
        # One bucket, K=32 only: 6 keep rounds x 2 fitted layers = 12 planned
        # samples, so refills could never reach the cell target.
        real_keep = prefit._VERIFY_ROUNDS - prefit.PREFIT_VERIFY_WARMUP_ROUNDS
        with patch.object(
            prefit, "PREFIT_VERIFY_KEEP_ROUNDS", real_keep
        ), patch.dict(os.environ, {"SGLANG_NPU_TREE_GRAPH_KV_BUCKETS": "256"}):
            scheduler = self._scheduler()
            run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
            self.assertEqual(fit.draft_plan(scheduler).inputs.buckets, (256,))
            required, skipped = fit.layer_requirements(
                scheduler, fit.draft_plan(scheduler)
            )
            self.assertEqual(required, [])
            self.assertIn(((8, "graph", 1), "low_yield"), skipped)
            state = self._fill(scheduler, run)
            self.assertEqual(state.required_layers, [])
            # A skipped cell is not required, but its samples are still kept.
            fit.prefit_record_layer(scheduler, 8, "graph", 1, [1.0, 16.0], 2.0)
            self.assertEqual(state.layers[(8, "graph", 1)].n, 1)
            self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])

    def test_flat_cell_yield_adds_up_over_verify_groups(self):
        # K=32 (depth 4) and K=64 (depth 7) at the flat width 8 over five
        # buckets plan well over the target; one bucket of K=32 does not.
        real_keep = prefit._VERIFY_ROUNDS - prefit.PREFIT_VERIFY_WARMUP_ROUNDS
        buckets = "256,512,1024,2048,4096"
        with patch.object(
            prefit, "PREFIT_VERIFY_KEEP_ROUNDS", real_keep
        ), patch.dict(os.environ, {"SGLANG_NPU_TREE_GRAPH_KV_BUCKETS": buckets}):
            scheduler = self._scheduler()
            self._tiny(scheduler, ks=[16, 32, 64], capture=(1,))
            plan = fit.draft_plan(scheduler)
            self.assertEqual(len(plan.inputs.buckets), 5)
            required, _skipped = fit.layer_requirements(scheduler, plan)
            self.assertIn((8, "graph", 1), required)

    def test_unsolvable_optional_layer_row_is_still_rejected(self):
        model = _new_layer_model()
        for step in range(1, 21):
            model.update([1.0, 4.0 * step], 0.6 + 0.4 * step)
        row = dict(model.to_dict(), w=16, path="graph", g=1)
        key, parsed = fit._parse_layer_row(row)
        self.assertEqual((key, parsed.n), ((16, "graph", 1), 20))
        row["xtx"] = [[0.0, 0.0], [0.0, 0.0]]
        self.assertLess(row["n"], fit._LAYER_CELL_SAMPLES)
        with self.assertRaises(ValueError):
            fit._parse_layer_row(row)

    def test_prefit_layer_spikes_are_dropped_before_the_fit(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        state = self._fill(scheduler, run)
        key = (8, "graph", 1)
        self.assertIn(key, state.required_layers)
        clean_slope = state.layers[key].coefficients()[1]
        for _ in range(6):
            fit.prefit_record_layer(scheduler, 8, "graph", 1, [1.0, 100.0], 35.0)
        model = state.layers[key]
        self.assertEqual(model.n, fit._LAYER_CELL_SAMPLES)
        self.assertEqual(state.layer_dropped[key], 6)
        self.assertGreater(model.coefficients()[1], 0.0)
        self.assertAlmostEqual(model.coefficients()[1], clean_slope)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        row = next(
            item
            for item in payload["layers"]
            if (item["w"], item["path"], item["g"]) == key
        )
        self.assertEqual((row["n"], row["dropped"]), (fit._LAYER_CELL_SAMPLES, 6))

    def _commit_heavy_cell(self, count=400):
        """Commit a run whose flat layer cell holds ``count`` prefit samples."""
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        state, _stale = fit._adopt_run(scheduler, run)
        for cell in state.required_h:
            for _ in range(4):
                fit.prefit_record_h(scheduler, *cell, 12.5)
        key = (8, "graph", 1)
        for length, target in _layer_points(count):
            fit.prefit_record_layer(scheduler, *key, [1.0, length], target)
        prefit_model = state.layers[key]
        beta = list(prefit_model.coefficients())
        xtx = [list(row) for row in prefit_model.xtx]
        precision = xtx[1][1] - xtx[0][1] ** 2 / xtx[0][0]
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        return scheduler, key, beta, xtx, precision

    @staticmethod
    def _line(beta, length):
        return beta[0] + beta[1] * length

    def test_prefit_layer_weight_is_capped_at_install(self):
        scheduler, key, beta, xtx, precision = self._commit_heavy_cell()
        self.assertGreater(xtx[0][0], fit.PREFIT_LAYER_WEIGHT)
        model = scheduler._clear_ledger.layer_models[key]
        self.assertEqual(model.n, 400)
        self.assertAlmostEqual(model.xtx[0][0], fit.PREFIT_LAYER_WEIGHT, places=6)
        # Same line at install, up to the ridge (this test line is far steeper
        # than a real cell, so the ridge shows at about 0.01 ms).
        for length in (100.0, 1500.0):
            expected = self._line(beta, length)
            self.assertLess(abs(model.predict([1.0, length]) - expected), 0.02)
        # The prior keeps the prefit slope and gains the slope information the
        # scaled data gave up: S_p + (1 - c) * S_p.
        self.assertIsNotNone(model.slope_prior)
        self.assertAlmostEqual(model.slope_prior[1], beta[1])
        scale = fit.PREFIT_LAYER_WEIGHT / xtx[0][0]
        self.assertAlmostEqual(model.slope_prior[2] / precision, 2.0 - scale, places=9)
        info = model.xtx[1][1] - model.xtx[0][1] ** 2 / model.xtx[0][0]
        self.assertAlmostEqual((info + model.slope_prior[2]) / (2.0 * precision), 1.0, places=9)

    def _level_moved(self, model, beta):
        """Share of an 8% level gap closed by 150 online samples, and the slope."""
        mid = 600.0
        start = model.predict([1.0, mid])
        for step in range(150):
            length = 400.0 + 400.0 * (step % 50) / 49.0
            model.update([1.0, length], 1.08 * self._line(beta, length))
        moved = (model.predict([1.0, mid]) - start) / (0.08 * self._line(beta, mid))
        return moved, model.coefficients()[1]

    def test_online_samples_move_a_capped_cell_faster(self):
        scheduler, key, beta, _xtx, _precision = self._commit_heavy_cell()
        moved, slope = self._level_moved(scheduler._clear_ledger.layer_models[key], beta)
        self.assertGreater(moved, 0.6)

        os.environ["SGLANG_CLEAR_PREFIT_LAYER_WEIGHT"] = "0"
        reset_policy()
        Path(self._path).unlink()
        scheduler, key, beta, xtx, _precision = self._commit_heavy_cell()
        model = scheduler._clear_ledger.layer_models[key]
        self.assertAlmostEqual(model.xtx[0][0], xtx[0][0])
        plain_moved, plain_slope = self._level_moved(model, beta)
        self.assertLess(plain_moved, 0.4)
        # The cap frees the level only: the slope drifts no more than before.
        self.assertLessEqual(abs(slope / beta[1] - 1.0), abs(plain_slope / beta[1] - 1.0))

    def test_cap_leaves_cells_without_a_slope_prior_alone(self):
        # With the prior switched off the control must match the old fits.
        os.environ["SGLANG_CLEAR_LAYER_SLOPE_PRIOR"] = "0"
        scheduler, key, _beta, xtx, _precision = self._commit_heavy_cell()
        model = scheduler._clear_ledger.layer_models[key]
        self.assertIsNone(model.slope_prior)
        self.assertEqual(model.n, 400)
        self.assertAlmostEqual(model.xtx[0][0], xtx[0][0])
        self.assertAlmostEqual(model.xtx[1][1], xtx[1][1])

    def test_file_install_caps_the_prefit_weight(self):
        scheduler, key, _beta, xtx, _precision = self._commit_heavy_cell()
        payload = json.loads(Path(self._path).read_text())
        row = next(
            item
            for item in payload["layers"]
            if (item["w"], item["path"], item["g"]) == key
        )
        # The file keeps the full prefit evidence; only the install is capped.
        self.assertEqual(row["n"], 400)
        self.assertAlmostEqual(row["xtx"][0][0], xtx[0][0])
        reset_policy()
        scheduler._clear_ledger.layer_models = {}
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        scheduler._clear_fit_pending = None
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, scheduler._clear_target_header)
        self.assertTrue(scheduler._clear_fit_ready)
        loaded = scheduler._clear_ledger.layer_models[key]
        self.assertEqual(loaded.n, 400)
        self.assertAlmostEqual(loaded.xtx[0][0], fit.PREFIT_LAYER_WEIGHT, places=6)

    def test_spike_filter_keeps_long_prefixes_on_the_line(self):
        rows = [([1.0, length], target) for length, target in _layer_points()]
        targets = [target for _features, target in rows]
        median = sorted(targets)[len(targets) // 2]
        # The long-prefix end is a real trend, not a spike.
        self.assertGreater(max(targets), 1.5 * median)
        model, dropped = fit._steady_layer_model(rows)
        self.assertEqual((model.n, dropped), (len(rows), 0))
        self.assertEqual(model.span_max, max(row[0][1] for row in rows))
        # One spike at a short prefix goes; the long prefixes still stay.
        model, dropped = fit._steady_layer_model(rows + [([1.0, 8.0], 6.0)])
        self.assertEqual((model.n, dropped), (len(rows), 1))
        self.assertEqual(model.span_max, max(row[0][1] for row in rows))
        # Too few samples to fit: nothing is judged.
        model, dropped = fit._steady_layer_model([([1.0, 8.0], 1.0), ([1.0, 8.0], 9.0)])
        self.assertEqual((model.n, dropped), (2, 0))

    def test_dropped_spikes_do_not_count_toward_the_cell(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        state, _stale = fit._adopt_run(scheduler, run)
        for cell in state.required_h:
            for _ in range(4):
                fit.prefit_record_h(scheduler, *cell, 12.5)
        key = (8, "graph", 1)
        for length, target in _layer_points(fit._LAYER_CELL_SAMPLES - 1):
            fit.prefit_record_layer(scheduler, *key, [1.0, length], target)
        for _ in range(3):
            fit.prefit_record_layer(scheduler, *key, [1.0, 100.0], 35.0)
        self.assertEqual(state.layers[key].n, fit._LAYER_CELL_SAMPLES - 1)
        status = fit.commit_prefit(scheduler, run, 1)
        self.assertEqual(status["reason"], "missing")
        self.assertIn([8, "graph", 1], status["missing_layers"])

    def test_fit_file_needs_matching_ells(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        fit.commit_prefit(scheduler, run, 1)
        payload = json.loads(Path(self._path).read_text())
        for broken in (None, [1]):
            if broken is None:
                payload["h"][0].pop("ells", None)
            else:
                payload["h"][0]["ells"] = broken
            Path(self._path).write_text(json.dumps(payload))
            reset_policy()
            scheduler._clear_fit_installed = False
            scheduler._clear_fit_ready = False
            scheduler._clear_fit_pending = None
            fit.load_draft_part(scheduler)
            fit.on_target_info(scheduler, scheduler._clear_target_header)
            self.assertFalse(scheduler._clear_fit_ready)

    def test_online_samples_replayed_after_commit_keep_prefixes(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        fit.note_online_h(scheduler, 1, 16, 256, 30.0, ell=150)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        self.assertEqual(policy._clock[(1, 16, 256)][-1], 30.0)
        self.assertEqual(policy._clock_ell[(1, 16, 256)][-1], 150)

    def test_commit_and_file_install_freeze_the_prefit_slope(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        key = (8, "graph", 1)
        prefit_slope = scheduler._clear_prefit.layers[key].coefficients()[1]
        fit.note_online_layer(scheduler, 8, "graph", 1, [1.0, 20.0], 3.0)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        committed = scheduler._clear_ledger.layer_models[key]
        self.assertEqual(committed.n, fit._LAYER_CELL_SAMPLES + 1)
        self.assertIsNotNone(committed.slope_prior)
        self.assertAlmostEqual(committed.slope_prior[1], prefit_slope)
        self.assertGreater(committed.slope_prior[2], 0.0)

        reset_policy()
        scheduler._clear_ledger.layer_models = {}
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_ready = False
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, scheduler._clear_target_header)
        self.assertTrue(scheduler._clear_fit_ready)
        loaded = scheduler._clear_ledger.layer_models[key]
        self.assertIsNotNone(loaded.slope_prior)
        self.assertAlmostEqual(loaded.slope_prior[1], prefit_slope)

    def test_replay_cuts_online_spikes_against_the_installed_fit(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        key = (8, "graph", 1)
        features = [1.0, 20.0]
        base = scheduler._clear_prefit.layers[key].predict(features)
        self.assertGreater(base, 0.0)
        fit.note_online_layer(scheduler, 8, "graph", 1, features, 10.0 * base)
        real = ledger_module.clip_layer_sample
        calls = []

        def spy(model, feats, measured):
            before = model.predict(feats)
            out = real(model, feats, measured)
            calls.append((before, out))
            return out

        with patch.object(ledger_module, "clip_layer_sample", side_effect=spy):
            self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        self.assertEqual(len(calls), 1)
        installed_pred, (target, clipped) = calls[0]
        self.assertTrue(clipped)
        self.assertAlmostEqual(target, ledger_module.LAYER_SPIKE_RATIO * installed_pred)
        committed = scheduler._clear_ledger.layer_models[key]
        self.assertEqual(committed.n, fit._LAYER_CELL_SAMPLES + 1)
        # Uncut, the 10x sample would lift this point by about 0.18x on the
        # cell's ~49 equivalent samples; cut, by about 0.01x.
        self.assertLess(committed.predict(features), 1.1 * base)

    def test_slope_prior_switch_off_installs_plain_fits(self):
        os.environ["SGLANG_CLEAR_LAYER_SLOPE_PRIOR"] = "0"
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        for model in scheduler._clear_ledger.layer_models.values():
            self.assertIsNone(model.slope_prior)

    def test_header_mismatch_refuses_the_file(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler)
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        payload["header"]["ks"] = [2]
        Path(self._path).write_text(json.dumps(payload))
        reset_policy()
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_pending = None
        fit.load_draft_part(scheduler)
        self.assertIsNone(scheduler._clear_fit_pending)
        fit.on_target_info(scheduler, fit.target_info(scheduler))
        self.assertFalse(scheduler._clear_fit_ready)
        self.assertEqual(policy._clock, {})

    def test_failed_replace_keeps_the_old_file(self):
        Path(self._path).write_text('{"old": true}\n')
        scheduler = self._scheduler()
        run = self._tiny(scheduler)
        self._fill(scheduler, run)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.os.replace",
            side_effect=OSError("disk"),
        ):
            status = fit.commit_prefit(scheduler, run, 1)
        self.assertFalse(status["ready"])
        self.assertEqual(status["reason"], "write_failed")
        self.assertFalse(scheduler._clear_fit_ready)
        self.assertEqual(json.loads(Path(self._path).read_text()), {"old": True})
        self.assertFalse(os.path.exists(self._path + ".tmp"))

    def test_online_updates_do_not_write(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler)
        self._fill(scheduler, run)
        policy.observe_verify(1, 2, 256, 99.0)
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.os.replace",
            wraps=os.replace,
        ) as repl:
            status = fit.commit_prefit(scheduler, run, 1)
            self.assertEqual(repl.call_count, 1)
        self.assertTrue(status["ready"])
        payload = json.loads(Path(self._path).read_text())
        cells = {(row["b"], row["k"], row["bucket"]) for row in payload["h"]}
        self.assertNotIn((1, 2, 256), cells)
        self.assertNotIn(99.0, payload["h"][0]["samples_ms"])

    def test_repeat_commit_writes_once(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler)
        self._fill(scheduler, run)
        policy.observe_price(1, 4.0, 2.0)
        self.assertIsNotNone(policy.theta(1))
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.os.replace",
            wraps=os.replace,
        ) as repl:
            first = fit.commit_prefit(scheduler, run, 1)
            second = fit.commit_prefit(scheduler, run, 2)
            self.assertEqual(repl.call_count, 1)
        self.assertTrue(first["ready"])
        self.assertTrue(first["written"])
        self.assertTrue(second["ready"])
        self.assertEqual(second["seq"], 2)
        self.assertIsNone(policy.theta(1))
        self.assertEqual(policy._clock[(1, 8, 256)], [12.5, 12.5, 12.5, 12.5])
        self.assertTrue(scheduler._clear_fit_ready)

    def test_missing_cell_does_not_write(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, ks=[16, 32], capture=(1,))
        state, _stale = fit._adopt_run(scheduler, run)
        for cell in state.required_h:
            for _ in range(3):
                fit.prefit_record_h(scheduler, *cell, 12.5)
        status = fit.commit_prefit(scheduler, run, 1)
        self.assertFalse(status["ready"])
        self.assertEqual(status["reason"], "missing")
        self.assertTrue(status["missing_h"] or status["missing_layers"])
        self.assertFalse(Path(self._path).is_file())
        self.assertFalse(scheduler._clear_fit_ready)
        for cell in state.required_h:
            fit.prefit_record_h(scheduler, *cell, 12.5)
        self._fill_layers = None
        for cell in state.required_layers:
            for length, target in _layer_points():
                fit.prefit_record_layer(
                    scheduler, cell[0], cell[1], cell[2], [1.0, length], target
                )
        layer_key = state.required_layers[0]
        state.layers[layer_key].n = fit._LAYER_CELL_SAMPLES - 1
        short = fit.commit_prefit(scheduler, run, 2)
        self.assertEqual(short["reason"], "missing")
        self.assertTrue(short["missing_layers"])
        self.assertFalse(Path(self._path).is_file())
        self.assertFalse(scheduler._clear_fit_ready)

    def test_eight_verifies_still_refill_when_draft_is_short(self):
        buckets = (256, 320)
        with patch.dict(os.environ, {"SGLANG_NPU_TREE_GRAPH_KV_BUCKETS": "256,320"}):
            scheduler = self._scheduler()
            self._tiny(scheduler)
            scheduler.sr_session_id = "sess"
            cfg = fit.prefit_config(scheduler)
            scanned = []
            commits = []

            def generate(_url, _method, payload, _timeout, _api_key):
                rid = payload["rid"][0]
                parsed = fit.parse_rid(rid)
                if parsed["kind"] == "v":
                    scan = fit.prefit_plan(
                        scheduler, [SimpleNamespace(rid=rid)], 1, 0, buckets
                    )
                    self.assertEqual(scan["phase"], "warmup")
                    bucket = scan["bucket"]
                    self.assertEqual(parsed["prefix"], 248 if bucket == 320 else 128)
                    self.assertFalse(Path(self._path).exists())
                    count = 4 if bucket == 256 else 1 if bucket in scanned else 3
                    scanned.append(bucket)
                    for _ in range(count):
                        fit.prefit_record_h(scheduler, 1, 8, bucket, 12.5, scan)
                return [{"meta_info": {"spec_verify_ct": 8}}]

            def control(op, run, seq, fingerprint):
                if op == "begin":
                    return fit.begin_prefit(scheduler, run, fingerprint, "sess", seq)
                self.assertEqual(op, "commit")
                status = fit.commit_prefit(scheduler, run, seq, "sess", fingerprint)
                commits.append(status)
                return status

            with (
                patch.object(prefit, "_wait_until"),
                patch.object(prefit, "_request", side_effect=generate),
                patch.object(fit, "_store_fit", wraps=fit._store_fit) as store,
            ):
                result = prefit.run_prefit(cfg, submit_control=control, session_id="sess")
            store.assert_called_once()

        self.assertEqual(result, "ready")
        self.assertEqual(scanned, [256, 320, 320])
        self.assertEqual([status["reason"] for status in commits], ["missing", "ready"])
        self.assertEqual(commits[0]["missing_h"], [[1, 8, 320]])
        self.assertEqual(commits[0]["refill_groups"], [["v", 1, 248, 8]])

    def test_old_target_header_reopens_prefit(self):
        scheduler = self._scheduler()
        scheduler.server_args.attention_backend = "triton"
        scheduler.server_args.disable_cuda_graph = True
        scheduler.server_args.cuda_graph_bs = [1, 2, 4]
        run = self._tiny(scheduler)
        self._fill(scheduler, run)
        self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
        payload = json.loads(Path(self._path).read_text())
        self.assertIn("disable_cuda_graph", payload["header"]["target"])
        self.assertIn("attention_backend", payload["header"]["draft"])
        self.assertTrue(payload["header"]["target"]["disable_cuda_graph"])
        self.assertNotIn("prefit_batches", payload["header"]["target"])
        for key in (
            "disable_cuda_graph",
            "attention_backend",
            "page_size",
            "cuda_graph_bs",
        ):
            payload["header"]["target"].pop(key, None)
        Path(self._path).write_text(json.dumps(payload))
        reset_policy()
        scheduler._clear_fit_installed = False
        fit.load_draft_part(scheduler)
        self.assertIn("greedy", scheduler._clear_fit_files)
        fit.on_target_info(scheduler, fit.target_info(scheduler))
        self.assertFalse(scheduler._clear_fit_ready)

    def test_prefit_config_copies_api_key(self):
        scheduler = self._scheduler()
        scheduler.server_args.api_key = "secret"
        self.assertEqual(fit.prefit_config(scheduler).api_key, "secret")
        scheduler.server_args.api_key = "  "
        self.assertIsNone(fit.prefit_config(scheduler).api_key)

    def test_prefit_driver_publishes_terminal_state_for_its_run(self):
        class ImmediateThread(_Thread):
            def start(self):
                self.target()

        for current_session in ("sess", "new-session"):
            with self.subTest(session=current_session):
                scheduler = self._scheduler()
                scheduler.sr_session_id = "sess"

                def run_prefit(_cfg, *, submit_control, **_kwargs):
                    submit_control("begin", "run", 0, "fingerprint")
                    scheduler.sr_session_id = current_session
                    return "ready"

                with patch.object(fit.threading, "Thread", ImmediateThread), patch.object(
                    prefit, "run_prefit", side_effect=run_prefit
                ), patch.dict(os.environ, {"SGLANG_CLEAR_AUTO_PREFIT": "1"}):
                    self.assertTrue(fit.start_prefit_driver(scheduler))

                expected = (
                    ("sess", "ready", "prefit", "run")
                    if current_session == "sess"
                    else ("sess", "prefitting", "need_prefit", None)
                )
                self.assertEqual(scheduler._clear_fit_snapshot, expected)

    def test_no_pending_fit_keeps_header_without_building_plan(self):
        scheduler = self._scheduler()
        header = fit.target_info(scheduler)
        scheduler._clear_fit_ready = True
        scheduler._clear_fit_installed = True
        scheduler._clear_fit_plan_fp = "old"
        active_run = object()
        scheduler._clear_prefit = active_run
        model = _new_layer_model()
        scheduler._clear_ledger.layer_models[(8, "graph", 1)] = model
        policy.observe_verify(1, 8, 256, 12.5)
        policy.observe_q(1, 8, 3.0)

        with patch.object(fit, "draft_plan") as plan, patch.object(fit.logger, "info") as log:
            fit.on_target_info(scheduler, header)
            fit.on_target_info(scheduler, dict(header, page_size=128))
        plan.assert_not_called()
        log.assert_not_called()
        self.assertEqual(scheduler._clear_target_header["page_size"], 128)
        self.assertFalse(scheduler._clear_fit_ready)
        self.assertFalse(scheduler._clear_fit_installed)
        self.assertIsNone(scheduler._clear_fit_plan_fp)
        self.assertIs(scheduler._clear_prefit, active_run)
        self.assertIs(scheduler._clear_ledger.layer_models[(8, "graph", 1)], model)
        self.assertEqual(policy.predict_hold_ms(1, 8, 256), 12.5)
        self.assertEqual(policy.predict_q_ms(1, 8), 3.0)

    def test_pending_fit_is_revalidated_with_one_plan_and_logs_new_rejections(self):
        scheduler = self._scheduler()
        header = fit.target_info(scheduler)
        scheduler._clear_fit_pending = {"payload": {"schema": 2}, "target": header}
        with patch.object(fit, "draft_plan", wraps=fit.draft_plan) as plan, patch.object(
            fit.logger, "info"
        ) as log:
            fit.on_target_info(scheduler, header)
            fit.on_target_info(scheduler, dict(header))
            self.assertEqual(log.call_count, 1)
            fit.on_target_info(scheduler, dict(header, page_size=128))
        self.assertEqual(plan.call_count, 3)
        self.assertEqual(log.call_count, 2)
        self.assertFalse(scheduler._clear_fit_ready)

    def test_same_target_keeps_fits(self):
        scheduler = self._scheduler()
        header = fit.target_info(scheduler)
        scheduler._clear_target_header = header
        policy.observe_verify(1, 8, 256, 12.5)
        policy.observe_q(1, 8, 3.0)
        model = _new_layer_model()
        scheduler._clear_ledger.layer_models[(8, "graph", 1)] = model
        scheduler._clear_ledger.open = object()
        policy.on_external_event(
            scheduler, SimpleNamespace(target_info=dict(header))
        )
        self.assertEqual(policy._clock[(1, 8, 256)], [12.5])
        self.assertEqual(policy.predict_q_ms(1, 8), 3.0)
        self.assertIn((8, "graph", 1), scheduler._clear_ledger.layer_models)
        self.assertIsNone(scheduler._clear_ledger.open)

        policy.on_external_event(
            scheduler, SimpleNamespace(target_info={"backend": "other", "tp": 2})
        )
        self.assertEqual(policy._clock, {})
        self.assertEqual(policy._q_raw, {})
        self.assertEqual(policy.predict_q_ms(1, 8), 0.0)
        self.assertEqual(scheduler._clear_ledger.layer_models, {})

    def test_auto_prefit_starts_from_the_handshake(self):
        scheduler = self._scheduler()
        calls = []

        def _query():
            calls.append(scheduler._clear_fit_state)
            return SimpleNamespace(fit_status={"state": "need_prefit", "ready": False})

        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.threading.Thread",
            _Thread,
        ):
            fit.fit_idle(scheduler, 0.0, _query)
            self.assertEqual(scheduler._clear_fit_state, "prefitting")
            self.assertTrue(scheduler._clear_prefit_thread.is_alive())
            fit.fit_idle(scheduler, 1.0, _query)
            self.assertEqual(calls, ["querying"])
            os.environ["SGLANG_CLEAR_AUTO_PREFIT"] = "0"
            scheduler._clear_fit_state = "querying"
            scheduler._clear_prefit_thread = None
            fit.apply_fit_query(
                scheduler,
                SimpleNamespace(fit_status={"state": "need_prefit"}),
                2.0,
            )
        self.assertEqual(scheduler._clear_fit_state, "failed")
        self.assertEqual(scheduler._clear_fit_reason, "auto_prefit_off")

    def test_stale_and_user_rounds_stay_out_of_the_run(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler)
        fit._adopt_run(scheduler, run)
        mixed = fit.prefit_plan(
            scheduler,
            [
                SimpleNamespace(rid=f"clearfit-{run}-v-1-128-8-0"),
                SimpleNamespace(rid="user-1"),
            ],
            2,
            0,
            (256,),
        )
        self.assertEqual(mixed["phase"], "mixed")
        other = fit.draft_plan(scheduler).fingerprint + "2"
        fit._adopt_run(scheduler, other)
        stale = fit.prefit_plan(
            scheduler,
            [SimpleNamespace(rid=f"clearfit-{run}-v-1-128-8-0")],
            1,
            0,
            (256,),
        )
        self.assertEqual(stale["phase"], "stale")
        self.assertEqual(scheduler._clear_prefit.h, {})
        scheduler._clear_fit_ready = True
        fit.abandon_prefit(scheduler, run)
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertEqual(scheduler._clear_prefit.run, other)
        policy.observe_verify(1, 2, 256, 99.0)
        self._fill(scheduler, other)
        fit.commit_prefit(scheduler, other, 1)
        payload = json.loads(Path(self._path).read_text())
        self.assertNotIn(99.0, payload["h"][0]["samples_ms"])

    def test_schema_one_and_narrow_cache_need_prefit(self):
        scheduler = self._scheduler()
        run = self._tiny(scheduler, batches=1)
        self._fill(scheduler, run)
        fit.commit_prefit(scheduler, run, 1)
        payload = json.loads(Path(self._path).read_text())
        payload["schema"] = 1
        payload["header"]["schema"] = 1
        Path(self._path).write_text(json.dumps(payload))
        reset_policy()
        scheduler._clear_fit_installed = False
        scheduler._clear_fit_pending = None
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, fit.target_info(scheduler))
        self.assertFalse(scheduler._clear_fit_ready)

        payload["schema"] = fit._FIT_SCHEMA
        payload["header"]["schema"] = fit._FIT_SCHEMA
        Path(self._path).write_text(json.dumps(payload))
        scheduler.max_running_requests = 4
        scheduler._clear_target_header = fit.target_info(scheduler)
        scheduler._clear_fit_installed = False
        fit.load_draft_part(scheduler)
        fit.on_target_info(scheduler, scheduler._clear_target_header)
        self.assertFalse(scheduler._clear_fit_ready)

    def test_plan_mismatch_and_batch_limit(self):
        scheduler = self._scheduler()
        self._tiny(scheduler, batches=1)
        status = fit.commit_prefit(scheduler, "ffffffff1", 1)
        self.assertEqual(status["reason"], "plan_mismatch")
        self.assertFalse(Path(self._path).is_file())
        plan = prefit.build_plan(
            prefit.PlanInputs(
                batches=(1,),
                ks=(2, 4, 8, 16, 32, 64),
                widths=(2, 4, 8, 16, 32, 64),
                buckets=(256, 512, 1024, 2048, 4096),
                max_depth=8,
            )
        )
        self.assertEqual(len(plan.required_h), 30)
        self.assertTrue(all(cell[0] == 1 for cell in plan.required_h))
        self.assertTrue(any(reason == "batch_limit" for _cell, reason in plan.skipped_h))

    def test_driver_retries_missing_and_abandons_timeouts(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8, 16),
            widths=(2, 8),
            batches=(1,),
            token_range=(1, 2),
            fit_timeout_s=0.01,
        )
        plan = prefit.plan_from_config(cfg)
        seen = []
        posts = []

        def fake_group(group_cfg, group, rng, run, n0):
            del group_cfg, rng, run
            seen.append((group["kind"], group.get("k"), n0))
            return {"steps": 8, "retries": 1, "step_target_met": True}

        def fake_control(group_cfg, run, kind, seq, rng, fingerprint=""):
            del group_cfg, rng, fingerprint
            posts.append((kind, run, seq))
            return True

        answers = [
            {
                "ready": False,
                "reason": "missing",
                "missing_h": [[1, 8, 256]],
                "missing_layers": [],
                "refill_groups": [["v", 1, 128, 8]],
            },
            {"ready": True, "reason": "ready"},
        ]

        def wait_status(run, seq, timeout):
            del run, seq, timeout
            return answers.pop(0)

        with patch.object(prefit, "_wait_until"), patch.object(
            prefit, "_run_group", side_effect=fake_group
        ), patch.object(prefit, "_post_control", side_effect=fake_control), self.assertLogs(
            prefit.logger, level="INFO"
        ) as logs:
            result = prefit.run_prefit(cfg, plan=plan, wait_status=wait_status)
        self.assertEqual(result, "ready")
        commits = [
            json.loads(entry.split("[CLEAR prefit_commit] ", 1)[1])
            for entry in logs.output
            if "[CLEAR prefit_commit]" in entry
        ]
        refills = [
            json.loads(entry.split("[CLEAR prefit_refill_group] ", 1)[1])
            for entry in logs.output
            if "[CLEAR prefit_refill_group]" in entry
        ]
        self.assertEqual([event["reason"] for event in commits], ["missing", "ready"])
        self.assertEqual(commits[0]["missing_h"], [[1, 8, 256]])
        self.assertEqual(commits[0]["refill_groups"], [["v", 1, 128, 8]])
        self.assertEqual(commits[1]["refill_groups"], [])
        self.assertEqual(
            refills,
            [
                {
                    "run": commits[0]["run"],
                    "commit_seq": 1,
                    "group_id": ["v", 1, 128, 8],
                    "attempts": 1,
                    "steps": 8,
                    "step_target_met": True,
                }
            ],
        )
        kinds = [item[0] for item in seen]
        self.assertIn("v", kinds)
        rerun = [item for item in seen if item[1] == 8]
        self.assertGreaterEqual(len(rerun), 2)
        self.assertGreater(rerun[-1][2], rerun[0][2])
        self.assertEqual([item[0] for item in posts], ["begin", "commit", "commit"])

        posts.clear()

        def wait_timeout(run, seq, timeout):
            del run, seq, timeout
            return None

        with patch.object(prefit, "_wait_until"), patch.object(
            prefit, "_run_group", side_effect=fake_group
        ), patch.object(prefit, "_post_control", side_effect=fake_control):
            failed = prefit.run_prefit(cfg, plan=plan, wait_status=wait_timeout)
        self.assertEqual(failed, "timeout")
        self.assertEqual([item[0] for item in posts], ["begin", "commit", "commit", "status"])
        self.assertNotIn("abandon", [item[0] for item in posts])

    def test_fit_status_and_idle_handshake(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            parse_fit_status,
        )

        request = ClearBatchRequest(
            session_id="s",
            rpc_seq=4,
            action=ClearAction.FIT,
            target_info={"backend": "cpu", "tp": 1, "prefit_batches": [1, 2]},
        )
        decoded = ClearBatchRequest.from_dict(request.to_dict())
        self.assertEqual(decoded.action, ClearAction.FIT)
        self.assertEqual(decoded.target_info["prefit_batches"], [1, 2])
        reply = ClearBatchReply(
            session_id="s",
            rpc_seq=4,
            fit_status={
                "run": "abcd12341",
                "seq": 1,
                "ready": False,
                "reason": "missing",
                "state": "need_prefit",
                "missing_h": [[1, 8, 256]],
                "written": False,
            },
        )
        again = ClearBatchReply.from_dict(reply.to_dict())
        self.assertEqual(again.fit_status["state"], "need_prefit")
        self.assertEqual(again.fit_status["missing_h"], [[1, 8, 256]])
        self.assertIsNone(parse_fit_status("nope"))
        self.assertTrue(
            fit.target_headers_match(
                {"backend": "cpu", "tp": 1, "prefit_batches": [1]},
                {"backend": "cpu", "tp": 1, "prefit_batches": [1, 4]},
            )
        )

        scheduler = self._scheduler()
        scheduler.sr_speculation_stopped = False
        queries = []

        def query():
            queries.append(scheduler._clear_fit_state)
            if len(queries) < 3:
                return None
            return SimpleNamespace(fit_status={"state": "ready", "reason": "cached"})

        fit.fit_idle(scheduler, 0.0, query)
        self.assertEqual(scheduler._clear_fit_state, "retry")
        fit.fit_idle(scheduler, 4.0, query)
        self.assertEqual(len(queries), 1)
        fit.fit_idle(scheduler, 5.0, query)
        self.assertEqual(scheduler._clear_fit_state, "retry")
        fit.fit_idle(scheduler, 5.0 + 10.0, query)
        self.assertEqual(scheduler._clear_fit_state, "ready")

        quiet = self._scheduler()
        quiet.sr_speculation_stopped = False

        def time_out():
            return None

        fit.fit_idle(quiet, 0.0, time_out)
        fit.fit_idle(quiet, 5.0, time_out)
        fit.fit_idle(quiet, 15.0, time_out)
        self.assertEqual(quiet._clear_fit_state, "no_reply")
        fit.fit_idle(quiet, 20.0, time_out)
        self.assertEqual(quiet._clear_fit_state, "no_reply")
        fit.fit_idle(quiet, 15.0 + 60.0, time_out)
        self.assertEqual(quiet._clear_fit_state, "no_reply")

        scheduler._clear_fit_state = "ready"
        fit.note_prefill_fit(scheduler, SimpleNamespace(fit_ready=None, fit_status=None))
        self.assertEqual(scheduler._clear_fit_state, "legacy")
        scheduler._clear_fit_state = "ready"
        fit.note_prefill_fit(scheduler, SimpleNamespace(fit_ready=False, fit_status={"ready": False}))
        self.assertEqual(scheduler._clear_fit_state, "querying")

        scheduler.sr_speculation_stopped = True
        fit.fit_idle(scheduler, 100.0, query)
        self.assertEqual(scheduler._clear_fit_state, "breaker")
        scheduler.sr_speculation_stopped = False
        fit.fit_idle(
            scheduler,
            100.0,
            lambda: SimpleNamespace(fit_status={"state": "ledger_off"}),
        )
        self.assertEqual(scheduler._clear_fit_state, "disabled")

    def test_width_sixty_four_is_four_layers_and_skips_uncaptured(self):
        self.assertEqual(prefit.depth_for_width(16, 64, 8), prefit.PREFIT_WIDTH_MIN_DEPTH)
        self.assertEqual(prefit.depth_for_width(16, 64, 8), 4)
        self.assertEqual(prefit.depth_for_width(16, 2, 8), 7)
        self.assertLess(prefit.depth_for_width(16, 64, 2), 2)
        scheduler = SimpleNamespace(
            server_args=_args(),
            _clear_fit_ready=False,
            _clear_prefit=None,
            _clear_layer_capture_bs=(),
        )
        scheduler.server_args.clear_tree_widths = [2, 4, 8, 16, 32, 64]
        run = "abcd12341"
        _begin_scan(scheduler, run)
        reqs = [SimpleNamespace(rid=f"clearfit-{run}-w-1-128-0")]
        info = None
        for _ in range(17):
            info = fit.prefit_plan(scheduler, reqs, 1, 0, (256,))
        self.assertEqual(info["width"], 64)
        self.assertEqual(info["depth"], 4)
        plan = fit.draft_plan(scheduler)
        required, skipped = fit.layer_requirements(scheduler, plan)
        self.assertEqual(required, [])
        self.assertTrue(skipped)
        self.assertTrue(all(reason == "no_graph" for _cell, reason in skipped))
        scheduler._clear_layer_capture_bs = (1,)
        scheduler._clear_prefit = None
        scheduler._clear_prefit_seen = []
        required, skipped = fit.layer_requirements(scheduler, plan)
        self.assertEqual(required, [])
        self.assertTrue(all(reason == "no_graph" for _cell, reason in skipped))
        scheduler._clear_layer_capture_pairs = tuple(
            (int(width), 1) for width in scheduler.server_args.clear_tree_widths
        )
        required, skipped = fit.layer_requirements(scheduler, plan)
        self.assertTrue(any(cell[0] == 64 and cell[2] == 1 for cell in required))
        self.assertFalse(any(reason == "no_graph" for _cell, reason in skipped))


class ClearTreeFitSyncTest(CustomTestCase):
    def test_control_round_trip_and_rid_has_no_control_meaning(self):
        request = ClearBatchRequest(
            session_id="sess",
            rpc_seq=3,
            action=ClearAction.CONTROL,
            control={
                "op": "commit",
                "run": "sess_abcd1234_1",
                "seq": 2,
                "fingerprint": "abcd1234",
            },
        )
        decoded = ClearBatchRequest.from_dict(request.to_dict())
        self.assertEqual(decoded.action, ClearAction.CONTROL)
        self.assertEqual(decoded.control["op"], "commit")
        self.assertIsNone(fit.parse_rid("clearfit-abcd12341-commit-1"))
        self.assertIsNone(fit.parse_rid("clearfit-abcd12341-abandon-1"))

    def test_rid_commit_does_not_change_ready(self):
        reset_policy()
        scheduler = ClearTreeFitFileTest()._scheduler()
        scheduler._clear_fit_ready = True
        scheduler._clear_fit_installed = True
        note_packet(
            scheduler,
            ClearBatchRequest(
                session_id="sess",
                rpc_seq=1,
                action=ClearAction.PREFILL,
                reqs=[ClearDraftRequest(rid="clearfit-abcd12341-commit-1")],
            ),
        )
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertTrue(scheduler._clear_fit_installed)
        fit.abandon_prefit(scheduler, "missing-run")
        self.assertTrue(scheduler._clear_fit_ready)
        self.assertTrue(scheduler._clear_fit_installed)

    def test_control_commit_checks_session_and_refuses_cancel_after_write(self):
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler)
            case._fill(scheduler, run)
            fingerprint = fit.draft_plan(scheduler).fingerprint
            begun = fit.execute_control(
                scheduler,
                ClearBatchRequest(
                    session_id="sess",
                    rpc_seq=1,
                    action=ClearAction.CONTROL,
                    control={
                        "op": "begin",
                        "run": run,
                        "seq": 0,
                        "fingerprint": fingerprint,
                    },
                ),
            )
            self.assertEqual(begun["reason"], "begun")
            wrong = fit.execute_control(
                scheduler,
                ClearBatchRequest(
                    session_id="",
                    rpc_seq=2,
                    action=ClearAction.CONTROL,
                    control={
                        "op": "commit",
                        "run": run,
                        "seq": 1,
                        "fingerprint": fingerprint,
                    },
                ),
            )
            self.assertEqual(wrong["reason"], "bad_control")
            self.assertFalse(Path(case._path).is_file())
            other = fit.execute_control(
                scheduler,
                ClearBatchRequest(
                    session_id="sess",
                    rpc_seq=3,
                    action=ClearAction.CONTROL,
                    control={
                        "op": "commit",
                        "run": "other-run",
                        "seq": 1,
                        "fingerprint": fingerprint,
                    },
                ),
            )
            self.assertEqual(other["reason"], "stale_run")
            status = fit.execute_control(
                scheduler,
                ClearBatchRequest(
                    session_id="sess",
                    rpc_seq=4,
                    action=ClearAction.CONTROL,
                    control={
                        "op": "commit",
                        "run": run,
                        "seq": 1,
                        "fingerprint": fingerprint,
                    },
                ),
            )
            self.assertTrue(status["ready"])
            cancelled = fit.abandon_prefit(scheduler, run, session="sess")
            self.assertEqual(cancelled["reason"], "committed")
            self.assertTrue(scheduler._clear_fit_ready)
            self.assertTrue(scheduler._clear_fit_installed)
        finally:
            case.tearDown()

    def test_bucket_span_rpc_limit_and_graph_refill(self):
        plan = prefit.build_plan(
            prefit.PlanInputs(
                batches=(1,),
                ks=(8,),
                widths=(8,),
                buckets=(256, 320),
                max_depth=8,
            )
        )
        self.assertIn((1, 8, 320), plan.required_h)
        moved = next(g for g in plan.groups if g.get("bucket") == 320)
        self.assertEqual((moved["prefix"], moved["max_new"]), (248, 16))
        self.assertEqual(prefit.recorded_span(248, 8, 16), (257, 273))
        narrow = prefit.build_plan(prefit.PlanInputs((1,), (8,), (8,), (256, 272), 8))
        self.assertNotIn((1, 8, 272), narrow.required_h)
        self.assertIn(((1, 8, 272), "bucket_span"), narrow.skipped_h)
        limited = prefit.build_plan(
            prefit.PlanInputs(
                batches=(1, 2, 4),
                ks=(8,),
                widths=(8,),
                buckets=(256,),
                max_depth=8,
                rpc_batch_limit=2,
            )
        )
        self.assertTrue(limited.groups)
        self.assertTrue(all(int(group["b"]) <= 2 for group in limited.groups))
        self.assertTrue(all(int(cell[0]) <= 2 for cell in limited.required_h))
        for group in plan.groups:
            if int(group["b"]) == 1 and group["kind"] == "v":
                group["produces_layers"] = [(8, "graph", 4)]
                break
        refill = prefit.groups_for_missing(
            plan, [], [[8, "graph", 4]], b_to_g=[[1, 4]]
        )
        self.assertTrue(refill)
        self.assertTrue(all(int(group["b"]) == 1 for group in refill))
        self.assertEqual(prefit.groups_for_missing(plan, [], [[8, "graph", 1]]), [])

    def test_same_hardware_wider_plan_is_not_ready(self):
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler, batches=1)
            case._fill(scheduler, run)
            self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
            scheduler.max_running_requests = 4
            info = fit.target_info(scheduler)
            policy.on_external_event(scheduler, SimpleNamespace(target_info=info))
            self.assertFalse(scheduler._clear_fit_installed)
            self.assertFalse(scheduler._clear_fit_ready)
        finally:
            case.tearDown()

    def test_corrupt_layer_file_does_not_replace_memory(self):
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler, ks=[16, 32], capture=(1,))
            case._fill(scheduler, run)
            self.assertTrue(fit.commit_prefit(scheduler, run, 1)["ready"])
            payload = json.loads(Path(case._path).read_text())
            payload["layers"][0]["xtx"] = [[1.0]]
            Path(case._path).write_text(json.dumps(payload))
            policy.observe_verify(1, 16, 256, 4.5)
            kept = list(policy._clock[(1, 16, 256)])
            reset_policy()
            policy.observe_verify(1, 8, 256, 9.0)
            scheduler._clear_fit_installed = False
            scheduler._clear_fit_pending = None
            scheduler._clear_ledger.layer_models = {"keep": object()}
            fit.load_draft_part(scheduler)
            fit.on_target_info(scheduler, scheduler._clear_target_header)
            self.assertFalse(scheduler._clear_fit_ready)
            self.assertFalse(scheduler._clear_fit_installed)
            self.assertEqual(policy._clock[(1, 8, 256)], [9.0])
            self.assertNotIn((1, 16, 256), policy._clock)
            self.assertEqual(list(scheduler._clear_ledger.layer_models), ["keep"])
            self.assertNotEqual(kept, [])
        finally:
            case.tearDown()

    def test_timeout_queries_status_and_keeps_a_written_run(self):
        cfg = prefit.PrefitConfig(
            url="http://127.0.0.1:9",
            buckets=(256,),
            max_depth=8,
            ks=(8,),
            widths=(8,),
            batches=(1,),
            token_range=(1, 2),
            fit_timeout_s=0.01,
        )
        plan = prefit.plan_from_config(cfg)
        posts = []

        def fake_group(*args, **kwargs):
            del args, kwargs
            return {"kind": "v", "b": 1, "steps": 8, "retries": 1}

        def fake_control(group_cfg, run, kind, seq, rng, fingerprint=""):
            del group_cfg, rng, fingerprint
            posts.append(kind)
            if kind == "begin":
                return {"reason": "begun", "ready": False, "run": run, "seq": seq}
            if kind == "commit":
                return None
            if kind == "status":
                return {
                    "ready": True,
                    "written": True,
                    "reason": "ready",
                    "run": run,
                    "seq": seq,
                }
            return {"reason": kind, "ready": False, "run": run, "seq": seq}

        with patch.object(prefit, "_wait_until"), patch.object(
            prefit, "_run_group", side_effect=fake_group
        ), patch.object(prefit, "_post_control", side_effect=fake_control):
            result = prefit.run_prefit(
                cfg,
                plan=plan,
                wait_status=lambda run, seq, timeout: None,
                session_id="cli1",
            )
        self.assertEqual(result, "ready")
        self.assertEqual(posts, ["begin", "commit", "commit", "status"])
        self.assertNotIn("abandon", posts)

    def test_fit_then_next_rpc_keeps_every_rank_in_step(self):
        from collections import deque

        pipe = deque()

        def _broadcast(rank, value):
            if rank == 0:
                pipe.append(value)
                return value
            if not pipe:
                raise AssertionError("rank entered a collective the leader skipped")
            return pipe.popleft()

        def _rank(rank):
            return SimpleNamespace(
                tp_size=2,
                tp_rank=rank,
                sr_rpc_seq=0,
                sr_session_id="sess",
                sr_speculation_stopped=False,
                server_args=_args(),
                max_running_requests=1,
                _sr_broadcast_obj=lambda value, rank=rank: _broadcast(rank, value),
                _clear_fit_state="unknown",
                _clear_fit_reason=None,
                _clear_fit_run=None,
                _clear_fit_timeouts=0,
                _clear_fit_next_at=0.0,
            )

        leader = _rank(0)
        follower = _rank(1)
        # Same order as ClearTreeSchedulerMixin._clear_service_idle.
        control = None
        self.assertIsNone(_broadcast(0, control))
        self.assertIsNone(_broadcast(1, None))
        now = 0.0
        due = fit.fit_query_due(leader, now)
        self.assertTrue(_broadcast(0, due))
        self.assertTrue(_broadcast(1, None))
        fit_seq = fit.allocate_rpc_seq(leader)
        self.assertEqual(fit.allocate_rpc_seq(follower), fit_seq)
        reply = SimpleNamespace(
            fit_status={"state": "need_prefit", "ready": False, "reason": "need_prefit"},
            rpc_seq=fit_seq,
        )
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.threading.Thread",
            _Thread,
        ):
            fit.apply_fit_query(leader, reply, now)
            fit.mirror_fit_reply(follower, reply)
        self.assertEqual(leader.sr_rpc_seq, follower.sr_rpc_seq)
        self.assertEqual(reply.rpc_seq, leader.sr_rpc_seq)
        self.assertIsNotNone(leader._clear_prefit_thread)
        self.assertTrue(leader._clear_prefit_thread.is_alive())
        self.assertFalse(hasattr(follower, "_clear_prefit_thread"))
        self.assertEqual(follower._clear_fit_state, "prefitting")
        nxt = fit.allocate_rpc_seq(leader)
        self.assertEqual(fit.allocate_rpc_seq(follower), nxt)
        self.assertEqual(nxt, fit_seq + 1)
        self.assertEqual(leader.sr_rpc_seq, follower.sr_rpc_seq)

    def test_handshake_plan_begins_from_the_target_constructor(self):
        saved = {
            name: os.environ.get(name)
            for name in (
                "SGLANG_CLEAR_LEDGER",
                "SGLANG_CLEAR_NPU_KV_BUCKETS",
                "SGLANG_CLEAR_FIT_PATH",
            )
        }
        directory = tempfile.TemporaryDirectory()
        try:
            os.environ["SGLANG_CLEAR_LEDGER"] = "1"
            os.environ["SGLANG_CLEAR_NPU_KV_BUCKETS"] = "256,512,1024,2048,4096"
            os.environ["SGLANG_CLEAR_FIT_PATH"] = str(Path(directory.name) / "none.json")
            target = ClearTreeFitFileTest()._scheduler()
            draft = ClearTreeFitFileTest()._scheduler()
            target.server_args.standalone_remote_max_batch_size = 32
            draft.server_args.standalone_remote_max_batch_size = 32
            fit.on_target_info(draft, fit.target_info(target))
            status = fit.fit_handshake_status(draft)
            self.assertEqual(status["state"], "need_prefit")
            self.assertEqual(status["prefit_batches"], [1, 2, 4])
            with patch(
                "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.threading.Thread",
                _Thread,
            ):
                fit.apply_fit_query(
                    target, SimpleNamespace(fit_status=dict(status)), 0.0
                )
            plan = prefit.plan_from_config(fit.prefit_config(target))
            run = prefit.make_run_id("sess", plan.fingerprint, "1")
            begun = fit.begin_prefit(draft, run, plan.fingerprint, "sess", 0)
            self.assertEqual(begun["reason"], "begun")
            self.assertEqual(len(plan.required_h), 90)
            self.assertEqual(fit.draft_plan(draft).fingerprint, plan.fingerprint)
            self.assertEqual(len(fit.draft_plan(draft).required_h), 90)

            draft.max_running_requests = 1
            draft.server_args.max_running_requests = 1
            draft._clear_prefit = None
            draft._clear_prefit_seen = []
            fit.on_target_info(draft, fit.target_info(target))
            narrow = fit.fit_handshake_status(draft)
            self.assertEqual(narrow["prefit_batches"], [1])
            fit.note_joint_batches(target, narrow)
            narrow_plan = prefit.plan_from_config(fit.prefit_config(target))
            self.assertTrue(narrow_plan.required_h)
            self.assertTrue(all(cell[0] == 1 for cell in narrow_plan.required_h))
            narrow_run = prefit.make_run_id("sess", narrow_plan.fingerprint, "2")
            narrow_begun = fit.begin_prefit(
                draft, narrow_run, narrow_plan.fingerprint, "sess", 0
            )
            self.assertEqual(narrow_begun["reason"], "begun")
            self.assertEqual(fit.draft_plan(draft).fingerprint, narrow_plan.fingerprint)
        finally:
            directory.cleanup()
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_samples_stay_on_the_run_that_opened_them(self):
        scheduler = ClearTreeFitFileTest()._scheduler()
        scheduler._clear_target_header = fit.target_info(scheduler)
        untouched = fit.prefit_plan(
            scheduler,
            [SimpleNamespace(rid="clearfit-norun-v-1-128-8-0")],
            1,
            0,
            (256,),
        )
        self.assertEqual(untouched["phase"], "stale")
        self.assertIsNone(getattr(scheduler, "_clear_prefit", None))
        fingerprint = fit.draft_plan(scheduler).fingerprint
        first = prefit.make_run_id("sess", fingerprint, "1")
        scheduler.sr_session_id = "sess"
        self.assertEqual(
            fit.begin_prefit(scheduler, first, fingerprint, "sess", 0)["reason"],
            "begun",
        )
        key = next(iter(scheduler._clear_prefit.groups))
        owner = {"run": first, "session": "sess", "group_key": list(key)}
        fit.prefit_record_h(scheduler, 1, 8, 256, 3.25, owner)
        self.assertEqual(scheduler._clear_prefit.h[(1, 8, 256)], [3.25])
        second = prefit.make_run_id("sess", fingerprint, "2")
        self.assertEqual(
            fit.begin_prefit(scheduler, second, fingerprint, "sess", 0)["reason"],
            "begun",
        )
        fit.prefit_record_h(scheduler, 1, 8, 256, 9.5, owner)
        self.assertEqual(scheduler._clear_prefit.run, second)
        self.assertEqual(scheduler._clear_prefit.h, {})

    def test_control_shape_and_abandon_keep_the_request_seq(self):
        self.assertTrue(fit.shape_check_covers(ClearAction.CONTROL))
        self.assertFalse(fit.shape_check_covers(ClearAction.FIT))
        self.assertFalse(fit.shape_check_covers(ClearAction.FINISH))
        batch = ClearBatchRequest(
            session_id="sess",
            rpc_seq=3,
            action=ClearAction.CONTROL,
            spec_shape=(1, 2, 3),
            control={
                "op": "begin",
                "run": "sess_abcd1234_1",
                "seq": 7,
                "fingerprint": "abcd1234",
            },
        )
        status = fit.control_shape_status(batch)
        self.assertEqual(status["seq"], 7)
        self.assertEqual(status["reason"], "spec_shape_mismatch")
        self.assertFalse(status["ready"])

        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler)
            fingerprint = fit.draft_plan(scheduler).fingerprint
            begun = fit.begin_prefit(scheduler, run, fingerprint, "sess", 0)
            self.assertEqual(begun["reason"], "begun")
            cancelled = fit.execute_control(
                scheduler,
                ClearBatchRequest(
                    session_id="sess",
                    rpc_seq=8,
                    action=ClearAction.CONTROL,
                    control={
                        "op": "abandon",
                        "run": run,
                        "seq": 4,
                        "fingerprint": fingerprint,
                    },
                ),
            )
            self.assertEqual(cancelled["reason"], "abandon")
            self.assertEqual(cancelled["seq"], 4)
            fit.publish_fit_status(scheduler, cancelled)
            found = fit.wait_fit_status(scheduler, run, 4, 0.2)
            self.assertEqual(found["seq"], 4)
            self.assertEqual(found["reason"], "abandon")
            self.assertIsNone(fit.wait_fit_status(scheduler, run, 0, 0.05))
        finally:
            case.tearDown()

    def test_unproducible_layer_cell_is_skipped(self):
        saved = os.environ.get("SGLANG_CLEAR_NPU_KV_BUCKETS")
        os.environ["SGLANG_CLEAR_NPU_KV_BUCKETS"] = "64"
        try:
            plan = prefit.build_plan(
                prefit.PlanInputs(
                    batches=(1,),
                    ks=(8,),
                    widths=(4, 8),
                    buckets=(64,),
                    max_depth=8,
                )
            )
            scheduler = SimpleNamespace(
                server_args=_args(),
                _clear_layer_capture_bs=(1,),
                _clear_layer_capture_pairs=((4, 1), (8, 1)),
            )
            required, skipped = fit.layer_requirements(scheduler, plan)
            required = [tuple(cell) for cell in required]
            skipped = [(tuple(cell), reason) for cell, reason in skipped]
            self.assertNotIn((8, "graph", 1), required)
            self.assertIn(((8, "graph", 1), "no_group"), skipped)
            self.assertIn((4, "graph", 1), required)
            self.assertEqual(
                prefit.groups_for_missing(plan, [], [[8, "graph", 1]]), []
            )
        finally:
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_NPU_KV_BUCKETS", None)
            else:
                os.environ["SGLANG_CLEAR_NPU_KV_BUCKETS"] = saved

    def test_prefit_keep_replays_only_ordinary_samples(self):
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler)
            fingerprint = fit.draft_plan(scheduler).fingerprint
            begun = fit.begin_prefit(scheduler, run, fingerprint, "sess", 0)
            self.assertEqual(begun["reason"], "begun")
            ledger = scheduler._clear_ledger
            ledger.active_rids = {"user"}
            layer = {
                "layer": 2,
                "active": 1,
                "graph_bucket": 1,
                "w": 8,
                "sum_ell": 32,
                "host_us": 1000,
                "gpu_us": 4000,
                "path": "graph",
                "post_reply": False,
            }
            ledger.on_packet("step", ["user"], "sess", 1, [32], 8, now=1.0)
            ledger.mark_stop(1.0)
            ledger.mark_send(1.1)
            ledger.queue_layer(dict(layer))
            ledger.on_packet(
                "step",
                ["user"],
                "sess",
                2,
                [32],
                8,
                now=1.4,
                scheduler=scheduler,
            )
            self.assertEqual(policy._clock[(1, 8, 256)], [400.0])
            self.assertEqual(policy._clock_ell[(1, 8, 256)], [32])
            self.assertEqual(scheduler._clear_prefit.h, {})
            self.assertEqual(scheduler._clear_prefit.online_h, [(1, 8, 256, 400.0, 32)])
            self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 1)
            self.assertEqual(len(scheduler._clear_prefit.online_layers), 1)
            self.assertEqual(policy._q_raw, {})

            key = next(iter(scheduler._clear_prefit.groups))
            ledger.mark_stop(1.4)
            ledger.mark_send(1.5)
            ledger.open.prefit = {
                "phase": "keep",
                "group": "v",
                "bucket": 256,
                "run": run,
                "session": "sess",
                "group_key": list(key),
            }
            kept_layer = dict(layer)
            kept_layer["host_us"] = 2000
            kept_layer["gpu_us"] = 2000
            ledger.queue_layer(kept_layer)
            kept = ledger.on_packet(
                "step",
                ["user"],
                "sess",
                3,
                [32],
                8,
                now=1.8,
                hold_ns=100_000_000,
                hold_rpc_seq=2,
                verify={
                    "rpc_seq": 2,
                    "fallback": False,
                    "b": 1,
                    "k": 8,
                    "bucket": 256,
                },
                scheduler=scheduler,
            )
            self.assertNotIn("prefit_bucket", kept["exclude_reason"])
            self.assertEqual(policy._clock[(1, 8, 256)], [400.0])
            self.assertEqual(policy._q_raw, {})
            self.assertEqual(scheduler._clear_prefit.h[(1, 8, 256)], [100.0])
            self.assertEqual(scheduler._clear_prefit.h_ell[(1, 8, 256)], [32])
            self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 1)
            self.assertEqual(scheduler._clear_prefit.layers[(8, "graph", 1)].n, 1)

            ledger.mark_stop(1.8)
            ledger.mark_send(1.9)
            ordinary = ledger.on_packet(
                "step",
                ["user"],
                "sess",
                4,
                [32],
                8,
                now=2.2,
                hold_ns=50_000_000,
                hold_rpc_seq=3,
                verify={
                    "rpc_seq": 3,
                    "fallback": False,
                    "b": 1,
                    "k": 8,
                    "bucket": 256,
                },
                scheduler=scheduler,
            )
            self.assertFalse(ordinary["excluded"])
            self.assertEqual(policy._clock[(1, 8, 256)], [400.0, 50.0])
            self.assertEqual(policy._clock_ell[(1, 8, 256)], [32, 32])
            self.assertEqual(list(policy._q_raw[(1, 8)]), [350.0])
            case._fill(scheduler, run)
            status = fit.commit_prefit(scheduler, run, 1)
            self.assertTrue(status["ready"], status)
            self.assertEqual(
                policy._clock[(1, 8, 256)],
                [100.0, 12.5, 12.5, 12.5, 12.5, 400.0, 50.0],
            )
            self.assertEqual(
                policy._clock_ell[(1, 8, 256)],
                [32, None, None, None, None, 32, 32],
            )
            self.assertEqual(ledger.layer_models[(8, "graph", 1)].n, 2)
            self.assertEqual(list(policy._q_raw[(1, 8)]), [350.0])
            self.assertEqual(scheduler._clear_prefit.online_h, [])
            payload = json.loads(Path(case._path).read_text())
            saved = []
            for row in payload["h"]:
                saved.extend(float(value) for value in row["samples_ms"])
            self.assertNotIn(400.0, saved)
            self.assertNotIn(50.0, saved)
            self.assertIn(100.0, saved)
        finally:
            case.tearDown()

    def test_abandon_drops_the_run_and_keeps_online_policy(self):
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler)
            fingerprint = fit.draft_plan(scheduler).fingerprint
            self.assertEqual(
                fit.begin_prefit(scheduler, run, fingerprint, "sess", 0)["reason"],
                "begun",
            )
            scheduler._clear_fit_ready = True
            scheduler._clear_fit_installed = True
            policy._rounds = 5
            policy._probe_rounds = 2
            policy.observe_verify(1, 8, 256, 3.0)
            policy.observe_q(1, 8, 4.0)
            model = _new_layer_model()
            for length, target in ((4.0, 1.0), (8.0, 1.2), (12.0, 1.4), (16.0, 1.6)):
                model.update([1.0, length], target)
            scheduler._clear_ledger.layer_models[(8, "graph", 1)] = model
            status = fit.abandon_prefit(scheduler, run, session="sess", seq=4)
            self.assertEqual(status["reason"], "abandon")
            self.assertIsNone(scheduler._clear_prefit)
            self.assertTrue(scheduler._clear_fit_ready)
            self.assertTrue(scheduler._clear_fit_installed)
            self.assertEqual(policy._rounds, 5)
            self.assertEqual(policy._probe_rounds, 2)
            self.assertEqual(policy._clock[(1, 8, 256)], [3.0])
            self.assertEqual(list(policy._q_raw[(1, 8)]), [4.0])
            self.assertEqual(scheduler._clear_ledger.layer_models[(8, "graph", 1)].n, 4)
        finally:
            case.tearDown()


class ClearTreeVerifyFreezeTest(CustomTestCase):
    def test_report_keeps_the_pre_accept_bucket_and_rpc(self):
        frozen = {
            "session": "sess",
            "rpc_seq": 7,
            "b": 1,
            "k": 8,
            "seq_lens": [247],
        }
        report = complete_verify_report(frozen, True)
        self.assertEqual(report["rpc_seq"], 7)
        self.assertEqual(report["bucket"], 256)
        self.assertEqual(report["path"], "graph")
        self.assertFalse(report["fallback"])
        sent = ClearBatchRequest(session_id="sess", rpc_seq=9, action=ClearAction.STEP)
        self.assertTrue(attach_verify_report(sent, report, "sess"))
        self.assertEqual(sent.target_verify_rpc_seq, 7)
        self.assertEqual(sent.target_verify_bucket, 256)
        grown = complete_verify_report(
            {"session": "sess", "rpc_seq": 8, "b": 1, "k": 8, "seq_lens": [248]},
            True,
        )
        self.assertEqual(grown["bucket"], 512)
        eager = complete_verify_report(frozen, False)
        self.assertEqual(eager["path"], "eager")
        self.assertFalse(eager["fallback"])
        self.assertEqual(eager["bucket"], 256)
        unused = complete_verify_report({**frozen, "k": 0}, False)
        self.assertEqual(unused["path"], "fallback")
        self.assertTrue(unused["fallback"])
        bare = ClearBatchRequest(session_id="sess", rpc_seq=10, action=ClearAction.STEP)
        self.assertFalse(attach_verify_report(bare, {"b": 1, "k": 8}, "sess"))
        self.assertIsNone(bare.target_verify_rpc_seq)

    def test_refill_ids_select_the_negotiated_group(self):
        saved = os.environ.get("SGLANG_CLEAR_NPU_KV_BUCKETS")
        os.environ["SGLANG_CLEAR_NPU_KV_BUCKETS"] = "256"
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler, ks=[16, 32], capture=(1,))
            fingerprint = fit.draft_plan(scheduler).fingerprint
            self.assertEqual(
                fit.begin_prefit(scheduler, run, fingerprint, "sess", 0)["reason"],
                "begun",
            )
            case._fill(scheduler, run)
            state = scheduler._clear_prefit
            layer = state.required_layers[0]
            state.layers[layer].n = 0
            status = fit.commit_prefit(scheduler, run, 1)
            self.assertEqual(status["reason"], "missing")
            self.assertTrue(status["refill_groups"])
            bare = prefit.build_plan(state.plan.inputs)
            self.assertEqual(
                prefit.groups_for_missing(bare, [], status["missing_layers"]), []
            )
            chosen = prefit.groups_for_refill(bare, status)
            self.assertTrue(chosen)
            self.assertTrue(
                all(prefit._group_id(group)[0] == "v" for group in chosen)
            )
            self.assertEqual(prefit.groups_for_refill(bare, {}), [])
        finally:
            case.tearDown()
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_NPU_KV_BUCKETS", None)
            else:
                os.environ["SGLANG_CLEAR_NPU_KV_BUCKETS"] = saved

    def test_graph_off_handshake_does_not_scan(self):
        saved = os.environ.get("SGLANG_CLEAR_LEDGER")
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        try:
            draft = ClearTreeFitFileTest()._scheduler()
            draft.sr_session_id = "sess"
            header = dict(fit.target_info(draft))
            header["disable_cuda_graph"] = True
            fit.on_target_info(draft, header)
            status = fit.fit_handshake_status(draft)
            self.assertEqual(status["state"], "graph_unsupported")
            fit.apply_fit_query(draft, SimpleNamespace(fit_status=dict(status)), 0.0)
            self.assertEqual(draft._clear_fit_state, "disabled")
            self.assertFalse(hasattr(draft, "_clear_prefit_thread"))
            draft._clear_target_header = None
            self.assertEqual(fit.fit_handshake_status(draft)["state"], "need_prefit")
        finally:
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_LEDGER", None)
            else:
                os.environ["SGLANG_CLEAR_LEDGER"] = saved

    def test_other_ranks_mirror_the_disabled_state(self):
        rank = SimpleNamespace(sr_session_id="sess")
        fit.mirror_fit_terminal(rank, ("sess", "prefitting", "need_prefit", None))
        self.assertNotEqual(getattr(rank, "_clear_fit_state", None), "prefitting")
        for state in ("disabled", "ready", "failed"):
            fit.mirror_fit_terminal(rank, ("sess", state, "graph_unsupported", "r"))
            self.assertEqual(rank._clear_fit_state, state)

    def test_rpd_target_handshake_prefits(self):
        # An RPD Target runs online W/K, so it needs its own H and is scanned
        # like a greedy one.
        saved = os.environ.get("SGLANG_CLEAR_LEDGER")
        os.environ["SGLANG_CLEAR_LEDGER"] = "1"
        try:
            draft = ClearTreeFitFileTest()._scheduler()
            draft.sr_session_id = "sess"
            header = dict(fit.target_info(draft))
            for mode in ("rpd", "auto", "greedy"):
                header["verify_mode"] = mode
                fit.on_target_info(draft, header)
                status = fit.fit_handshake_status(draft)
                self.assertEqual(status["state"], "need_prefit", mode)
                self.assertFalse(status["ready"])
            header["verify_mode"] = "rpd"
            fit.on_target_info(draft, header)
            status = fit.fit_handshake_status(draft)
            with patch.object(fit, "start_prefit_driver") as start:
                fit.apply_fit_query(
                    draft, SimpleNamespace(fit_status=dict(status)), 0.0
                )
            start.assert_called_once_with(draft)
            # An older Draft still answers ``rpd_flat``: settle on disabled
            # (it serves the flat table) instead of retrying forever.
            self.assertIn("rpd_flat", fit._FIT_DISABLED_STATES)
            target = ClearTreeFitFileTest()._scheduler()
            fit.apply_fit_query(
                target,
                SimpleNamespace(
                    fit_status={"state": "rpd_flat", "ready": False, "reason": "rpd_flat"}
                ),
                0.0,
            )
            self.assertEqual(target._clear_fit_state, "disabled")
            self.assertEqual(target._clear_fit_reason, "rpd_flat")
        finally:
            if saved is None:
                os.environ.pop("SGLANG_CLEAR_LEDGER", None)
            else:
                os.environ["SGLANG_CLEAR_LEDGER"] = saved

    def test_commit_merges_a_late_graph_report(self):
        case = ClearTreeFitFileTest()
        case.setUp()
        try:
            scheduler = case._scheduler()
            run = case._tiny(scheduler)
            fingerprint = fit.draft_plan(scheduler).fingerprint
            self.assertEqual(
                fit.begin_prefit(scheduler, run, fingerprint, "sess", 0)["reason"],
                "begun",
            )
            ledger = scheduler._clear_ledger
            key = ("sess", 4)
            ledger._pending_rounds[key] = {
                "hold_ms": 11.0,
                "q_ms": 3.0,
                "prefit": None,
            }
            ledger._pending_reports[key] = {
                "rpc_seq": 4,
                "fallback": False,
                "path": "graph",
                "b": 1,
                "k": 8,
                "bucket": 256,
            }
            ledger._pending_order = [key]
            status = fit.commit_prefit(scheduler, run, 1)
            self.assertEqual(status["reason"], "missing")
            self.assertEqual(policy._clock[(1, 8, 256)], [11.0])
            self.assertEqual(list(policy._q_raw[(1, 8)]), [3.0])
            self.assertEqual(ledger._pending_rounds, {})
        finally:
            case.tearDown()


if __name__ == "__main__":
    unittest.main()
