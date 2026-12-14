"""CPU checks for the CLEAR_TREE_REMOTE shell.

The shell is a renamed copy of fixed-width OPT. It must not be recognized as
OPT or STANDALONE_REMOTE, and OPT must not pick up ClearTree fields.
"""

import ast
import os
from collections import Counter
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import zmq

from sglang.srt.speculative.clear_tree_remote import clear_tree_transport as transport
from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
    apply_clear_tree_settings,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
    CLEAR_PROTOCOL_VERSION,
    ClearAction,
    ClearBatchRequest,
    ClearDraftRequest,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm, remote_spec_role
from sglang.srt.speculative.standalone_remote.sr_protocol import local_spec_shape
from sglang.srt.speculative.standalone_remote.verifier.sr_fixed_accept import (
    static_disable_reason,
)
from sglang.test.ci.ci_register import register_cpu_ci

try:
    from sglang.test.test_utils import CustomTestCase
except Exception:
    CustomTestCase = unittest.TestCase

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")


def _args(**overrides):
    values = dict(
        speculative_algorithm="CLEAR_TREE_REMOTE",
        clear_tree_role="target",
        clear_tree_width=4,
        clear_tree_tau=0.5,
        clear_tree_max_depth=8,
        clear_tree_addr="127.0.0.1",
        clear_tree_port="30019",
        opt_tree_role=None,
        opt_tree_width=None,
        opt_tree_max_depth=None,
        standalone_remote_role=None,
        speculative_num_draft_tokens=None,
        speculative_num_steps=None,
        speculative_verify_mode=None,
        speculative_eagle_topk=None,
        max_running_requests=1,
        page_size=1,
        disable_overlap_schedule=False,
        enable_mixed_chunk=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _source_methods(relative_path, class_name, names, namespace=None):
    """Execute production methods, not a test copy, without GPU-only imports."""
    path = Path(__file__).resolve().parents[4] / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = (
        next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
        )
        if class_name
        else tree
    )
    methods = [
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if {m.name for m in methods} != set(names):
        raise AssertionError(
            f"Missing production methods: {set(names) - {m.name for m in methods}}"
        )
    for method in methods:
        method.decorator_list = []
    scope = {} if namespace is None else namespace
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            )
        ]
        + methods,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope


class ClearTreeRemoteShellTest(CustomTestCase):
    def test_prefit_terminal_state_uses_the_existing_idle_collective(self):
        import time
        from collections import deque

        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit as fit

        idle = _source_methods(
            "python/sglang/srt/speculative/clear_tree_remote/clear_tree_scheduler.py",
            "ClearTreeSchedulerMixin",
            {"_clear_service_idle"},
            {"time": time},
        )["_clear_service_idle"]
        wire = deque()

        def broadcast(rank, value):
            if rank == 0:
                wire.append(value)
                return value
            return wire.popleft()

        def make_rank(rank):
            return SimpleNamespace(
                tp_rank=rank,
                tp_size=2,
                sr_session_id="sess",
                sr_speculation_stopped=False,
                _sr_broadcast_obj=lambda value: broadcast(rank, value),
                _clear_send_control=Mock(),
                _clear_fit_query=Mock(),
            )

        leader, follower = make_rank(0), make_rank(1)
        for scheduler in (leader, follower):
            fit.set_fit_state(scheduler, "prefitting", reason="need_prefit")

        def tick():
            idle(leader)
            self.assertEqual(len(wire), 2)
            idle(follower)
            self.assertFalse(wire)

        control = {"op": "commit", "run": "run", "seq": 1}
        missing = {"run": "run", "seq": 1, "ready": False, "reason": "missing"}
        fit.enqueue_control(leader, control)
        for scheduler in (leader, follower):
            scheduler._clear_send_control.return_value = SimpleNamespace(
                fit_status=missing
            )
        tick()
        self.assertEqual(fit.wait_fit_status(leader, "run", 1, 0), missing)
        self.assertIsNone(fit.wait_fit_status(follower, "run", 1, 0))
        self.assertEqual(follower._clear_fit_state, "prefitting")

        fit.set_fit_state(leader, "ready", reason="prefit", run="run")
        tick()
        self.assertEqual(
            follower._clear_fit_snapshot, ("sess", "ready", "prefit", "run")
        )
        fit.set_fit_state(leader, "failed", reason="write_failed", run="run2")
        tick()
        self.assertEqual(follower._clear_fit_snapshot, leader._clear_fit_snapshot)

        follower.sr_session_id = "other"
        fit.set_fit_state(follower, "prefitting", reason="need_prefit")
        tick()
        self.assertEqual(follower._clear_fit_state, "prefitting")
        for scheduler in (leader, follower):
            scheduler._clear_send_control.assert_called_once_with(control)
            scheduler._clear_fit_query.assert_not_called()

    def test_acceptance_distinguishes_scan_refill_and_fit_reuse(self):
        import io
        import json
        import runpy
        import tempfile
        from contextlib import redirect_stdout

        script = (
            Path(__file__).resolve().parents[4]
            / ".cursor/skills/clear-tree-e2e-validation/scripts/accept_logs.py"
        )
        acceptance = runpy.run_path(str(script))
        report = acceptance["server_report"]
        run = "run"
        group = ["v", 1, 128, 8]

        def event(marker, value):
            return f"[2026-11-21 15:03:21 TP0] [CLEAR {marker}] " + json.dumps(value)

        leader = event("fit_state", {"state": "ready", "reason": "prefit", "run": run})
        wrote = "[2026-11-21 15:04:56] [CLEAR] wrote fit file cells=90"
        installed = "[2026-11-21 15:04:56] [CLEAR] installed 90 hold cells from the fit file"
        def draft_round(second, rids, prefit=None):
            data = json.dumps({"rids": rids, "prefit": prefit})
            return f"[2026-11-21 15:11:{second:02}] [CLEAR ledger d_round] {data}"

        scan = '[2026-11-21 15:04:55] [CLEAR ledger d_round] {"rids": ["r1"], "prefit": null}'
        tail = draft_round(18, ["r1"], prefit={"run": run})
        serving = draft_round(19, ["r1"])
        missing = event(
            "prefit_commit", {"run": run, "seq": 1, "refill_groups": [group]}
        )
        refill = event(
            "prefit_refill_group",
            {
                "run": run,
                "commit_seq": 1,
                "group_id": group,
                "attempts": 2,
                "step_target_met": False,
            },
        )
        committed = {"run": run, "ready": True, "refill_groups": []}
        ready = event("prefit_commit", {**committed, "seq": 1})
        next_ready = event("prefit_commit", {**committed, "seq": 2})
        follower = leader.replace("TP0", "TP1")

        def read_report(target, draft, client_ids=None):
            with tempfile.TemporaryDirectory() as directory:
                target_log = Path(directory, "target.log")
                draft_log = Path(directory, "draft.log")
                target_log.write_text("\n".join(target), encoding="utf-8")
                draft_log.write_text("\n".join(draft), encoding="utf-8")
                with redirect_stdout(io.StringIO()) as output:
                    trial_rids = {}
                    for trial, rids in (client_ids or {"01": ["r1"]}).items():
                        path = Path(directory, trial)
                        path.mkdir()
                        (path / "client.jsonl").write_text(
                            "\n".join(
                                json.dumps({"response_meta_info": {"id": rid}})
                                for rid in rids
                            ),
                            encoding="utf-8",
                        )
                        trial_rids[trial] = acceptance["client_report"](path)
                    target_fit = report(target_log, "target")
                    report(draft_log, "draft", target_fit=target_fit, trial_rids=trial_rids)
                return output.getvalue()

        draft = [scan, wrote, tail, serving]
        result = read_report([missing, refill, refill, next_ready, leader, follower], draft)
        self.assertIn("prefit_status scanned_ready", result)
        self.assertIn("tp0=ready run=run tp1=ready run=run", result)
        self.assertIn(
            "refill_groups=1 requested=1 executions=1 http_attempts=2 step_target_met=0",
            result,
        )
        self.assertIn(
            "formal_trial 01 2026-11-21 15:11:19 2026-11-21 15:11:19 rounds=1", result
        )
        self.assertIn("round_assignment assigned=1 unmatched=0", result)
        self.assertNotIn("formal_trial 02 ", result)

        close_trials = [
            *draft,
            draft_round(20, ["r2", "r2b"]),
            draft_round(21, ["r3"]),
            draft_round(22, ["r4"]),
            draft_round(23, ["startup"]),
            draft_round(24, ["r1", "r2"]),
            draft_round(25, ["duplicate"]),
            draft_round(26, ["r3", "warmup"]),
            "[2026-11-21 15:11:27] [SR Draft round] reason=idle tp_rank=0 "
            "counters={'opt_bonus_forwards': 2}",
        ]
        result = read_report(
            [leader],
            close_trials,
            {"01": ["r1", "duplicate"], "02": ["r2", "r2b", "duplicate"], "03": ["r3"], "04": ["r4"]},
        )
        for trial in ("01", "02", "03", "04"):
            self.assertIn(f"formal_trial {trial} ", result)
        self.assertEqual(result.count("formal_trial "), 4)
        self.assertIn(
            "round_assignment assigned=4 unmatched=1 mixed_trial=1 ambiguous_id=1 mixed_untracked=1",
            result,
        )
        self.assertIn("draft_windows_all 2026-11-21 15:11:27 2026-11-21 15:11:27 windows=1", result)
        self.assertEqual(result.count("windows=1"), 1)
        self.assertIn("refill_groups=unobserved", read_report([leader], draft))
        self.assertIn("refill_groups=0", read_report([ready, leader], draft))
        reused = event("fit_state", {"state": "ready", "reason": "ready"})
        result = read_report([reused], [installed, serving])
        self.assertIn("prefit_status reused", result)
        self.assertIn("refill_groups=0", result)
        failed = event("fit_state", {"state": "failed", "reason": "write_failed"})
        result = read_report([missing, failed], [tail])
        self.assertIn("prefit_status failed", result)
        self.assertIn("refill_groups=unobserved requested=1", result)

    def test_algorithm_is_distinct(self):
        clear = SpeculativeAlgorithm.from_string("CLEAR_TREE_REMOTE")
        opt = SpeculativeAlgorithm.from_string("OPT_TREE_REMOTE")
        sr = SpeculativeAlgorithm.from_string("STANDALONE_REMOTE")

        self.assertTrue(clear.is_clear_tree_remote())
        self.assertFalse(clear.is_opt_tree_remote())
        self.assertFalse(clear.is_standalone_remote())
        self.assertTrue(opt.is_opt_tree_remote())
        self.assertFalse(opt.is_clear_tree_remote())
        self.assertFalse(sr.is_clear_tree_remote())

    def test_role_and_draft_hooks(self):
        clear = SpeculativeAlgorithm.from_string("CLEAR_TREE_REMOTE")
        draft = _args(clear_tree_role="draft")
        target = _args(clear_tree_role="target")

        self.assertTrue(clear.skips_colocated_draft_worker(draft))
        self.assertFalse(clear.skips_colocated_draft_worker(target))
        self.assertTrue(clear.uses_draft_paused_reqs(draft))
        self.assertTrue(clear.uses_ordinary_decode_prepare(draft))
        self.assertFalse(clear.uses_draft_paused_reqs(target))
        self.assertEqual(clear.guess_tokens_per_step(draft), 4)
        self.assertTrue(clear.reports_remote_spec_metrics())
        self.assertEqual(remote_spec_role(draft), "draft")

        sr_wins = _args(standalone_remote_role="target", clear_tree_role="draft")
        self.assertEqual(remote_spec_role(sr_wins), "target")
        opt_wins = _args(opt_tree_role="draft", clear_tree_role="target")
        self.assertEqual(remote_spec_role(opt_wins), "draft")

    def test_omitted_draft_tokens_follow_role(self):
        target = _args(clear_tree_role="target")
        apply_clear_tree_settings(target, on_npu=False)
        self.assertEqual(target.speculative_num_draft_tokens, 65)
        self.assertEqual(target.clear_tree_widths, [2, 4, 8, 16, 32, 64])
        self.assertEqual(target.clear_tree_ks, [2, 4, 8, 16, 32, 64])
        self.assertEqual(target.speculative_num_steps, 8)
        self.assertTrue(target.disable_overlap_schedule)
        self.assertFalse(target.enable_mixed_chunk)

        draft = _args(clear_tree_role="draft")
        apply_clear_tree_settings(draft, on_npu=False)
        self.assertEqual(draft.speculative_num_draft_tokens, 64)

    def test_omitted_depth_defaults_to_ten_on_both_roles(self):
        for role, on_npu, page_size in (("target", True, 128), ("draft", False, 1)):
            with self.subTest(role=role):
                args = _args(
                    clear_tree_role=role, clear_tree_max_depth=None, page_size=page_size
                )
                apply_clear_tree_settings(args, on_npu=on_npu)
                self.assertEqual(args.clear_tree_max_depth, 10)
                self.assertEqual(args.speculative_num_steps, 10)
                self.assertEqual(local_spec_shape(args), (4, 10, 4))

    def test_capture_widths_follow_role(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            bonus_ntpbs,
            install_candidates,
        )

        install_candidates(None, None)
        target = _args(clear_tree_role="target", speculative_num_draft_tokens=65)
        draft = _args(clear_tree_role="draft", speculative_num_draft_tokens=64)
        opt = _args(
            speculative_algorithm="OPT_TREE_REMOTE",
            opt_tree_role="target",
            speculative_num_draft_tokens=17,
        )
        self.assertEqual(
            SpeculativeAlgorithm.CLEAR_TREE_REMOTE.dual_ntpb_cuda_graph_options(target),
            [65, 33, 17, 9, 5, 3, 1],
        )
        with _bonus_prediction(None):
            self.assertEqual(
                SpeculativeAlgorithm.CLEAR_TREE_REMOTE.dual_ntpb_cuda_graph_options(
                    draft
                ),
                [65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1],
            )
        self.assertEqual(bonus_ntpbs(), (65, 33, 17, 9, 5, 3))
        self.assertEqual(
            SpeculativeAlgorithm.OPT_TREE_REMOTE.dual_ntpb_cuda_graph_options(opt),
            [17, 1],
        )

    def test_custom_candidates_set_capacity_and_capture(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            bonus_ntpbs,
            install_candidates,
        )

        target = _args(
            clear_tree_role="target",
            clear_tree_widths=[8, 4, 4],
            clear_tree_ks=[16, 8],
        )
        draft = _args(
            clear_tree_role="draft",
            clear_tree_widths=[8, 4],
            clear_tree_ks=[16, 8],
        )
        try:
            apply_clear_tree_settings(target, on_npu=False)
            self.assertEqual(target.clear_tree_widths, [4, 8])
            self.assertEqual(target.clear_tree_ks, [8, 16])
            self.assertEqual(target.speculative_num_draft_tokens, 17)
            self.assertEqual(
                SpeculativeAlgorithm.CLEAR_TREE_REMOTE.dual_ntpb_cuda_graph_options(
                    target
                ),
                [17, 9, 1],
            )
            apply_clear_tree_settings(draft, on_npu=False)
            self.assertEqual(draft.speculative_num_draft_tokens, 8)
            with _bonus_prediction(None):
                self.assertEqual(
                    SpeculativeAlgorithm.CLEAR_TREE_REMOTE.dual_ntpb_cuda_graph_options(
                        draft
                    ),
                    [17, 9, 8, 4, 1],
                )
            self.assertEqual(bonus_ntpbs(), (17, 9))
            rejected = _args(clear_tree_role="draft", clear_tree_widths=[1, 4])
            with self.assertRaises(ValueError):
                apply_clear_tree_settings(rejected, on_npu=False)
        finally:
            install_candidates(None, None)

    def test_flat_table_tiers_are_required(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        draft = _args(
            clear_tree_role="draft",
            clear_tree_widths=[16, 32],
            clear_tree_ks=[32, 64],
        )
        try:
            with self.assertRaises(ValueError):
                apply_clear_tree_settings(draft, on_npu=False)
        finally:
            install_candidates(None, None)

    def test_spawned_scheduler_reinstalls_candidates(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width

        draft = _args(clear_tree_role="draft", clear_tree_widths=[2, 4, 8, 16])
        target = _args(clear_tree_role="target", clear_tree_ks=[8, 16, 32])
        try:
            apply_clear_tree_settings(draft, on_npu=False)
            # A spawned scheduler starts from the module defaults.
            width.install_candidates(None, None)
            self.assertEqual(width._next_wider(16), 32)
            SpeculativeAlgorithm.CLEAR_TREE_REMOTE.prepare_scheduler_process(draft)
            self.assertEqual(width.CANDIDATE_WIDTHS, [2, 4, 8, 16])
            self.assertEqual(width.LAYER_WIDTHS, [2, 4, 8, 16])
            self.assertIsNone(width._next_wider(16))
            self.assertEqual(width.DRAFT_CAPACITY, 16)

            apply_clear_tree_settings(target, on_npu=False)
            width.install_candidates(None, None)
            SpeculativeAlgorithm.CLEAR_TREE_REMOTE.prepare_scheduler_process(target)
            self.assertEqual(width.VERIFY_KS, [8, 16, 32])
            self.assertEqual(width.TARGET_CAPACITY, 33)
            self.assertEqual(target.speculative_num_draft_tokens, 33)
        finally:
            width.install_candidates(None, None)

    def test_scheduler_rejects_capacity_that_disagrees_with_candidates(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width

        draft = _args(clear_tree_role="draft", clear_tree_widths=[2, 4, 8, 16])
        try:
            apply_clear_tree_settings(draft, on_npu=False)
            draft.speculative_num_draft_tokens = 64
            with self.assertRaises(RuntimeError):
                SpeculativeAlgorithm.CLEAR_TREE_REMOTE.prepare_scheduler_process(
                    draft
                )
        finally:
            width.install_candidates(None, None)

    def test_other_algorithms_leave_candidates_alone(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width

        width.install_candidates([4, 8], [8, 16])
        try:
            opt = _args(
                speculative_algorithm="OPT_TREE_REMOTE",
                clear_tree_role=None,
                clear_tree_widths=[2, 4],
            )
            SpeculativeAlgorithm.OPT_TREE_REMOTE.prepare_scheduler_process(opt)
            SpeculativeAlgorithm.NONE.prepare_scheduler_process(opt)
            self.assertEqual(width.CANDIDATE_WIDTHS, [4, 8])
            self.assertEqual(width.VERIFY_KS, [8, 16])
        finally:
            width.install_candidates(None, None)

    def test_target_verify_ks_come_from_the_header_capture_list(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            target_verify_ks,
        )

        self.assertEqual(
            target_verify_ks({"verify_capture": [65, 33, 17, 9, 5, 3, 1]}),
            [2, 4, 8, 16, 32, 64],
        )
        self.assertEqual(target_verify_ks({"verify_capture": [33, 17, 9, 1]}), [8, 16, 32])
        self.assertIsNone(target_verify_ks({"verify_capture": [1]}))
        self.assertIsNone(target_verify_ks({"verify_capture": "33"}))
        self.assertIsNone(target_verify_ks({"backend": "cuda"}))
        self.assertIsNone(target_verify_ks(None))

    def test_draft_rejects_a_target_without_its_verify_counts(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_fit as fit
        from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width

        self.addCleanup(width.install_candidates, None, None)
        header = SimpleNamespace(
            session_id=1, target_info={"verify_capture": [33, 17, 9, 1]}
        )
        step = SimpleNamespace(session_id=1, target_info=None)

        # Draft keeps the defaults 2-64; the Target only verifies 8, 16, 32.
        width.install_candidates(None, None)
        sched = SimpleNamespace()
        with patch.object(fit.logger, "error") as error:
            self.assertTrue(fit.verify_ks_rejected(sched, header))
            # A STEP carries no header; the last one still holds.
            self.assertTrue(fit.verify_ks_rejected(sched, step))
        self.assertEqual(error.call_count, 1)
        self.assertEqual(error.call_args.args[3], [2, 4, 64])

        # A Draft list inside the Target's is fine.
        width.install_candidates(None, [8, 16, 32])
        self.assertFalse(fit.verify_ks_rejected(SimpleNamespace(), header))
        width.install_candidates(None, [8, 16])
        self.assertFalse(fit.verify_ks_rejected(SimpleNamespace(), header))

        # An older Target without verify_capture checks nothing.
        width.install_candidates(None, None)
        old = SimpleNamespace(session_id=1, target_info={"backend": "npu"})
        self.assertFalse(fit.verify_ks_rejected(SimpleNamespace(), old))

        # A later session does not reuse the earlier session's list.
        with patch.object(fit.logger, "error"):
            self.assertTrue(fit.verify_ks_rejected(sched, header))
        self.assertFalse(
            fit.verify_ks_rejected(sched, SimpleNamespace(session_id=2, target_info=None))
        )
        # Nor does a header without verify_capture in the same session.
        with patch.object(fit.logger, "error"):
            self.assertTrue(fit.verify_ks_rejected(sched, header))
        self.assertFalse(fit.verify_ks_rejected(sched, old))
        self.assertFalse(fit.verify_ks_rejected(sched, step))

    def test_shape_gate_rejects_a_verify_ks_mismatch(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            ClearAction,
        )

        gate = _source_methods(
            "python/sglang/srt/speculative/clear_tree_remote/clear_tree_scheduler.py",
            "ClearTreeSchedulerMixin",
            {"_clear_spec_shape_rejected"},
            {"local_spec_shape": lambda _args: (4, 8, 4)},
        )["_clear_spec_shape_rejected"]
        self.addCleanup(width.install_candidates, None, None)
        width.install_candidates(None, None)
        sched = SimpleNamespace(server_args=None)

        def packet(capture):
            return SimpleNamespace(
                action=ClearAction.PREFILL,
                spec_shape=(4, 8, 4),
                target_info={"verify_capture": capture},
            )

        self.assertFalse(gate(sched, packet([65, 33, 17, 9, 5, 3, 1])))
        with patch(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_fit.logger"
        ):
            self.assertTrue(gate(SimpleNamespace(server_args=None), packet([17, 9, 1])))
        wrong_shape = packet([65, 33, 17, 9, 5, 3, 1])
        wrong_shape.spec_shape = (4, 10, 4)
        self.assertTrue(gate(SimpleNamespace(server_args=None), wrong_shape))

    def test_target_names_the_k_lists_when_shapes_are_equal(self):
        log = Mock()

        recv = _source_methods(
            "python/sglang/srt/speculative/clear_tree_remote/clear_tree_scheduler.py",
            "ClearTreeSchedulerMixin",
            {"_clear_recv"},
            {
                "logger": log,
                "local_spec_shape": lambda _args: (4, 10, 4),
                "supported_clear_protocol": lambda _version: True,
                "ClearBatchReply": None,
            },
        )["_clear_recv"]

        def run(draft_shape):
            log.reset_mock()
            reply = SimpleNamespace(
                session_id=7,
                rpc_seq=3,
                protocol_version=1,
                reqs=[
                    SimpleNamespace(
                        reason="spec_shape_mismatch", spec_shape=draft_shape
                    )
                ],
            )
            sched = SimpleNamespace(
                tp_size=1,
                tp_rank=0,
                sr_session_id=7,
                server_args=None,
                sr_client=SimpleNamespace(recv_batch=lambda *_: reply),
                _sr_stop_speculation=Mock(),
                _sr_observe_rpc=Mock(),
                _sr_note_stale=Mock(),
            )
            inflight = SimpleNamespace(
                wait_reply=True, send_ok=True, session_id=7, rpc_seq=3, pending={}
            )
            recv(sched, inflight)
            sched._sr_stop_speculation.assert_called_once_with("spec_shape_mismatch")
            return " ".join(str(c.args[0]) for c in log.warning.call_args_list)

        self.assertIn("verify_ks_mismatch", run((4, 10, 4)))
        self.assertNotIn("verify_ks_mismatch", run((4, 8, 4)))

    def test_scheduler_prepares_process_before_building_the_model(self):
        import ast

        source = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/managers/scheduler.py"
        ).read_text(encoding="utf-8")
        scheduler = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "Scheduler"
        )
        init = next(
            node
            for node in scheduler.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        # The earliest call of each name, wherever it is nested.
        lines = {}
        for node in ast.walk(init):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                name = node.func.attr
                lines[name] = min(lines.get(name, node.lineno), node.lineno)
        self.assertIn("prepare_scheduler_process", lines)
        self.assertIn("init_model_worker", lines)
        self.assertLess(
            lines["prepare_scheduler_process"], lines["init_model_worker"]
        )
        # The shared call names no algorithm.
        call_line = source.splitlines()[lines["prepare_scheduler_process"] - 1]
        self.assertNotIn("clear", call_line.lower())

    def test_batch_fallback_logs_the_stack_once_per_error(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_forward as fwd

        fwd._batch_fallback_seen.clear()
        self.addCleanup(fwd._batch_fallback_seen.clear)

        def shape(size):
            raise RuntimeError(f"size 65 vs {size}")

        def other():
            raise RuntimeError("size 65 vs 128")

        def caught(fn, *args):
            try:
                fn(*args)
            except RuntimeError as exc:
                return exc

        first = caught(shape, 128)
        elsewhere = caught(other)
        late = TypeError("'NoneType' object is not subscriptable")
        with patch.object(fwd.logger, "warning") as warn:
            # One raising site with changing sizes keeps one stack.
            fwd._warn_batch_fallback(first)
            fwd._warn_batch_fallback(caught(shape, 96))
            # Same type and text from another site gets its own stack.
            fwd._warn_batch_fallback(elsewhere)
            # Called outside an except block, the stack is still this one.
            fwd._warn_batch_fallback(late)
        got = [c.kwargs["exc_info"] for c in warn.call_args_list]
        self.assertIs(got[0], first)
        self.assertIsNone(got[1])
        self.assertIs(got[2], elsewhere)
        self.assertIs(got[3], late)

    def test_explicit_draft_tokens_must_match(self):
        draft = _args(clear_tree_role="draft", speculative_num_draft_tokens=5)
        with self.assertRaises(ValueError):
            apply_clear_tree_settings(draft, on_npu=False)

    def test_wire_shape_uses_remote_spec_shape(self):
        clear = _args(
            speculative_eagle_topk=3,
            opt_tree_width=7,
            opt_tree_max_depth=3,
        )
        apply_clear_tree_settings(clear, on_npu=False)
        clear.speculative_num_draft_tokens = 99
        clear.speculative_num_steps = 2
        self.assertEqual(clear.remote_spec_shape, (4, 8, 4))
        self.assertEqual(local_spec_shape(clear), (4, 8, 4))

        bare = _args(
            speculative_num_draft_tokens=99,
            speculative_num_steps=2,
            speculative_eagle_topk=3,
        )
        self.assertEqual(local_spec_shape(bare), (3, 2, 99))

        opt = _args(
            speculative_algorithm="OPT_TREE_REMOTE",
            opt_tree_width=7,
            opt_tree_max_depth=3,
            clear_tree_width=4,
            clear_tree_max_depth=8,
        )
        self.assertEqual(local_spec_shape(opt), (7, 3, 7))

        from pathlib import Path

        import sglang.srt.speculative.standalone_remote.sr_protocol as proto

        source = Path(proto.__file__).read_text(encoding="utf-8").lower()
        self.assertNotIn("clear_tree", source)

    def test_non_clear_send_uses_super(self):
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/speculative/clear_tree_remote/clear_tree_scheduler.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)
        mixin = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ClearTreeSchedulerMixin"
        )
        send = next(
            node
            for node in mixin.body
            if isinstance(node, ast.FunctionDef) and node.name == "_sr_send"
        )
        gate = next(node for node in send.body if isinstance(node, ast.If))
        self.assertEqual(gate.test.func.attr, "_clear_step_rtt_enabled")
        self.assertIn(
            "_clear_send", ast.dump(ast.Module(body=gate.body, type_ignores=[]))
        )
        self.assertNotIn(
            "_clear_send", ast.dump(ast.Module(body=gate.orelse, type_ignores=[]))
        )
        orelse = ast.dump(ast.Module(body=gate.orelse, type_ignores=[]))
        self.assertIn("_sr_send", orelse)
        self.assertIn("super", orelse)
        enabled = next(
            node
            for node in mixin.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_clear_step_rtt_enabled"
        )
        enabled_src = ast.get_source_segment(source, enabled)
        self.assertIn("is_clear_tree_remote", enabled_src)

    def test_draft_loop_post_runs_only_after_valid_reply_and_drain(self):
        import ast
        import json
        from collections import defaultdict
        from contextlib import nullcontext
        from itertools import product
        from pathlib import Path

        import torch

        from sglang.srt.speculative.clear_tree_remote import clear_tree_graph as graph
        from sglang.srt.speculative.clear_tree_remote import clear_tree_ledger as ledger
        from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
            opt_other_seconds,
        )
        from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            supported_clear_protocol,
        )

        source = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/speculative/clear_tree_remote/clear_tree_scheduler.py"
        ).read_text()
        mixin = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "ClearTreeSchedulerMixin"
        )
        method = next(
            node
            for node in mixin.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "event_loop_normal_clear_tree_draft"
        )
        method.decorator_list = []
        cases = (
            ("ok", False, b"peer", False, None),
            ("empty", False, b"peer", False, None),
            ("empty", False, b"peer", False, "commit_incomplete"),
            ("ok", False, b"peer", False, "window_missing"),
            ("ok", False, b"peer", False, "wrong_rid"),
            ("ok", False, b"peer", False, "reply_other_seq"),
            ("ok", False, b"peer", False, "stale_pending"),
            ("idempotent", False, b"peer", False, None),
            ("reject", False, b"peer", False, None),
            ("ok", True, b"peer", False, None),
            ("ok", False, None, False, None),
            ("ok", False, b"peer", True, None),
        )
        for (status, send_error, identity, handler_error, reason), phase_on in product(
            cases, (False, True)
        ):
            with self.subTest(
                status=status,
                send_error=send_error,
                identity=identity,
                handler_error=handler_error,
                phase_on=phase_on,
            ):
                events = []
                batch = SimpleNamespace(
                    action=ClearAction.STEP,
                    session_id="sess",
                    rpc_seq=1,
                    protocol_version=CLEAR_PROTOCOL_VERSION,
                    reqs=[SimpleNamespace(rid="r")],
                )
                reply = SimpleNamespace(
                    session_id="sess",
                    rpc_seq=2 if reason == "reply_other_seq" else 1,
                    protocol_version=CLEAR_PROTOCOL_VERSION,
                    reqs=[
                        SimpleNamespace(
                            rid="other" if reason == "wrong_rid" else "r",
                            status=status,
                            reason=reason,
                            draft_tokens=(
                                [7]
                                if status in ("ok", "idempotent")
                                and reason != "window_missing"
                                else []
                            ),
                        )
                    ],
                )
                plan = SimpleNamespace(
                    w_pgc=None,
                    commit_round_learning=Mock(
                        side_effect=lambda: events.append("ema")
                    ),
                )

                def send(_reply):
                    events.append("send")
                    if send_error:
                        raise RuntimeError("send failed")

                def handle(*_args):
                    pending_seq = 2 if reason == "stale_pending" else 1
                    scheduler._clear_learning_pending = (5, ("sess", pending_seq), ("r",), plan)
                    if handler_error:
                        raise RuntimeError("handler failed")
                    return reply

                metrics = SimpleNamespace(
                    active=True, phase=lambda _name: nullcontext(), add_host=Mock()
                )
                device = SimpleNamespace(synchronize=lambda: events.append("sync"))
                scheduler = SimpleNamespace(
                    tp_rank=0,
                    tp_size=1,
                    device="cuda",
                    _clear_draft_phase_timing=phase_on,
                    _opt_deferred=[object()],
                    sr_state=SimpleNamespace(session_id="sess"),
                    _clear_build_token=5,
                    _clear_round_plan=plan,
                    sr_server=SimpleNamespace(send_batch=send, _last_identity=identity),
                    _init_clear_tree_draft=lambda: None,
                    recv_requests=Mock(side_effect=[[], StopIteration()]),
                    process_input_requests=lambda _reqs: None,
                    _sr_recv_packet=lambda: (batch, {}),
                    _sr_batch_is_stale=lambda _batch: False,
                    _clear_spec_shape_rejected=lambda _batch: False,
                    _clear_handle_batch_impl=handle,
                    _sr_resume_http_reqs=lambda: None,
                    _sr_poll_deferred_finishes=lambda: None,
                )
                namespace = {
                    "time": __import__("time"),
                    "sys": __import__("sys"),
                    "os": __import__("os"),
                    "ClearAction": ClearAction,
                    "get_sr_round_metrics": lambda *_args: metrics,
                    "supported_clear_protocol": supported_clear_protocol,
                    "run_opt_draft_round": lambda _m, _measure, work: work(
                        defaultdict(int)
                    ),
                    "dump_tree_reply": lambda _reply: None,
                    "torch": torch,
                    "draft_step_timing": graph.draft_step_timing,
                    "draft_host_timing": graph.draft_host_timing,
                    "opt_other_seconds": opt_other_seconds,
                    "forward_deferred_final_layers": lambda *_a: events.append(
                        "deferred"
                    ),
                    "drain_deferred_layer_events": lambda *_a, **_kw: events.append(
                        "drain"
                    ),
                }
                exec(
                    compile(
                        ast.Module(body=[method], type_ignores=[]),
                        "<draft-loop>",
                        "exec",
                    ),
                    namespace,
                )
                with patch.object(ledger, "note_packet"), patch.object(
                    ledger, "mark_send"
                ), patch.object(ledger, "mark_draft_failure") as failure, patch.object(
                    ledger,
                    "run_deferred_close",
                    side_effect=lambda *_a: events.append("close"),
                ), patch.object(
                    ledger, "mark_post", side_effect=lambda *_a: events.append("mark")
                ), patch.object(
                    replay,
                    "run_post_reply",
                    side_effect=lambda *_a: events.append("post"),
                ), patch.object(
                    torch, "get_device_module", return_value=device
                ), patch.object(
                    graph.logger, "info"
                ) as timing_log:
                    expected = (
                        RuntimeError if send_error or handler_error else StopIteration
                    )
                    with self.assertRaises(expected):
                        namespace[method.name](scheduler)
                self.assertIn("drain", events)
                # The previous round is accounted on every path, after drain.
                self.assertIn("close", events)
                self.assertLess(events.index("drain"), events.index("close"))
                should_post = (
                    status in {"ok", "empty", "idempotent"}
                    and reason not in ("commit_incomplete", "reply_other_seq")
                    and not send_error
                    and identity is not None
                    and not handler_error
                )
                should_commit = (
                    should_post
                    and status == "ok"
                    and reason
                    not in (
                        "window_missing",
                        "stale_pending",
                        "wrong_rid",
                    )
                )
                self.assertEqual(plan.commit_round_learning.call_count, int(should_commit))
                self.assertIsNone(scheduler._clear_learning_pending)
                if should_commit or reason == "stale_pending":
                    failure.assert_not_called()
                else:
                    failure.assert_called_once_with(scheduler, "draft_reply_failed")
                self.assertEqual("post" in events, should_post)
                if should_post:
                    expected = [
                        "send",
                        "deferred",
                        "drain",
                        "close",
                        "post",
                        "mark",
                        "sync",
                    ]
                    if should_commit:
                        expected.insert(1, "ema")
                    self.assertEqual(events, expected)
                self.assertEqual(events.count("sync"), 1)
                if phase_on:
                    timing_log.assert_called_once()
                    info = json.loads(timing_log.call_args.args[1])
                    self.assertEqual((info["session_id"], info["rpc_seq"]), ("sess", 1))
                    self.assertEqual(
                        info["reply_sent"],
                        bool(identity and not send_error and not handler_error),
                    )
                    self.assertEqual(info["samples"][0]["stage"], "step_end")
                    self.assertIn("draft_device_sync_host_us", info["samples"][0])
                else:
                    timing_log.assert_not_called()

    def test_recv_packet_passes_local_queue_flag_before_tp1_return(self):
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/speculative/clear_tree_remote/clear_tree_scheduler.py"
        ).read_text()
        mixin = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "ClearTreeSchedulerMixin"
        )
        method = next(
            node
            for node in mixin.body
            if isinstance(node, ast.FunctionDef) and node.name == "_sr_recv_packet"
        )
        namespace = {}
        exec(
            compile(
                ast.Module(body=[method], type_ignores=[]), "<recv-packet>", "exec"
            ),
            namespace,
        )
        for queued in (False, True):
            with self.subTest(queued=queued):
                packet = (object(), {})
                scheduler = SimpleNamespace(
                    spec_algorithm=SimpleNamespace(is_clear_tree_remote=lambda: True),
                    tp_size=1,
                    tp_rank=0,
                    sr_server=SimpleNamespace(
                        recv_batch=Mock(return_value=packet), last_recv_queued=queued
                    ),
                )
                self.assertIs(namespace[method.name](scheduler), packet)
                self.assertEqual(scheduler._clear_recv_queued, queued)
                scheduler.sr_server.recv_batch.assert_called_once_with(timeout_ms=50)

        import sys

        from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
            Top1EMA,
            WidthGain,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            ClearBatchRequest,
        )
        from sglang.srt.speculative.standalone_remote import sr_align

        mm_module = "sglang.srt.speculative.clear_tree_remote.clear_tree_mm_source"
        mm_stub = {mm_module: SimpleNamespace(payload_from_pickleable=Mock())}
        namespace["ClearBatchRequest"] = ClearBatchRequest
        batch = ClearBatchRequest(
            session_id="sess", rpc_seq=3, reqs=[], action=ClearAction.STEP
        )
        for ema, gains in (
            (None, None),
            (Top1EMA(0.7, 12), None),
            (None, {}),
            (None, {4: WidthGain(0.5, 2.0, 9), 8: WidthGain(1.0, 5.0, 10)}),
        ):
            with self.subTest(ema=ema, gains=gains):
                shared = dict(
                    spec_algorithm=SimpleNamespace(is_clear_tree_remote=lambda: True),
                    tp_size=2,
                    tp_group=None,
                    tp_cpu_group=None,
                )
                root = SimpleNamespace(
                    **shared,
                    tp_rank=0,
                    _clear_top1_ema=ema,
                    _clear_w_pgc=gains,
                    sr_server=SimpleNamespace(
                        recv_batch=Mock(return_value=(batch, {}))
                    ),
                )
                rank = SimpleNamespace(
                    **shared,
                    tp_rank=1,
                    _clear_top1_ema=None if ema is None else Top1EMA(0.4),
                    _clear_w_pgc=None if gains is None else {2: WidthGain(0.1, 1.0, 1)},
                )
                with patch.dict(sys.modules, mm_stub):
                    with patch.object(
                        sr_align,
                        "broadcast_sr_obj",
                        side_effect=lambda packet, *_: packet,
                    ) as broadcast:
                        self.assertEqual(namespace[method.name](root)[0].rpc_seq, 3)
                        packet = broadcast.call_args.args[0]
                    self.assertEqual(len(packet), 2 if ema is None and gains is None else 3)
                    with patch.object(
                        sr_align, "broadcast_sr_obj", return_value=packet
                    ):
                        self.assertEqual(namespace[method.name](rank)[0].rpc_seq, 3)
                self.assertEqual(rank._clear_top1_ema, ema)
                self.assertEqual(rank._clear_w_pgc, gains)

    def test_fixed_accept_stays_off(self):
        clear = SimpleNamespace(fixed_accept_skip="clear_tree")
        named = SimpleNamespace(speculative_algorithm="CLEAR_TREE_REMOTE")
        opt = SimpleNamespace(speculative_algorithm="OPT_TREE_REMOTE")
        self.assertEqual(static_disable_reason(clear), "clear_tree")
        self.assertIsNone(getattr(named, "fixed_accept_skip", None))
        self.assertNotEqual(static_disable_reason(named), "clear_tree")
        self.assertEqual(static_disable_reason(opt), "opt_tree")


def _link_children(layout):
    nxt = layout.retrive_next_token
    sib = layout.retrive_next_sibling
    batch, width = nxt.shape
    children = []
    for row in range(int(batch)):
        kids = [[] for _ in range(int(width))]
        for parent in range(int(width)):
            child = int(nxt[row, parent])
            while child != -1:
                kids[parent].append(child)
                child = int(sib[row, child])
        children.append(kids)
    return children


def _rpd_batch(bs, vocab=64):
    reqs = [SimpleNamespace(output_ids=[1], sr_step_id=None) for _ in range(bs)]
    return SimpleNamespace(sampling_info=SimpleNamespace(vocab_size=vocab), reqs=reqs)


class ClearTreeRpdTest(CustomTestCase):
    """The RPD topology width is this round's K + 1, not the build width W."""

    def test_rpd_width_follows_verify_k(self):
        import torch

        from sglang.srt.speculative.clear_tree_remote.clear_tree_layout import (
            build_tree_from_parents,
            opt_parent_slots,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            attach_clear_rpd_input,
        )

        device = torch.device("cpu")
        # Flat-table shapes (W=8 with K=16, W=4 with K=8). Online K reuses the
        # same adapter: the topology width is K + 1, never W.
        for width, k in ((4, 8), (8, 16)):
            with self.subTest(width=width, k=k):
                server_args = _args(
                    speculative_verify_mode="rpd", clear_tree_width=width
                )
                parents = [-1] + [index - 1 for index in range(1, k)]
                parents[k // 2] = -1
                parent_rows = [parents, [-1] * k]
                token_rows = [[10 + index for index in range(k)], [0] * k]
                no_draft = [False, True]
                spec = SimpleNamespace()
                owner = attach_clear_rpd_input(
                    None,
                    server_args,
                    spec,
                    _rpd_batch(2),
                    [1, 2],
                    token_rows,
                    parent_rows,
                    no_draft,
                    device,
                    num_verify=k + 1,
                    tree_topk=2,
                    max_depth=10,
                )
                context = spec.sr_rpd_input
                self.assertIs(context, owner.rpd_input)
                self.assertTrue(context.current())
                self.assertEqual(tuple(context.tree.shape), (4, 2, k + 1))
                slots = opt_parent_slots(parent_rows, no_draft)
                for row, slot, parent in context.edges:
                    self.assertEqual(parent, slots[row][slot])
                self.assertTrue(all(row == 0 for row, _s, _p in context.edges))
                self.assertEqual(len(context.edges), k)
                layout = build_tree_from_parents(
                    torch.tensor([parents], dtype=torch.long),
                    torch.tensor([3], dtype=torch.long),
                )
                self.assertEqual(
                    context.topology.children[0], _link_children(layout)[0]
                )
                self.assertEqual(
                    context.topology.children[1], [[] for _ in range(k + 1)]
                )

    def test_rpd_off_leaves_spec_info(self):
        import torch

        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            attach_clear_rpd_input,
        )

        for mode in ("auto", "greedy", None):
            spec = SimpleNamespace()
            owner = attach_clear_rpd_input(
                None,
                _args(speculative_verify_mode=mode),
                spec,
                _rpd_batch(1),
                [1],
                [[2, 3]],
                [[-1, 0]],
                [False],
                torch.device("cpu"),
                num_verify=3,
                tree_topk=2,
                max_depth=10,
            )
            self.assertIsNone(owner)
            self.assertFalse(hasattr(spec, "sr_rpd_input"))

    def test_rpd_tau0_matches_greedy_when_k_differs_from_w(self):
        import torch

        from sglang.srt.speculative.clear_tree_remote.clear_tree_layout import (
            build_tree_from_parents,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            attach_clear_rpd_input,
        )
        from sglang.srt.speculative.rpd_verify import _rpd_select_host
        from sglang.srt.speculative.tree_verify import verify_tree_greedy_ref

        k = 8
        width = k + 1
        vocab = 64
        gen = torch.Generator().manual_seed(7)
        parent_rows = [[-1, 0, 1, 2, -1, 4, 5, 6]]
        token_rows = [[2, 3, 4, 5, 6, 7, 8, 9]]
        roots = [1]
        for _ in range(5):
            parents = [-1]
            for index in range(1, k):
                parents.append(
                    int(torch.randint(-1, index, (1,), generator=gen).item())
                )
            parent_rows.append(parents)
            token_rows.append([20 + index for index in range(k)])
            roots.append(8)
        bs = len(parent_rows)
        layout = build_tree_from_parents(
            torch.tensor(parent_rows, dtype=torch.long),
            torch.ones(bs, dtype=torch.long),
        )
        candidates = torch.tensor(
            [[root, *tokens] for root, tokens in zip(roots, token_rows)],
            dtype=torch.long,
        )
        logits = torch.randn(bs * width, vocab, generator=gen)
        for row, token in ((0, 2), (1, 3), (2, 4), (3, 0)):
            logits[row].fill_(-1)
            logits[row, token] = 10
        star = logits.argmax(dim=-1).reshape(bs, width)
        predicts = torch.zeros(bs * width, dtype=torch.int32)
        accept_index = torch.full((bs, width), -1, dtype=torch.int32)
        accept_length = torch.empty(bs, dtype=torch.int32)
        verify_tree_greedy_ref(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_length,
            candidates=candidates,
            retrive_index=layout.retrive_index,
            retrive_next_token=layout.retrive_next_token,
            retrive_next_sibling=layout.retrive_next_sibling,
            target_predict=star,
        )
        spec = SimpleNamespace()
        # Build width W=4 differs from K=8; the adapter must not read it.
        attach_clear_rpd_input(
            None,
            _args(speculative_verify_mode="rpd", clear_tree_width=4),
            spec,
            _rpd_batch(bs, vocab),
            roots,
            token_rows,
            parent_rows,
            [False] * bs,
            torch.device("cpu"),
            num_verify=width,
            tree_topk=2,
            max_depth=10,
        )
        context = spec.sr_rpd_input
        edge_count = len(context.edges)
        accept, _lengths, _folded = _rpd_select_host(
            context.topology,
            star.tolist(),
            [[0.0] * edge_count, [0.0] * edge_count],
            0.0,
            True,
            width,
            bs * width,
            bs * width + 1,
        )
        self.assertEqual(accept, accept_index.tolist())
        self.assertEqual(accept[0][:4], [0, 1, 2, 3])

    def test_target_info_carries_verify_mode(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            _TARGET_KEYS,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            parse_target_info,
        )

        batch = ClearBatchRequest(
            session_id="s",
            rpc_seq=1,
            action=ClearAction.PREFILL,
            target_info={"tp": 2, "verify_mode": "rpd"},
        )
        back = ClearBatchRequest.from_dict(batch.to_dict())
        self.assertEqual(back.target_info, {"tp": 2, "verify_mode": "rpd"})
        self.assertEqual(parse_target_info({"tp": 2}), {"tp": 2})
        # Only RPD joins the fit identity: greedy/auto headers match files
        # written before verify_mode existed, and RPD files stay apart.
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            _target_identity,
            target_headers_match,
        )

        self.assertNotIn("verify_mode", _TARGET_KEYS)
        old_file = {"tp": 2, "page_size": 128}
        self.assertTrue(
            target_headers_match({**old_file, "verify_mode": "auto"}, old_file)
        )
        self.assertTrue(
            target_headers_match({**old_file, "verify_mode": "greedy"}, old_file)
        )
        self.assertFalse(
            target_headers_match({**old_file, "verify_mode": "rpd"}, old_file)
        )
        rpd_live = {**old_file, "verify_mode": "rpd", "prefit_batches": [1]}
        written = _target_identity(rpd_live)
        self.assertEqual(written, {**old_file, "verify_mode": "rpd"})
        self.assertTrue(target_headers_match(rpd_live, written))
        self.assertFalse(
            target_headers_match({**old_file, "verify_mode": "auto"}, written)
        )
        self.assertEqual(_target_identity({**old_file, "verify_mode": "auto"}), old_file)

    def test_target_info_carries_rpd_tau(self):
        import math

        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            _target_identity,
            target_headers_match,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            parse_target_info,
        )

        header = {"tp": 2, "verify_mode": "rpd", "rpd_tau": 0.4}
        batch = ClearBatchRequest(
            session_id="s",
            rpc_seq=1,
            action=ClearAction.PREFILL,
            target_info=dict(header),
        )
        back = ClearBatchRequest.from_dict(batch.to_dict())
        self.assertEqual(back.target_info, header)
        self.assertIs(type(back.target_info["rpd_tau"]), float)

        # A real number in [0, 1), or None, is kept; an int becomes a float.
        kept = parse_target_info({"rpd_tau": 0})
        self.assertEqual(kept, {"rpd_tau": 0.0})
        self.assertIs(type(kept["rpd_tau"]), float)
        self.assertEqual(parse_target_info({"rpd_tau": None}), {"rpd_tau": None})
        self.assertEqual(parse_target_info({"rpd_tau": 0.999}), {"rpd_tau": 0.999})
        for bad in (True, False, "0.4", math.nan, math.inf, 1.0, -0.1, [1]):
            with self.subTest(bad=bad):
                self.assertEqual(
                    parse_target_info({"tp": 2, "rpd_tau": bad}), {"tp": 2}
                )
        # Other keys still reject floats.
        self.assertEqual(parse_target_info({"tp": 2.0, "rpd_tau": 0.2}), {"rpd_tau": 0.2})

        # tau stays out of the fit identity: files are shared across tau.
        base = {"tp": 2, "page_size": 128, "verify_mode": "rpd"}
        self.assertTrue(
            target_headers_match({**base, "rpd_tau": 0.2}, {**base, "rpd_tau": 0.4})
        )
        self.assertTrue(target_headers_match({**base, "rpd_tau": 0.4}, base))
        self.assertEqual(_target_identity({**base, "rpd_tau": 0.4}), base)

    @staticmethod
    def _rpd_round(k, tau, seed):
        """One CPU RPD verify through the shared host plan."""
        import torch

        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            attach_clear_rpd_input,
        )
        from sglang.srt.speculative.standalone_remote.sr_rpd import (
            SRRPDWorkspace,
        )

        gen = torch.Generator().manual_seed(seed)
        vocab = 8
        width = k + 1
        bs = 3
        parent_rows, token_rows = [], []
        for row in range(bs):
            parents = [-1]
            for index in range(1, k):
                parents.append(int(torch.randint(-1, index, (1,), generator=gen)))
            if row == 0:
                parents[:3] = [-1, 0, 1]
            parent_rows.append(parents)
            token_rows.append(
                [int(t) for t in torch.randint(0, vocab, (k,), generator=gen)]
            )
        no_draft = [False, False, True]
        token_rows[2] = [0] * k
        parent_rows[2] = [-1] * k
        roots = [1, 2, 3]
        batch = SimpleNamespace(
            sampling_info=SimpleNamespace(vocab_size=vocab),
            reqs=[
                SimpleNamespace(rid=f"r{row}", output_ids=[1], sr_step_id=None)
                for row in range(bs)
            ],
        )
        spec = SimpleNamespace()
        owner = attach_clear_rpd_input(
            None,
            _args(speculative_verify_mode="rpd", clear_tree_width=4),
            spec,
            batch,
            roots,
            token_rows,
            parent_rows,
            no_draft,
            torch.device("cpu"),
            num_verify=width,
            tree_topk=2,
            max_depth=10,
        )
        logits = torch.randn(bs * width, vocab, generator=gen)
        # Row 0 follows its first three slots, so some path is accepted.
        for slot in range(3):
            logits[slot, token_rows[0][slot]] += 6.0
        workspace = SRRPDWorkspace()
        return owner, spec.sr_rpd_input, workspace, logits, parent_rows, width

    @staticmethod
    def _longest_from_mask(mask_hex, parents):
        bits = int(mask_hex, 16)
        reach = [False] * len(parents)
        best = 0
        for j, parent in enumerate(parents):
            ok = bool((bits >> j) & 1) and (parent < 0 or reach[parent])
            reach[j] = ok
            if ok:
                depth, up = 1, parent
                while up >= 0:
                    depth, up = depth + 1, parents[up]
                best = max(best, depth)
        return best

    def test_rpd_masks_match_shared_selection(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            rpd_valid_masks,
        )
        from sglang.srt.speculative.standalone_remote.sr_rpd import (
            verify_sr_rpd_host,
        )

        for k in (8, 16):
            for tau in (0.0, 0.3):
                with self.subTest(k=k, tau=tau):
                    owner, context, workspace, logits, parents, width = (
                        self._rpd_round(k, tau, seed=k)
                    )
                    self.assertIsNone(rpd_valid_masks(owner, workspace, tau))
                    self.assertIsNone(workspace.prepare(logits, context))
                    plan = verify_sr_rpd_host(
                        logits, context, workspace, tau, width
                    )
                    masks = rpd_valid_masks(owner, workspace, tau)
                    self.assertEqual(set(masks), {"r0", "r1"})
                    for row, rid in enumerate(("r0", "r1")):
                        self.assertEqual(
                            self._longest_from_mask(masks[rid], parents[row]),
                            plan.pre_lengths[row],
                        )
                    self.assertGreater(plan.pre_lengths[0], 0)
                    self.assertEqual(plan.pre_lengths[2], 0)

    @staticmethod
    def _random_rows(gen, bs, k, vocab):
        """ClearTree verify rows: parents before children, -2 pads at the tail."""
        import torch

        roots, token_rows, parent_rows, no_draft = [], [], [], []
        for row in range(bs):
            missing = row == bs - 1 and bs > 1
            filled = int(torch.randint(1, k + 1, (1,), generator=gen))
            parents = []
            for index in range(k):
                if missing:
                    parents.append(-1)
                elif index >= filled:
                    parents.append(-2)
                else:
                    parents.append(int(torch.randint(-1, index, (1,), generator=gen)))
            tokens = [int(t) for t in torch.randint(0, vocab, (k,), generator=gen)]
            roots.append(int(torch.randint(0, vocab, (1,), generator=gen)))
            token_rows.append([0] * k if missing else tokens)
            parent_rows.append(parents)
            no_draft.append(missing)
        return roots, token_rows, parent_rows, no_draft

    def test_clear_builder_matches_shared_builder(self):
        import torch

        from sglang.srt.speculative.clear_tree_remote.clear_tree_layout import (
            opt_parent_slots,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            ClearRpdOwner,
            build_clear_rpd_input,
        )
        from sglang.srt.speculative.standalone_remote.sr_rpd import (
            build_sr_rpd_input,
        )

        vocab = 50
        gen = torch.Generator().manual_seed(11)
        for k in (2, 4, 8, 16, 32, 64):
            for bs in (1, 2, 4):
                with self.subTest(k=k, bs=bs):
                    roots, token_rows, parent_rows, no_draft = self._random_rows(
                        gen, bs, k, vocab
                    )
                    slots = opt_parent_slots(parent_rows, no_draft)
                    owner = ClearRpdOwner()
                    key = (("r", bs, k),)
                    tokens = torch.tensor(token_rows, dtype=torch.int64)
                    want = build_sr_rpd_input(
                        torch.tensor(roots, dtype=torch.int64),
                        tokens,
                        torch.tensor(parent_rows, dtype=torch.int64),
                        torch.zeros_like(tokens),
                        topk=2,
                        steps=10,
                        width=k + 1,
                        vocab=vocab,
                        owner=owner,
                        generation=7,
                        batch_key=key,
                        parent_slots=slots,
                    )
                    got = build_clear_rpd_input(
                        roots,
                        token_rows,
                        slots,
                        width=k + 1,
                        vocab=vocab,
                        owner=owner,
                        generation=7,
                        batch_key=key,
                    )
                    self.assertIsNotNone(want)
                    self.assertIsNotNone(got)
                    self.assertEqual(got.tree.dtype, torch.int64)
                    self.assertEqual(tuple(got.tree.shape), tuple(want.tree.shape))
                    self.assertTrue(torch.equal(got.tree, want.tree))
                    self.assertEqual(list(got.edges), list(want.edges))
                    self.assertTrue(torch.equal(got.edge_index_cpu, want.edge_index_cpu))
                    self.assertEqual(got.edge_index_cpu.dtype, torch.int64)
                    self.assertEqual(got.topology, want.topology)
                    self.assertEqual(
                        (got.vocab, got.generation, got.batch_key),
                        (want.vocab, want.generation, want.batch_key),
                    )
                    self.assertIs(got.owner, owner)
                    self.assertIsNone(got.edge_index)
                    self.assertFalse(got.consumed)

    def test_clear_builder_declines_bad_rows(self):
        import torch

        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            ClearRpdOwner,
            attach_clear_rpd_input,
            build_clear_rpd_input,
        )

        owner = ClearRpdOwner()
        good = dict(width=3, vocab=8, owner=owner, generation=1)
        self.assertIsNotNone(
            build_clear_rpd_input([1], [[2, 3]], [[-1, 0, 1]], **good)
        )
        for roots, tokens, slots, extra in (
            ([1], [[2]], [[-1, 0, 1]], {}),
            ([1], [[2, 3]], [[-1, 0]], {}),
            ([1], [[2, 3]], [[-1, 0, 3]], {}),
            ([1, 2], [[2, 3]], [[-1, 0, 1]], {}),
            ([1], [[2, 3]], [[-1, 0, 1]], {"vocab": 0}),
            ([1], [[2, 3]], [[-1, 0, 1]], {"width": 0}),
        ):
            with self.subTest(tokens=tokens, slots=slots, extra=extra):
                self.assertIsNone(
                    build_clear_rpd_input(roots, tokens, slots, **{**good, **extra})
                )

        for topk, depth, tokens in ((1, 10, [[2, 3]]), (2, 0, [[2, 3]]), (2, 10, [[2]])):
            with self.subTest(topk=topk, depth=depth, tokens=tokens):
                with self.assertRaises(RuntimeError):
                    attach_clear_rpd_input(
                        None,
                        _args(speculative_verify_mode="rpd"),
                        SimpleNamespace(),
                        _rpd_batch(1),
                        [1],
                        tokens,
                        [[-1, 0]],
                        [False],
                        torch.device("cpu"),
                        num_verify=3,
                        tree_topk=topk,
                        max_depth=depth,
                    )

    def test_timed_workspace_matches_the_shared_one(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            clear_rpd_workspace,
            rpd_valid_masks,
        )
        from sglang.srt.speculative.standalone_remote.sr_rpd import (
            SRRPDWorkspace,
            verify_sr_rpd_host,
        )

        for k, tau in ((8, 0.3), (16, 0.0)):
            with self.subTest(k=k, tau=tau):
                owner, context, plain, logits, _parents, width = self._rpd_round(
                    k, tau, seed=k + 1
                )
                self.assertIsNone(plain.prepare(logits, context))
                want = verify_sr_rpd_host(logits, context, plain, tau, width)
                want_masks = rpd_valid_masks(owner, plain, tau)

                owner, context, _w, logits, _parents, width = self._rpd_round(
                    k, tau, seed=k + 1
                )
                timed = clear_rpd_workspace()
                self.assertIsInstance(timed, SRRPDWorkspace)
                metrics = SimpleNamespace(counts=Counter())
                self.assertIsNone(timed.prepare(logits, context, metrics))
                got = verify_sr_rpd_host(logits, context, timed, tau, width)
                self.assertEqual(got.rows, want.rows)
                self.assertEqual(got.tokens, want.tokens)
                self.assertEqual(got.pre_lengths, want.pre_lengths)
                self.assertEqual(rpd_valid_masks(owner, timed, tau), want_masks)
                self.assertEqual(metrics.counts["rpd_host_plan_hit"], 1)
                stamps = timed.clear_stamps
                self.assertLessEqual(stamps["stats_start"], stamps["stats_end"])
                self.assertLessEqual(stamps["stats_end"], stamps["plan"])

    def test_rpd_timing_reads_this_verify_only(self):
        import time

        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            clear_rpd_workspace,
            rpd_timing,
        )
        from sglang.srt.speculative.standalone_remote.sr_rpd import (
            verify_sr_rpd_host,
        )

        owner, context, _w, logits, _parents, width = self._rpd_round(
            8, 0.3, seed=5
        )
        self.assertIsInstance(owner.build_us, int)
        self.assertGreaterEqual(owner.build_us, 0)
        spec = SimpleNamespace(sr_rpd_input=context)
        workspace = clear_rpd_workspace()
        since = time.perf_counter_ns()
        workspace.prepare(logits, context)
        verify_sr_rpd_host(logits, context, workspace, 0.3, width)
        timing = rpd_timing(owner, workspace, spec, since, mask_us=12)
        self.assertEqual(timing["rpd_build_us"], owner.build_us)
        for name in ("rpd_stats_us", "rpd_select_us"):
            self.assertIsInstance(timing[name], int)
            self.assertGreaterEqual(timing[name], 0)
        self.assertEqual(timing["rpd_mask_us"], 12)

        # Stamps from an earlier verify (device fallback this time) are not
        # this verify's; another context's build is not either.
        later = rpd_timing(
            owner, workspace, SimpleNamespace(), time.perf_counter_ns()
        )
        self.assertEqual(
            later,
            {
                "rpd_build_us": None,
                "rpd_stats_us": None,
                "rpd_select_us": None,
                "rpd_mask_us": None,
            },
        )
        self.assertIsNone(rpd_timing(None, None, spec, since)["rpd_build_us"])
        self.assertIsNone(rpd_timing(owner, object(), spec, since)["rpd_stats_us"])

    def test_rpd_masks_only_on_tp_rank_zero(self):
        namespace = _source_methods(
            "python/sglang/srt/speculative/clear_tree_remote/clear_tree_worker.py",
            "ClearTreeRemoteWorker",
            ["_rpd_masks"],
            {"logger": Mock()},
        )
        build = namespace["_rpd_masks"]
        target = "sglang.srt.speculative.clear_tree_remote.clear_tree_rpd.rpd_valid_masks"
        with patch(target, return_value={"r0": "1"}) as masks:
            for rank, mode, expected in (
                (0, "rpd", {"r0": "1"}),
                (1, "rpd", None),
                (0, "auto", None),
            ):
                worker = SimpleNamespace(
                    server_args=SimpleNamespace(
                        speculative_verify_mode=mode, speculative_rpd_tau=0.2
                    ),
                    tp_rank=rank,
                    _clear_rpd_owner=object(),
                    _rpd_workspace=object(),
                )
                self.assertEqual(build(worker), expected)
            self.assertEqual(masks.call_count, 1)

    def test_rpd_masks_none_when_stale_or_unresolved(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_rpd import (
            rpd_valid_masks,
        )
        from sglang.srt.speculative.standalone_remote.sr_rpd import (
            verify_sr_rpd_host,
        )

        owner, context, workspace, logits, _parents, width = self._rpd_round(
            8, 0.3, seed=3
        )
        workspace.prepare(logits, context)
        verify_sr_rpd_host(logits, context, workspace, 0.3, width)
        self.assertIsNotNone(rpd_valid_masks(owner, workspace, 0.3))
        self.assertIsNone(rpd_valid_masks(None, workspace, 0.3))
        self.assertIsNone(rpd_valid_masks(owner, None, 0.3))
        edge_index = workspace.edge_index
        workspace.edge_index = edge_index.clone()
        self.assertIsNone(rpd_valid_masks(owner, workspace, 0.3))
        workspace.edge_index = edge_index
        workspace.unresolved = True
        self.assertIsNone(rpd_valid_masks(owner, workspace, 0.3))

    def test_verify_rpd_wire_roundtrip(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            complete_verify_report,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
            attach_verify_report,
            parse_rpd_masks,
        )

        frozen = {"session": "s", "rpc_seq": 4, "b": 1, "k": 8, "seq_lens": [10]}
        report = complete_verify_report(frozen, True, rpd={"r0": "1f"})
        self.assertEqual(report["rpd"], {"r0": "1f"})
        self.assertNotIn(
            "rpd", complete_verify_report({**frozen, "k": 0}, False, rpd={"r0": "1"})
        )
        self.assertNotIn("rpd", complete_verify_report(frozen, True))
        batch = ClearBatchRequest(session_id="s", rpc_seq=5, action=ClearAction.STEP)
        self.assertTrue(attach_verify_report(batch, report, "s"))
        back = ClearBatchRequest.from_dict(batch.to_dict())
        self.assertEqual(back.target_verify_rpd, {"r0": "1f"})
        self.assertEqual(back.target_verify_k, 8)
        for bad in (
            {"r0": "xyz"},
            {"r0": "1" * 17},
            {"r0": ""},
            {"r0": 31},
            {1: "1f"},
            {"r0": "1f", "r1": "ABC"},
            [],
            {},
        ):
            self.assertIsNone(parse_rpd_masks(bad))
        plain = ClearBatchRequest(session_id="s", rpc_seq=6, action=ClearAction.STEP)
        self.assertNotIn("target_verify_rpd", plain.to_dict())
        self.assertIsNone(ClearBatchRequest.from_dict(plain.to_dict()).target_verify_rpd)


class _DraftSocket:
    def __init__(self, *responses):
        self.recv_multipart = Mock(side_effect=responses)
        self.setsockopt = Mock()


class ClearTreeDraftTransportTest(CustomTestCase):
    def _server(self, *responses):
        # Exercise recv_batch without binding a real ROUTER or opening a context.
        server = transport.ClearDraftServer.__new__(transport.ClearDraftServer)
        server._socket = _DraftSocket(*responses)
        server._comm_pending = None
        server.comm_metrics = Mock()
        server._last_identity = None
        server.last_recv_queued = False
        return server

    def _frames(self):
        batch = ClearBatchRequest(
            session_id="session",
            rpc_seq=3,
            action=ClearAction.STEP,
            reqs=[ClearDraftRequest(rid="r", committed_ids=[1, 2])],
        )
        return batch, [b"target", *transport._pack_request(batch)]

    def test_immediate_request_is_queued(self):
        batch, frames = self._frames()
        server = self._server(frames)

        result = server.recv_batch(timeout_ms=17)

        self.assertEqual(result, (batch, {}))
        self.assertTrue(server.last_recv_queued)
        server._socket.recv_multipart.assert_called_once_with(
            flags=zmq.NOBLOCK, copy=False
        )
        server._socket.setsockopt.assert_not_called()
        self.assertEqual(server._last_identity, b"target")
        self.assertEqual(server._comm_pending.key, ("session", 3))

    def test_again_then_request_is_not_queued(self):
        batch, frames = self._frames()
        for timeout, expected_timeout in ((None, -1), (17, 17), (0, 1)):
            with self.subTest(timeout=timeout):
                server = self._server(zmq.Again(), frames)
                server.last_recv_queued = True

                self.assertEqual(server.recv_batch(timeout), (batch, {}))

                self.assertFalse(server.last_recv_queued)
                self.assertEqual(
                    server._socket.recv_multipart.call_args_list,
                    [
                        call(flags=zmq.NOBLOCK, copy=False),
                        call(copy=False),
                    ],
                )
                server._socket.setsockopt.assert_called_once_with(
                    zmq.RCVTIMEO, expected_timeout
                )

    def test_full_timeout_clears_previous_queued_result(self):
        _, frames = self._frames()
        server = self._server(frames, zmq.Again(), zmq.Again())
        self.assertIsNotNone(server.recv_batch(17))
        self.assertTrue(server.last_recv_queued)

        self.assertIsNone(server.recv_batch(17))

        self.assertFalse(server.last_recv_queued)
        self.assertIsNone(server._comm_pending)
        server._socket.setsockopt.assert_called_once_with(zmq.RCVTIMEO, 17)
        server.comm_metrics.record.assert_called_once_with(
            ClearAction.STEP, "abandoned", ANY
        )

    def test_receive_errors_clear_previous_queued_result(self):
        _, frames = self._frames()
        for responses in (
            (RuntimeError("probe failed"),),
            (zmq.Again(), RuntimeError("blocking receive failed")),
        ):
            with self.subTest(responses=responses):
                server = self._server(frames, *responses)
                self.assertIsNotNone(server.recv_batch(17))
                self.assertTrue(server.last_recv_queued)

                self.assertIsNone(server.recv_batch(17))

                self.assertFalse(server.last_recv_queued)
                self.assertIsNone(server._comm_pending)
                server.comm_metrics.record.assert_any_call("unknown", "recv_error")

    def test_timeout_option_error_is_not_queued(self):
        server = self._server(zmq.Again())
        server.last_recv_queued = True
        server._socket.setsockopt.side_effect = RuntimeError("setsockopt failed")

        self.assertIsNone(server.recv_batch(17))

        self.assertFalse(server.last_recv_queued)
        server._socket.recv_multipart.assert_called_once_with(
            flags=zmq.NOBLOCK, copy=False
        )
        server.comm_metrics.record.assert_called_once_with("unknown", "recv_error")

    def test_empty_or_malformed_request_is_not_queued(self):
        _, frames = self._frames()
        for bad_frames in (
            [],
            [b"target", b"wrong magic"],
            [b"target", b"CTCTRL", b"invalid pickle"],
        ):
            for queued in (True, False):
                with self.subTest(frames=bad_frames, queued=queued):
                    responses = [bad_frames] if queued else [zmq.Again(), bad_frames]
                    server = self._server(frames, *responses)
                    self.assertIsNotNone(server.recv_batch(17))
                    self.assertTrue(server.last_recv_queued)

                    self.assertIsNone(server.recv_batch(17))

                    self.assertFalse(server.last_recv_queued)
                    self.assertIsNone(server._comm_pending)
                    if bad_frames:
                        server.comm_metrics.record.assert_any_call(
                            "unknown", "unpack_error"
                        )

    def test_unpack_preserves_multimodal_return(self):
        batch, frames = self._frames()
        mm = {"r": object()}
        server = self._server(frames)
        with patch.object(transport, "_unpack_request", return_value=(batch, mm)):
            result = server.recv_batch(17)

        self.assertEqual(result, (batch, mm))
        self.assertIs(result[1], mm)
        self.assertTrue(server.last_recv_queued)


@contextmanager
def _bonus_prediction(value):
    # Restore the caller's environment, including an originally absent flag.
    with patch.dict(os.environ):
        os.environ.pop("SGLANG_CLEAR_BONUS_PREDICTION", None)
        if value is not None:
            os.environ["SGLANG_CLEAR_BONUS_PREDICTION"] = value
        yield


class ClearTreeBonusPredictionTest(CustomTestCase):
    def setUp(self):
        super().setUp()
        import torch

        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_config,
            clear_tree_forward,
            clear_tree_lease,
        )

        self.torch = torch
        self.config = clear_tree_config
        self.forward = clear_tree_forward
        self.lease = clear_tree_lease

    def _host(self, *, finished=False):
        torch = self.torch
        pool = torch.full((1, 16), -1, dtype=torch.int32)
        freed = []

        def free(slots):
            freed.extend(int(slot) for slot in slots.tolist())

        def rollback(req, keep):
            end = int(req.kv_allocated_len)
            free(pool[0, keep:end][pool[0, keep:end] >= 0])
            pool[0, keep:end] = -1
            req.kv_allocated_len = req.kv_committed_len = keep

        host = SimpleNamespace(
            server_args=_args(clear_tree_role="draft", clear_tree_width=2),
            tree_cache=SimpleNamespace(page_size=1),
            req_to_token_pool=SimpleNamespace(req_to_token=pool, device=pool.device),
            token_to_kv_pool_allocator=SimpleNamespace(free=free),
            _sr_device_poisoned=False,
            _sr_is_finished=lambda _req: finished,
            _sr_pause_req=Mock(),
            _clear_rollback=Mock(side_effect=rollback),
            last_batch="stale",
            cur_batch="stale",
        )
        return host, pool, freed

    def _req(self, allocated=5):
        return SimpleNamespace(
            rid="r",
            req_pool_idx=0,
            origin_input_ids=[1, 2, 3],
            output_ids=[],
            kv_committed_len=3,
            kv_allocated_len=allocated,
            clear_tree_lease=None,
        )

    def _state(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import (
            ClearTreeState,
            expand_from_topk,
            seed_from_topk,
        )

        torch = self.torch
        state = ClearTreeState.create(
            self.config.ClearTreeConfig(width=2, tau=-1.0, max_depth=4)
        )
        seed_from_topk(state, torch.tensor([0.6, 0.4]), torch.tensor([20, 30]))
        expand_from_topk(
            state,
            torch.tensor([[0.5, 0.2], [0.4, 0.1]]),
            torch.tensor([[21, 31], [22, 32]]),
        )
        state.finished = True
        return state

    def _job(self, host, *, complete=False):
        req = self._req(allocated=7 if complete else 5)
        runner = SimpleNamespace(
            scheduler=host,
            req=req,
            prefix_len=3,
            cached_len=req.kv_allocated_len,
            layer_slots=[self.torch.tensor([100, 101])],
            bonus_ids=[self.torch.tensor([1, 2, 3])],
        )
        if complete:
            runner.layer_slots.append(self.torch.tensor([200, 201]))
        return SimpleNamespace(
            req=req,
            runner=runner,
            keep=3,
            window=([20, 21], [-1, 0], [0, 0]),
            state=self._state(),
        )

    def _batch_fixture(self, count=2):
        torch = self.torch
        host, _pool, freed = self._host()
        pool = torch.full((count, 128), -1, dtype=torch.int64)
        host.req_to_token_pool.req_to_token = pool
        jobs = []
        for i in range(count):
            job = self._job(host, complete=True)
            job.req.rid = str(i)
            job.req.req_pool_idx = i
            job.runner.prefix_len += i
            job.runner.cached_len += i
            job.req.kv_allocated_len = job.runner.cached_len
            job.runner._alloc_layer_slots = Mock()
            jobs.append(job)
        allocator = host.token_to_kv_pool_allocator
        allocator.available_size = Mock(return_value=1000)
        allocator.alloc = Mock(side_effect=lambda n: torch.arange(100, 100 + n))
        host.tree_cache.token_to_kv_pool_allocator = allocator
        host.tree_cache.evictable_size = Mock(return_value=10000)
        host.tree_cache.evict = Mock()
        return host, jobs, pool, freed

    def _candidate(self, token=9, rank=0, parent=-1, chain=()):
        return self.forward._BonusCandidate(parent, token, 3, chain, end_rank=rank)

    @contextmanager
    def _batch_runtime(self, host, *, fail=None):
        # Scoped stubs keep this CPU check independent of Triton/sgl_kernel.
        from types import ModuleType

        torch = self.torch
        common = ModuleType("sglang.srt.mem_cache.common")
        utils = ModuleType("sglang.srt.speculative.spec_utils")

        def alloc(cache, n):
            if cache.token_to_kv_pool_allocator.available_size() < n:
                cache.evict(n)
            return cache.token_to_kv_pool_allocator.alloc(n)

        def assign(rows, pool, starts, ends, loc, count):
            offset = 0
            for i in range(count):
                n = int(ends[i] - starts[i])
                pool[int(rows[i]), int(starts[i]) : int(ends[i])] = loc[
                    offset : offset + n
                ]
                offset += n
            if fail == "assign":
                raise RuntimeError("assign failed after writing")

        common.alloc_token_slots = Mock(side_effect=alloc)
        utils.assign_req_to_token_pool_func = Mock(side_effect=assign)
        output = {}

        def verify(_host, runners, tokens, positions, mask, loc, cached, **kwargs):
            if fail == "batch":
                raise RuntimeError("batch construction failed")
            output.update(
                runners=runners,
                tokens=tokens,
                positions=positions,
                mask=mask,
                loc=loc,
                cached=cached,
                kwargs=kwargs,
            )
            return SimpleNamespace(spec_info=SimpleNamespace(is_bonus=True))

        def run(_batch):
            if fail == "forward":
                raise RuntimeError("forward failed")
            n = output["loc"].numel()
            output["logits"] = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
            return SimpleNamespace(
                logits_output=SimpleNamespace(next_token_logits=output["logits"]),
                can_run_cuda_graph=True,
            )

        host.run_batch = Mock(side_effect=run)
        with patch.dict(
            "sys.modules",
            {
                common.__name__: common,
                utils.__name__: utils,
            },
        ), patch.object(
            self.forward, "_verify_batch_many", side_effect=verify
        ) as batch:
            yield common.alloc_token_slots, utils.assign_req_to_token_pool_func, batch, output

    def test_bonus_batch_one_allocation_forward_copy_and_owned_logits(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        for count in (2, 3, 4):
            with self.subTest(count=count):
                host, jobs, pool, freed = self._batch_fixture(count)
                width = 4
                entries = [
                    (
                        job,
                        self.forward.bonus_verify_chunks(
                            [
                                self._candidate(20 + i),
                                self._candidate(30 + i, 1, 0, (3 + i,)),
                            ]
                            + ([self._candidate(40 + i, 2)] if i % 2 else []),
                            width,
                        )[0],
                    )
                    for i, job in enumerate(jobs)
                ]
                with self._batch_runtime(host) as (
                    alloc,
                    assign,
                    batch,
                    output,
                ), patch.object(
                    self.forward,
                    "_read_bonus_slot_ids",
                    wraps=self.forward._read_bonus_slot_ids,
                ) as read:
                    self.assertTrue(self.forward._run_bonus_group(host, entries, width))
                alloc.assert_called_once_with(host.tree_cache, count * width)
                assign.assert_called_once()
                batch.assert_called_once()
                read.assert_called_once()
                host.run_batch.assert_called_once()
                host.tree_cache.evict.assert_not_called()
                self.assertEqual(output["kwargs"], {"is_bonus": True})
                counts = get_sr_round_metrics(host, "Draft").counts
                self.assertEqual(counts["opt_bonus_forwards"], 1)
                self.assertEqual(counts["opt_bonus_graph"], 1)
                self.assertEqual(counts["opt_bonus_requests"], count)
                self.assertEqual(counts["opt_bonus_query_rows"], count * width)
                self.assertEqual(
                    counts["opt_bonus_padding_rows"],
                    sum(width - 2 - i % 2 for i in range(count)),
                )
                self.assertFalse(
                    any(name.startswith("opt_bonus_batch_") for name in counts)
                )
                self.assertEqual(output["positions"].tolist(), [3] * count * width)
                self.assertEqual(output["cached"], [7 + i for i in range(count)])
                offset = 0
                for i, job in enumerate(jobs):
                    end = 7 + i
                    mask = output["mask"][
                        offset : offset + width * (end + width)
                    ].reshape(width, end + width)
                    offset += width * (end + width)
                    self.assertTrue(mask[0, : 3 + i].all())
                    self.assertFalse(mask[0, 3 + i : end].any())
                    self.assertTrue(mask[1, 3 + i])
                    self.assertEqual(
                        mask[:, end:].tolist(),
                        self.torch.eye(width, dtype=self.torch.bool).tolist(),
                    )
                    self.assertEqual(pool[i, end : end + width].tolist(), [-1] * width)
                    self.assertEqual(job.req.kv_allocated_len, end)
                    self.assertEqual(job.runner.cached_len, end)
                    self.assertEqual(len(job.runner.layer_slots), 2)
                    self.assertEqual(
                        [g.slot for g in job.req.opt_bonus_guesses],
                        list(range(100 + i * width, 102 + i * width + i % 2)),
                    )
                    self.assertEqual(
                        job.req.opt_bonus_guesses[0].logits.tolist(),
                        [float(i * width * 3 + j) for j in range(3)],
                    )
                output["logits"].fill_(-100)
                self.assertEqual(
                    jobs[0].req.opt_bonus_guesses[0].logits.tolist(), [0.0, 1.0, 2.0]
                )
                self.assertCountEqual(
                    freed,
                    [
                        100 + i * width + j
                        for i in range(count)
                        for j in range(2 + i % 2, width)
                    ],
                )
                for job in jobs:
                    self.lease.release_opt_bonus_guesses(host, job.req)
                    self.lease.release_opt_bonus_guesses(host, job.req)
                self.assertCountEqual(freed, range(100, 100 + count * width))

    def test_bonus_batch_free_budget_excludes_evictable_and_checks_map(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        for reason in ("kv", "map", "duplicate", "swa"):
            with self.subTest(reason=reason):
                host, jobs, pool, freed = self._batch_fixture()
                if reason == "kv":
                    host.token_to_kv_pool_allocator.available_size.return_value = 7
                elif reason == "map":
                    jobs[0].runner.cached_len = 127
                elif reason == "duplicate":
                    jobs[1].req.req_pool_idx = 0
                else:
                    host.token_to_kv_pool_allocator.full_attn_allocator = object()
                    host.token_to_kv_pool_allocator.swa_attn_allocator = object()
                entries = [
                    (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
                    for job in jobs
                ]
                with self._batch_runtime(host) as (alloc, assign, batch, _output):
                    self.assertFalse(self.forward._run_bonus_group(host, entries, 4))
                alloc.assert_not_called()
                assign.assert_not_called()
                batch.assert_not_called()
                host.tree_cache.evict.assert_not_called()
                if reason != "swa":
                    host.tree_cache.evictable_size.assert_not_called()
                self.assertEqual(freed, [])
                self.assertTrue((pool == -1).all())
                if reason == "swa":
                    self.assertEqual(
                        get_sr_round_metrics(host, "Draft").counts[
                            "opt_bonus_skipped_allocator"
                        ],
                        1,
                    )

    def test_bonus_batch_failure_restores_all_requests_without_double_free(self):
        for fail in ("assign", "batch", "forward", "d2h", "clone", "shape"):
            with self.subTest(fail=fail):
                host, jobs, pool, freed = self._batch_fixture()
                entries = [
                    (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
                    for job in jobs
                ]
                with self._batch_runtime(host, fail=fail), ExitStack() as stack:
                    if fail == "d2h":
                        stack.enter_context(
                            patch.object(
                                self.forward,
                                "_read_bonus_slot_ids",
                                side_effect=RuntimeError("copy failed"),
                            )
                        )
                    elif fail == "clone":
                        stack.enter_context(
                            patch.object(
                                self.lease,
                                "OptBonusGuess",
                                side_effect=[object(), RuntimeError("clone failed")],
                            )
                        )
                    elif fail == "shape":
                        stack.enter_context(
                            patch.object(
                                self.forward,
                                "_as_layer_rows",
                                side_effect=RuntimeError("bad shape"),
                            )
                        )
                    with self.assertRaises(RuntimeError):
                        self.forward._run_bonus_group(host, entries, 4)
                self.assertCountEqual(freed, range(100, 108))
                self.assertTrue((pool == -1).all())
                for job in jobs:
                    self.assertEqual(job.req.kv_allocated_len, job.runner.cached_len)
                    self.assertIsNone(getattr(job.req, "opt_bonus_guesses", None))
                self.assertFalse(host._sr_device_poisoned)

    def test_bonus_batch_allocation_failure_has_no_map_or_slots(self):
        host, jobs, pool, freed = self._batch_fixture()
        host.token_to_kv_pool_allocator.alloc.side_effect = RuntimeError("alloc failed")
        entries = [
            (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
            for job in jobs
        ]
        with self._batch_runtime(host) as (_alloc, assign, batch, _output):
            with self.assertRaisesRegex(RuntimeError, "alloc failed"):
                self.forward._run_bonus_group(host, entries, 4)
        assign.assert_not_called()
        batch.assert_not_called()
        self.assertTrue((pool == -1).all())
        self.assertEqual(freed, [])

    def test_bonus_batch_unknown_free_is_quarantined_not_retried(self):
        host, jobs, _pool, freed = self._batch_fixture()
        entries = [
            (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
            for job in jobs
        ]
        host.token_to_kv_pool_allocator.free = Mock(
            side_effect=RuntimeError("free uncertain")
        )
        with self._batch_runtime(host), self.assertRaises(RuntimeError):
            self.forward._run_bonus_group(host, entries, 4)
        host.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertTrue(host._sr_device_poisoned)
        record = host._sr_kv_quarantine.records[0]
        self.assertEqual(record.owner.loc.numel(), 8)
        host._sr_kv_quarantine.reclaim(host.token_to_kv_pool_allocator)
        host.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(freed, [])

    def test_bonus_batch_poison_retains_slots_without_free(self):
        host, jobs, _pool, freed = self._batch_fixture()
        entries = [
            (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
            for job in jobs
        ]

        def poison(_batch):
            host._sr_device_poisoned = True
            raise RuntimeError("device lost")

        with self._batch_runtime(host):
            host.run_batch.side_effect = poison
            with self.assertRaises(RuntimeError):
                self.forward._run_bonus_group(host, entries, 4)
        self.assertEqual(freed, [])
        self.assertEqual(host._sr_kv_quarantine.records[0].owner.loc.numel(), 8)

    def test_batch_guesses_use_existing_accept_and_seed_logits(self):
        host, jobs, pool, freed = self._batch_fixture()
        entries = [
            (
                job,
                self.forward.bonus_verify_chunks(
                    [self._candidate(30 + i, parent=0, chain=(3 + i,))], 4
                )[0],
            )
            for i, job in enumerate(jobs)
        ]
        with self._batch_runtime(host):
            self.forward._run_bonus_group(host, entries, 4)
        for i, job in enumerate(jobs):
            req = job.req
            req.origin_input_ids = list(range(3 + i))
            req.output_ids = [20, 30 + i if i == 0 else 99]
            lease = self.lease.ClearTreeKVLease(
                keep=3 + i,
                layer_slots=((50 + i, 60 + i),),
                tokens=(20,),
                parents=(-1,),
                cols=(0,),
                depths=(0,),
            )
            self.lease.accept_opt_bonus_guess(host, req, lease, [50 + i])
            self.assertIsNone(req.opt_bonus_guesses)
            if i == 0:
                self.assertEqual(pool[i, 4 + i].item(), 100 + i * 4)
                self.assertEqual(req.opt_prefill_tail_logits.tolist(), [0.0, 1.0, 2.0])
            else:
                self.assertFalse(hasattr(req, "opt_prefill_tail_logits"))
        self.assertCountEqual(freed, [101, 102, 103, 104, 105, 106, 107])

    def test_bonus_batch_cleanup_wait_failure_quarantines_owner(self):
        host, jobs, _pool, freed = self._batch_fixture()
        loc = SimpleNamespace(device=self.torch.device("cuda"))
        owner = self.forward._BonusBatchOwner(
            [(job, []) for job in jobs],
            4,
            loc=loc,
            owned=self.torch.arange(100, 108),
            mapped=True,
        )
        stream = SimpleNamespace(
            synchronize=Mock(side_effect=RuntimeError("sync unknown"))
        )
        with patch.object(
            self.torch,
            "get_device_module",
            return_value=SimpleNamespace(current_stream=lambda: stream),
        ):
            with self.assertRaisesRegex(RuntimeError, "sync unknown"):
                self.forward._cleanup_bonus_batch(host, owner)
        self.assertTrue(host._sr_device_poisoned)
        self.assertTrue(owner.mapped)
        self.assertEqual(freed, [])
        self.assertIs(host._sr_kv_quarantine.records[0].owner, owner)

    def test_bonus_batch_path_metrics_and_no_serial_retry(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        for flag in (True, False, None):
            with self.subTest(flag=flag):
                host, jobs, _pool, _freed = self._batch_fixture()
                entries = [
                    (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
                    for job in jobs
                ]
                with self._batch_runtime(host):
                    run = host.run_batch.side_effect

                    def result(batch):
                        out = run(batch)
                        out.can_run_cuda_graph = flag
                        return out

                    host.run_batch.side_effect = result
                    self.forward._run_bonus_group(host, entries, 4)
                path = "unknown" if flag is None else ("graph" if flag else "eager")
                self.assertEqual(
                    get_sr_round_metrics(host, "Draft").counts["opt_bonus_" + path],
                    1,
                )
        host, jobs, _pool, _freed = self._batch_fixture()
        with _bonus_prediction("1"), patch.object(
            self.forward, "select_bonus_candidates", return_value=[self._candidate()]
        ), patch.object(
            self.forward, "_bonus_width", return_value=(4, False)
        ), patch.object(
            self.forward,
            "_run_bonus_group",
            side_effect=RuntimeError("optional failure"),
        ) as launch:
            self.forward.maybe_attach_bonus_guesses_many(host, jobs)
        launch.assert_called_once()
        self.assertTrue(all(not job.runner.bonus_ids for job in jobs))

    def test_bonus_width_pads_to_captured_shared_key_or_eager(self):
        host, _jobs, _pool, _freed = self._batch_fixture()
        graph = SimpleNamespace(
            capture_bs=[1, 2, 4],
            disable_padding=False,
            graphs={
                "r17_1": object(),
                "r9_4": object(),
                "r33_4": object(),
                "r64_4": object(),
                "r8_4": object(),
            },
            _make_graph_key=lambda b, s, w, extra=None: (
                f"r{w}_{b}" + (f"_s{extra}" if extra is not None else "")
            ),
        )
        host.req_to_token_pool.device = "cuda"
        host.model_worker = SimpleNamespace(
            model_runner=SimpleNamespace(graph_runner=graph)
        )
        self.assertEqual(self.forward._bonus_width(host, 1, 17), (17, True))
        self.assertEqual(self.forward._bonus_width(host, 4, 9), (9, True))
        # bs=3 pads to the captured batch 4 graph.
        self.assertEqual(self.forward._bonus_width(host, 3, 9), (9, True))
        # A layer width can cover a bonus need when it is the smaller captured key.
        self.assertEqual(self.forward._bonus_width(host, 3, 6), (8, True))
        # r65_4 is absent, so the caller splits at the widest captured key.
        self.assertEqual(self.forward._bonus_width(host, 4, 65), (64, True))
        self.assertEqual(self.forward._bonus_width(host, 5, 9), (9, False))
        graph.disable_padding = True
        self.assertEqual(self.forward._bonus_width(host, 3, 9), (9, False))
        host.model_worker.model_runner.graph_runner = None
        self.assertEqual(self.forward._bonus_width(host, 4, 7), (7, False))

    def test_bonus_many_batch3_reuses_padded_shared_graph(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        host, jobs, _pool, _freed = self._batch_fixture(3)
        host.req_to_token_pool.device = "cuda"
        graph = SimpleNamespace(
            capture_bs=[1, 2, 4],
            graphs={"r9_4": object()},
            _make_graph_key=lambda b, s, w, extra=None: f"r{w}_{b}",
        )
        host.model_worker = SimpleNamespace(
            model_runner=SimpleNamespace(graph_runner=graph)
        )
        plans = [self._candidate(i, i) for i in range(9)]
        with _bonus_prediction("1"), patch.object(
            self.forward, "select_bonus_candidates", return_value=plans
        ), patch.object(
            self.forward, "_copy_bonus_host", side_effect=lambda tensor, _device: tensor
        ), patch.object(
            self.forward,
            "_bonus_long_tensor",
            side_effect=lambda values, _device: self.torch.tensor(
                list(values), dtype=self.torch.long
            ),
        ), self._batch_runtime(host) as (_alloc, _assign, launched, output):
            self.forward.maybe_attach_bonus_guesses_many(host, jobs)
        self.assertEqual(launched.call_count, 1)
        self.assertEqual(
            [tuple(row.shape) for row in output["tokens"]], [(9,), (9,), (9,)]
        )
        host.run_batch.assert_called_once()
        self.assertFalse(host.cur_batch.spec_info.bonus_eager)
        counts = get_sr_round_metrics(host, "Draft").counts
        self.assertEqual(counts["opt_bonus_graph"], 1)
        self.assertEqual(counts["opt_bonus_forwards"], 1)
        self.assertEqual(counts["opt_bonus_groups_split"], 0)
        self.assertNotIn("opt_bonus_eager", counts)

    def test_bonus_many_k16_k8_and_k64_use_17_9_and_split33_not_layer_width(self):
        for count, k, expected, graphs_enabled in (
            (1, 16, [17], True),
            (4, 8, [9], True),
            (4, 64, [33, 33], True),
            (4, 64, [65], False),
        ):
            with self.subTest(count=count, k=k, graphs=graphs_enabled):
                host, jobs, _pool, _freed = self._batch_fixture(count)
                host.req_to_token_pool.device = "cuda"
                host._clear_round_plan = SimpleNamespace(width=8 if count == 1 else 4)
                graph = SimpleNamespace(
                    capture_bs=[1, 2, 4],
                    graphs=(
                        {
                            f"r{g}_{count}": object()
                            for g in (3, 5, 9, 17, 33) + ((65,) if count == 1 else ())
                        }
                        if graphs_enabled
                        else {}
                    ),
                    _make_graph_key=lambda b, s, w, extra=None: f"r{w}_{b}",
                )
                host.model_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(graph_runner=graph)
                )
                plans = [self._candidate(i, i) for i in range(k + 1)]
                with _bonus_prediction("1"), patch.object(
                    self.forward, "select_bonus_candidates", return_value=plans
                ), patch.object(
                    self.forward, "_run_bonus_group", return_value=True
                ) as launch:
                    self.forward.maybe_attach_bonus_guesses_many(host, jobs)
                self.assertEqual([c.args[2] for c in launch.call_args_list], expected)
                from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
                    get_sr_round_metrics,
                )

                counts = get_sr_round_metrics(host, "Draft").counts
                self.assertEqual(counts["opt_bonus_rounds"], count)
                self.assertEqual(
                    counts["opt_bonus_groups_split"], count if len(expected) > 1 else 0
                )
                for job in jobs:
                    actual = [
                        p.token
                        for c in launch.call_args_list
                        for entry_job, chunk in c.args[1]
                        if entry_job is job
                        for p in chunk
                        if p.keep
                    ]
                    self.assertEqual(actual, list(range(k + 1)))
                self.assertTrue(all(not job.runner.bonus_ids for job in jobs))

    def test_bonus_many_sorts_by_rank_without_truncation(self):
        host, jobs, _pool, _freed = self._batch_fixture()
        plans = [self._candidate(i, rank) for i, rank in enumerate((4, 1, 0, 3, 2))]
        with _bonus_prediction("1"), patch.object(
            self.forward, "select_bonus_candidates", return_value=plans
        ), patch.object(
            self.forward, "_bonus_width", return_value=(3, True)
        ), patch.object(
            self.forward, "_run_bonus_group", return_value=True
        ) as launch:
            self.forward.maybe_attach_bonus_guesses_many(host, jobs)
        self.assertEqual(launch.call_count, 2)
        groups = [
            [[p.token for p in chunk if p.keep] for _, chunk in c.args[1]]
            for c in launch.call_args_list
        ]
        self.assertEqual(groups, [[[2, 1, 4]] * 2, [[3, 0]] * 2])
        self.assertTrue(all(not job.runner.bonus_ids for job in jobs))

    def test_bonus_many_filters_incomplete_and_groups_single_lookahead(self):
        for mode in (
            "off",
            "single",
            "lookahead",
            "incomplete",
            "finished",
            "page",
            "no_graph",
        ):
            with self.subTest(mode=mode):
                host, jobs, _pool, _freed = self._batch_fixture()
                if mode == "single":
                    jobs = jobs[:1]
                elif mode == "lookahead":
                    jobs[0].runner._lookahead_satisfied = True
                elif mode == "incomplete":
                    for job in jobs:
                        job.runner.cached_len -= 2
                elif mode == "finished":
                    host._sr_is_finished = lambda _req: True
                elif mode == "page":
                    host.tree_cache.page_size = 128
                with _bonus_prediction("0" if mode == "off" else "1"), patch.object(
                    self.forward,
                    "select_bonus_candidates",
                    return_value=[self._candidate()],
                ), patch.object(
                    self.forward, "_bonus_width", return_value=(1, mode != "no_graph")
                ), patch.object(
                    self.forward, "_run_bonus_group", return_value=True
                ) as launch:
                    self.forward.maybe_attach_bonus_guesses_many(host, jobs)
                if mode in {"single", "lookahead", "no_graph"}:
                    launch.assert_called_once()
                    self.assertEqual(len(launch.call_args.args[1]), len(jobs))
                else:
                    launch.assert_not_called()
                self.assertTrue(all(not job.runner.bonus_ids for job in jobs))

    def test_bonus_many_replans_when_requests_finish_and_appends_every_candidate(self):
        host, jobs, _pool, _freed = self._batch_fixture()
        plans = [[self._candidate(i, i) for i in range(n)] for n in (2, 7)]
        groups = []

        def launch(_host, entries, width, *_args, **_kwargs):
            groups.append((width, [job.req.rid for job, _ in entries]))
            for job, chunk in entries:
                old = list(getattr(job.req, "opt_bonus_guesses", []) or [])
                job.req.opt_bonus_guesses = old + [p.token for p in chunk if p.keep]
            return True

        def width(_host, bs, need):
            return (3, True) if bs == 2 else (need, False)

        with _bonus_prediction("1"), patch.object(
            self.forward, "select_bonus_candidates", side_effect=plans
        ), patch.object(
            self.forward, "_bonus_width", side_effect=width
        ) as choose, patch.object(
            self.forward, "_run_bonus_group", side_effect=launch
        ):
            self.forward.maybe_attach_bonus_guesses_many(host, jobs)
        self.assertEqual(groups, [(3, ["0", "1"]), (4, ["1"])])
        self.assertEqual([c.args[1:] for c in choose.call_args_list], [(2, 7), (1, 4)])
        self.assertEqual(jobs[0].req.opt_bonus_guesses, [0, 1])
        self.assertEqual(jobs[1].req.opt_bonus_guesses, list(range(7)))

    def test_bonus_many_skip_stops_without_retry_or_truncation(self):
        host, jobs, _pool, _freed = self._batch_fixture()
        with _bonus_prediction("1"), patch.object(
            self.forward,
            "select_bonus_candidates",
            return_value=[self._candidate(i, i) for i in range(7)],
        ), patch.object(
            self.forward, "_bonus_width", return_value=(3, True)
        ), patch.object(
            self.forward, "_run_bonus_group", return_value=False
        ) as launch:
            self.forward.maybe_attach_bonus_guesses_many(host, jobs)
        launch.assert_called_once()
        self.assertTrue(all(not job.runner.bonus_ids for job in jobs))

    def test_bonus_group_success_appends_without_releasing_previous_guesses(self):
        host, jobs, pool, freed = self._batch_fixture()
        allocations = iter((self.torch.arange(300, 308), self.torch.arange(400, 408)))
        host.token_to_kv_pool_allocator.alloc.side_effect = lambda _n: next(allocations)
        entries = [
            (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
            for job in jobs
        ]
        with self._batch_runtime(host):
            self.assertTrue(self.forward._run_bonus_group(host, entries, 4))
            self.assertTrue(self.forward._run_bonus_group(host, entries, 4))
        self.assertEqual(
            [[g.slot for g in job.req.opt_bonus_guesses] for job in jobs],
            [[300, 400], [304, 404]],
        )
        self.assertCountEqual(
            freed, [301, 302, 303, 305, 306, 307, 401, 402, 403, 405, 406, 407]
        )
        self.assertTrue((pool == -1).all())
        for job in jobs:
            self.lease.release_opt_bonus_guesses(host, job.req)
        self.assertCountEqual(freed, [*range(300, 308), *range(400, 408)])

    def test_later_group_failure_keeps_previous_guesses_and_releases_only_new_slots(
        self,
    ):
        host, jobs, pool, freed = self._batch_fixture()
        allocations = iter((self.torch.arange(100, 108), self.torch.arange(200, 208)))
        host.token_to_kv_pool_allocator.alloc.side_effect = lambda _n: next(allocations)
        entries = [
            (job, self.forward.bonus_verify_chunks([self._candidate()], 4)[0])
            for job in jobs
        ]
        with self._batch_runtime(host):
            self.assertTrue(self.forward._run_bonus_group(host, entries, 4))
        kept = [list(job.req.opt_bonus_guesses) for job in jobs]
        with self._batch_runtime(host, fail="forward"):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                self.forward._run_bonus_group(host, entries, 4)
        self.assertEqual([job.req.opt_bonus_guesses for job in jobs], kept)
        self.assertCountEqual(freed, [101, 102, 103, 105, 106, 107, *range(200, 208)])
        self.assertTrue((pool == -1).all())
        for job in jobs:
            self.lease.release_opt_bonus_guesses(host, job.req)
        self.assertCountEqual(freed, [*range(100, 108), *range(200, 208)])

    def test_bonus_padding_repeats_safe_token_position_chain_without_keeping_slots(
        self,
    ):
        real = self._candidate(31, 7, 0, (3, 5))
        chunks = self.forward.bonus_verify_chunks([real], 3)
        self.assertEqual(len(chunks), 1)
        self.assertIs(chunks[0][0], real)
        for pad in chunks[0][1:]:
            self.assertEqual(pad.parent, real.parent)
            self.assertFalse(pad.keep)
            self.assertEqual((pad.token, pad.position, pad.chain), (31, 3, (3, 5)))
        self.assertEqual(self.forward.bonus_verify_chunks([], 3), [])
        with self.assertRaises(ValueError):
            self.forward.bonus_verify_chunks([real], 0)

    def test_verify_padding_tail_helper_rejects_interior_and_malformed_rows(self):
        strip = self.lease.strip_verify_padding
        real = ([20, 21], [-1, 0], [0, 0])
        padded = ([20, 21, 777, 888], [-1, 0, -2, -2], [0, 0, -1, -1])
        self.assertEqual(strip(*padded), real)
        self.assertEqual(strip(*real), real)
        self.assertEqual(padded[1], [-1, 0, -2, -2])
        for window in (
            ([], [], []),
            ([9], [-2], [-1]),
            ([20, 9, 21], [-1, -2, 0], [0, -1, 0]),
            ([20], [-1, -2], [0]),
            (None, [-1], [0]),
            ([20], [object()], [0]),
        ):
            with self.subTest(window=window):
                self.assertIsNone(strip(*window))

    def test_finish_eight_real_nodes_plus_eight_padding_keeps_full_lease_span(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ops import (
            ClearTreeState,
            finish,
            seed_from_topk,
        )

        host, jobs, pool, _freed = self._batch_fixture(1)
        job = jobs[0]
        state = ClearTreeState.create(
            self.config.ClearTreeConfig(width=8, tau=-1.0, max_depth=4)
        )
        seed_from_topk(state, self.torch.ones(8) / 8, self.torch.arange(20, 28))
        verify = finish(state, keep=16)
        window = (verify.tokens.tolist(), verify.parents.tolist(), verify.cols.tolist())
        self.assertEqual(window[1], [-1] * 8 + [-2] * 8)
        job.runner.layer_slots = [self.torch.arange(100, 108)]
        job.runner.cached_len = job.req.kv_allocated_len = 11
        job.runner.bonus_ids = [
            self.torch.tensor([*range(20, 28), 99]),
            self.torch.arange(200, 272).reshape(8, 9),
        ]
        plans = self.forward.select_bonus_candidates(state, window, job.runner)
        self.assertEqual(len(plans), 9)
        self.assertEqual({p.parent for p in plans}, set(range(-1, 8)))
        pool[0, 3:11] = self.torch.arange(100, 108)
        self.assertTrue(
            self.lease.publish_clear_tree_lease(host, job.req, job.runner, 3, window)
        )
        lease = job.req.clear_tree_lease
        self.assertEqual(lease.tokens, tuple(range(20, 28)))
        self.assertEqual(lease.layer_slots, (tuple(range(100, 108)),))
        self.assertEqual(job.runner.cached_len, 11)
        self.assertEqual(job.req.kv_allocated_len, 3)
        self.assertTrue((pool[0, 3:11] == -1).all())
        self.assertEqual(window[1], [-1] * 8 + [-2] * 8)

    def test_padded_window_candidate_selection_publish_and_bonus_accept_close_loop(
        self,
    ):
        host, jobs, pool, freed = self._batch_fixture(1)
        job = jobs[0]
        job.window = ([20, 21, 777, 888], [-1, 0, -2, -2], [0, 0, -1, -1])
        job.runner.bonus_ids = [
            self.torch.tensor([20, 8, 9]),
            self.torch.tensor([[21, 30, 31], [22, 32, 33]]),
            self.torch.tensor([[40, 41, 42], [43, 44, 45]]),
        ]
        plans = self.forward.select_bonus_candidates(job.state, job.window, job.runner)
        self.assertEqual(
            [(p.parent, p.token) for p in plans], [(-1, 8), (0, 30), (1, 40)]
        )
        self.assertCountEqual([p.end_rank for p in plans], [0, 1, 2])
        self.assertEqual([p.chain for p in plans], [(), (3,), (5, 3)])
        entries = [(job, self.forward.bonus_verify_chunks(plans, 4)[0])]
        host.token_to_kv_pool_allocator.alloc.side_effect = lambda n: self.torch.arange(
            300, 300 + n
        )
        with self._batch_runtime(host), patch.object(
            self.forward, "_bind_bonus_cascade"
        ):
            self.assertTrue(
                self.forward._run_bonus_group(
                    host, entries, 4, self.forward._BonusBatch()
                )
            )
        selected = next(g for g in job.req.opt_bonus_guesses if g.parent == 1)
        seed = selected.logits.clone()
        self.assertTrue(
            self.lease.publish_clear_tree_lease(
                host, job.req, job.runner, 3, job.window
            )
        )
        lease = job.req.clear_tree_lease
        self.assertEqual(
            (lease.tokens, lease.parents, lease.cols), ((20, 21), (-1, 0), (0, 0))
        )
        self.assertEqual(lease.depths, (0, 1))
        job.req.output_ids = [20, 21, 40]
        job.req.sr_align_result = SimpleNamespace(kind="append_n", old_local_len=3)
        self.lease.consume_clear_tree_lease(host, job.req)
        self.assertEqual(pool[0, 3:6].tolist(), [100, 200, selected.slot])
        self.assertEqual(job.req.kv_committed_len, 6)
        self.assertTrue(
            self.torch.equal(self.forward.take_cached_tail_logits(job.req, 6), seed)
        )
        self.assertIsNone(job.req.opt_bonus_guesses)
        self.assertCountEqual(freed, [303, 300, 301, 101, 201])

    def test_bonus_templates_are_cached_by_width_and_invalidated_by_pool(self):
        host, _pool, _freed = self._host()
        req = self._req()
        host._opt_la_batches = {req.rid: {"pool_idx": req.req_pool_idx}}
        first, second, delta = object(), object(), object()
        self.forward._store_bonus_admit(host, req, 9, first, delta)
        self.forward._store_bonus_admit(host, req, 17, second, None)
        self.assertEqual(self.forward._load_bonus_admit(host, req, 9), (first, delta))
        self.assertEqual(self.forward._load_bonus_admit(host, req, 17), (second, None))
        self.assertIsNone(self.forward._load_bonus_admit(host, req, 33))
        self.forward._store_bonus_admit(host, req, 9, None, None)
        self.assertEqual(self.forward._load_bonus_admit(host, req, 9), (first, delta))
        req.req_pool_idx += 1
        self.assertIsNone(self.forward._load_bonus_admit(host, req, 9))
        self.forward._store_bonus_admit(host, req, 9, second, None)
        self.assertEqual(
            host._opt_la_batches[req.rid]["bonus_templates"][9], (first, delta)
        )
        host._opt_la_batches[req.rid] = {"pool_idx": req.req_pool_idx}
        self.assertIsNone(self.forward._load_bonus_admit(host, req, 17))

    def test_single_cascade_admission_is_once_per_width_and_reuses_cached_template(
        self,
    ):
        host, jobs, _pool, _freed = self._batch_fixture(1)
        req = jobs[0].req
        host._opt_la_batches = {req.rid: {"pool_idx": req.req_pool_idx}}
        template, delta = object(), object()
        self.forward._store_bonus_admit(host, req, 9, template, delta)
        entries = [(jobs[0], [])]
        executor = self.forward._BonusSingle()
        with patch.object(
            self.forward,
            "_fill_bonus_schedule_batch",
            return_value=SimpleNamespace(spec_info=SimpleNamespace(is_bonus=True)),
        ), patch.object(
            self.forward, "_lookahead_forward_template", return_value=None
        ) as admit, patch.object(
            self.forward,
            "_bonus_template_forward",
            return_value=(self.torch.zeros(1, 9, 3), "graph"),
        ) as replay, patch.object(
            self.forward, "_BonusBatch"
        ) as batch:
            executor(host, entries, 9, None, None, None, None, [7])
            executor(host, entries, 9, None, None, None, None, [7])
            admit.assert_not_called()
            self.assertEqual(replay.call_count, 2)
            self.assertIs(replay.call_args.args[2], template)
            self.assertIs(replay.call_args.args[3], delta)
            batch.assert_not_called()
            executor(host, entries, 17, None, None, None, None, [7])
            executor(host, entries, 17, None, None, None, None, [7])
            admit.assert_called_once()
            self.assertEqual(batch.return_value.call_count, 2)
            self.assertEqual(replay.call_count, 2)

    def test_single_real_template_forward_alternates_width_without_second_fallback(
        self,
    ):
        torch = self.torch
        host, jobs, _pool, _freed = self._batch_fixture(1)
        req = jobs[0].req
        host._opt_la_batches = {req.rid: {"pool_idx": req.req_pool_idx}}
        batch = SimpleNamespace(
            seq_lens=torch.zeros(1, dtype=torch.long),
            orig_seq_lens=torch.zeros(1, dtype=torch.long),
        )
        forwarded = []

        def admit(_host, schedule):
            return SimpleNamespace(width=schedule.spec_info.draft_token_num)

        def refresh(template, schedule, _delta):
            self.assertEqual(template.width, schedule.spec_info.draft_token_num)
            template.spec_info = schedule.spec_info
            return template

        def forward(template):
            forwarded.append(template)
            return SimpleNamespace(
                can_run_graph=False,
                logits_output=SimpleNamespace(
                    next_token_logits=torch.zeros(template.width, 3)
                ),
            )

        host.model_worker = SimpleNamespace(
            model_runner=SimpleNamespace(forward=Mock(side_effect=forward))
        )
        host.run_batch = Mock()
        executor = self.forward._BonusSingle()
        with patch.object(
            self.forward, "_lookahead_batch", return_value=batch
        ), patch.object(self.forward, "_bind_bonus_cascade"), patch.object(
            self.forward, "_bonus_width", side_effect=lambda _h, _bs, g: (g, False)
        ), patch.object(
            self.forward, "_lookahead_forward_template", side_effect=admit
        ) as admission, patch.object(
            self.forward, "_mrope_delta_from_template", return_value=None
        ), patch.object(
            self.forward, "_refresh_lookahead_forward", side_effect=refresh
        ), patch.object(
            self.forward, "_BonusBatch"
        ) as fallback:
            for width in (9, 17, 9, 17):
                logits, path = executor(
                    host,
                    [(jobs[0], [])],
                    width,
                    torch.zeros(1, width),
                    torch.zeros(width),
                    torch.ones(width * (7 + width)),
                    torch.arange(width),
                    [7],
                )
                self.assertEqual(len(logits), 1)
                self.assertEqual((tuple(logits[0].shape), path), ((width, 3), "eager"))
                self.assertTrue(batch.spec_info.bonus_eager)
                self.assertTrue(batch.spec_info.is_bonus)
            self.assertEqual(admission.call_count, 2)
            self.assertIs(forwarded[0], forwarded[2])
            self.assertIs(forwarded[1], forwarded[3])
            self.assertIsNot(forwarded[0], forwarded[1])
            # A new per-round executor still uses the host's G-specific cache.
            fresh = self.forward._BonusSingle()
            fresh(
                host,
                [(jobs[0], [])],
                9,
                torch.zeros(1, 9),
                torch.zeros(9),
                torch.ones(9 * 16),
                torch.arange(9),
                [7],
            )
            self.assertEqual(admission.call_count, 2)
            host.model_worker.model_runner.forward.side_effect = RuntimeError(
                "submitted forward failed"
            )
            with self.assertRaisesRegex(RuntimeError, "submitted forward failed"):
                fresh(
                    host,
                    [(jobs[0], [])],
                    9,
                    torch.zeros(1, 9),
                    torch.zeros(9),
                    torch.ones(9 * 16),
                    torch.arange(9),
                    [7],
                )
            fallback.assert_not_called()
            host.run_batch.assert_not_called()
        self.assertEqual(host.model_worker.model_runner.forward.call_count, 6)

    def test_batch_gather_graph_rejection_sets_eager_and_blocks_downstream_admission(
        self,
    ):
        for gather in (None, "require_mlp_tp_gather", "require_attn_tp_gather"):
            with self.subTest(gather=gather):
                host, jobs, _pool, _freed = self._batch_fixture()
                host.req_to_token_pool.device = "cuda"
                graph = SimpleNamespace(
                    capture_bs=[1, 2, 4],
                    graphs={"r9_2": object()},
                    _make_graph_key=lambda b, s, w, extra=None: f"r{w}_{b}",
                )
                if gather is not None:
                    setattr(graph, gather, True)
                host.model_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(graph_runner=graph)
                )
                with self._batch_runtime(host):
                    self.forward._BonusBatch()(
                        host,
                        [(job, []) for job in jobs],
                        9,
                        self.torch.zeros(2, 9),
                        self.torch.zeros(18),
                        self.torch.ones(288),
                        self.torch.arange(18),
                        [7, 8],
                    )
                self.assertEqual(
                    host.cur_batch.spec_info.bonus_eager, gather is not None
                )
                spec = self.forward.ClearLayerSpec(
                    custom_mask=None,
                    positions=None,
                    draft_token_num=9,
                    num_tokens_per_req=9,
                    is_bonus=True,
                    bonus_eager=host.cur_batch.spec_info.bonus_eager,
                )
                self.assertEqual(
                    self.forward.opt_layer_verify_graph_matches(spec, 9), gather is None
                )
                host.run_batch.assert_called_once()

    def test_previous_guess_free_failure_quarantines_without_new_forward_or_retry(self):
        host, jobs, _pool, freed = self._batch_fixture()
        old = [
            self.lease.OptBonusGuess(
                parent=-1, token=8, slot=300, logits=self.torch.zeros(3)
            )
        ]
        jobs[0].req.opt_bonus_guesses = old
        host._sr_clear_stamps_after_poison = Mock()
        host.token_to_kv_pool_allocator.free = Mock(
            side_effect=RuntimeError("previous free uncertain")
        )
        with _bonus_prediction("1"), patch.object(
            self.forward, "select_bonus_candidates", return_value=[self._candidate()]
        ), patch.object(self.forward, "_run_bonus_group") as launch:
            with self.assertRaisesRegex(RuntimeError, "previous free uncertain"):
                self.forward.maybe_attach_bonus_guesses_many(host, jobs)
        launch.assert_not_called()
        self.assertTrue(host._sr_device_poisoned)
        host._sr_clear_stamps_after_poison.assert_called_once()
        self.assertIsNone(jobs[0].req.opt_bonus_guesses)
        record = host._sr_kv_quarantine.records[0]
        self.assertIs(record.owner.previous_guesses, old)
        self.assertTrue(record.owner.release_unknown)
        self.assertIsNotNone(record.release_error)
        self.assertEqual(
            host._sr_kv_quarantine.reclaim(host.token_to_kv_pool_allocator), 0
        )
        host.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(freed, [])
        self.assertTrue(all(not job.runner.bonus_ids for job in jobs))

    def test_lease_publish_failed_count_only_records_applicable_page1_attempts(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        for mode in (
            "false",
            "exception",
            "success",
            "finished",
            "page128",
            "not_expanded",
            "poisoned",
        ):
            with self.subTest(mode=mode):
                host, _pool, _freed = self._host(finished=mode == "finished")
                job = self._job(host, complete=True)
                if mode == "page128":
                    host.tree_cache.page_size = 128
                host._sr_device_poisoned = mode == "poisoned"
                with patch.object(
                    self.lease,
                    "publish_clear_tree_lease",
                    return_value=mode == "success",
                    side_effect=(
                        RuntimeError("publish failed") if mode == "exception" else None
                    ),
                ) as publish:
                    self.forward._publish_or_rollback(
                        host, job.req, job.runner, 3, job.window, mode != "not_expanded"
                    )
                expected = int(mode in {"false", "exception"})
                self.assertEqual(
                    get_sr_round_metrics(host, "Draft").counts[
                        "opt_lease_publish_failed"
                    ],
                    expected,
                )
                self.assertEqual(
                    publish.call_count,
                    int(mode not in {"finished", "not_expanded", "poisoned"}),
                )
                self.assertEqual(
                    host._clear_rollback.call_count,
                    int(mode not in {"success", "poisoned"}),
                )

    def test_bonus_group_default_executor_selects_single_cascade_or_batch(self):
        from types import ModuleType

        attention = ModuleType(
            "sglang.srt.speculative.clear_tree_remote.clear_tree_attention"
        )
        for count, cascade in ((1, True), (1, False), (2, True)):
            with self.subTest(count=count, cascade=cascade):
                host, jobs, _pool, _freed = self._batch_fixture(count)
                entries = [
                    (job, self.forward.bonus_verify_chunks([self._candidate()], 3)[0])
                    for job in jobs
                ]
                attention.cascade_enabled = Mock(return_value=bool(cascade))
                logits = self.torch.zeros(count, 3, 4)
                single, batch = Mock(return_value=(logits, "graph")), Mock(
                    return_value=(logits, "eager")
                )
                with self._batch_runtime(host), patch.dict(
                    "sys.modules", {attention.__name__: attention}
                ), patch.object(
                    self.forward, "_BonusSingle", return_value=single
                ), patch.object(
                    self.forward, "_BonusBatch", return_value=batch
                ):
                    self.assertTrue(self.forward._run_bonus_group(host, entries, 3))
                selected, unused = (
                    (single, batch) if count == 1 and cascade else (batch, single)
                )
                selected.assert_called_once()
                unused.assert_not_called()
                host.run_batch.assert_not_called()

    def test_deferred_flush_batches_before_publishing(self):
        host, jobs, _pool, _freed = self._batch_fixture()
        events = []

        def fitting(_host, _runners, _steps, **_kwargs):
            events.append("layer")
            return [], 1

        def launch(_host, _entries, _width, *_args, **_kwargs):
            events.append("bonus")
            return True

        def publish(*_args):
            self.assertTrue(all(not j.runner.bonus_ids for j in jobs))
            events.append("publish")

        with _bonus_prediction("1"), patch.object(
            self.forward, "_forward_verify_fitting", side_effect=fitting
        ), patch.object(
            self.forward, "select_bonus_candidates", return_value=[self._candidate()]
        ), patch.object(
            self.forward, "_bonus_width", return_value=(4, False)
        ), patch.object(
            self.forward, "_run_bonus_group", side_effect=launch
        ), patch.object(
            self.forward, "_publish_or_rollback", side_effect=publish
        ):
            self.forward.forward_deferred_final_layers(host, jobs)
        self.assertEqual(events, ["layer", "bonus", "publish", "publish"])

    def test_deferred_final_layer_skips_a_full_row(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        host, _pool, _freed = self._host()
        fits = self._job(host)
        full = self._job(host)
        full.req.rid = "full"
        # 16-column row: [15, 17) does not fit, [5, 7) does.
        full.runner.cached_len = 15
        groups = []

        def fitting(_host, runners, _steps, **_kwargs):
            groups.append(list(runners))
            return [], 1

        with _bonus_prediction("0"), patch.object(
            self.forward, "_forward_verify_fitting", side_effect=fitting
        ), patch.object(self.forward, "_publish_or_rollback") as publish:
            self.forward.forward_deferred_final_layers(host, [fits, full])
        self.assertEqual(groups, [[fits.runner]])
        self.assertEqual(publish.call_count, 2)
        self.assertEqual(
            get_sr_round_metrics(host, "Draft").counts["opt_row_final_skipped"], 1
        )

    def test_bonus_prediction_flag_defaults_on_and_accepts_explicit_values(self):
        for value, expected in (
            (None, True),
            ("0", False),
            ("", False),
            ("false", False),
            ("unexpected", False),
            ("1", True),
            ("true", True),
            (" YES ", True),
            ("y", True),
        ):
            with self.subTest(value=value), _bonus_prediction(value):
                self.assertIs(self.config.bonus_prediction_enabled(), expected)

    def test_bonus_default_does_not_enable_other_diagnostic_flags(self):
        with _bonus_prediction(None), patch.dict(os.environ):
            os.environ.pop("SGLANG_CLEAR_DRAFT_LOOKAHEAD", None)
            os.environ.pop("SGLANG_CLEAR_PROBE_LAYER_WAIT", None)
            self.assertTrue(self.config.bonus_prediction_enabled())
            self.assertFalse(self.config.opt_draft_lookahead_enabled())
            self.assertFalse(self.config.opt_probe_layer_wait_enabled())

    def test_disabled_attach_drops_ids_without_selection_or_forward(self):
        for value in ("0", ""):
            with self.subTest(value=value), _bonus_prediction(value):
                host, _pool, _freed = self._host()
                job = self._job(host)
                with patch.object(
                    self.forward, "select_bonus_candidates"
                ) as select, patch.object(self.forward, "_run_bonus_group") as predict:
                    self.forward.maybe_attach_bonus_guesses(host, job)
                select.assert_not_called()
                predict.assert_not_called()
                self.assertEqual(job.runner.bonus_ids, [])
                self.assertIsNone(getattr(job.req, "opt_bonus_guesses", None))

    def test_disabled_append_does_not_run_dedicated_topk(self):
        torch = self.torch
        for value, expected_calls in ((None, 1), ("0", 0), ("1", 1)):
            with self.subTest(value=value), _bonus_prediction(value):
                host, _pool, _freed = self._host()
                runner = SimpleNamespace(scheduler=host, bonus_ids=[])
                with patch.object(torch, "topk", wraps=torch.topk) as topk:
                    self.forward._append_layer_bonus_ids(
                        [runner], [torch.tensor([[0.1, 0.9, 0.3, 0.2]])]
                    )
                self.assertEqual(topk.call_count, expected_calls)
                self.assertEqual(len(runner.bonus_ids), expected_calls)
                if expected_calls:
                    self.assertEqual(runner.bonus_ids[0].tolist(), [[1, 2, 3]])

    def test_deferred_final_layer_publishes_lease_and_leaves_only_real_bonus(self):
        torch = self.torch
        for value in ("0", ""):
            with self.subTest(value=value), _bonus_prediction(value):
                host, pool, freed = self._host()
                job = self._job(host)

                def fitting(_host, runners, steps, *, consume):
                    runner = runners[0]
                    self.assertEqual(steps[0].positions.tolist(), [2, 2])
                    runner.layer_slots.append(torch.tensor([200, 201]))
                    runner.cached_len += 2
                    runner.req.kv_allocated_len = runner.cached_len
                    consume(runners, [torch.zeros(2, 4)])
                    return [], 1

                with patch.object(
                    self.forward, "_forward_verify_fitting", side_effect=fitting
                ) as fit, patch.object(
                    self.forward, "_run_bonus_group"
                ) as predict, patch.object(
                    self.forward, "_host_bonus_ids"
                ) as topk:
                    self.forward.forward_deferred_final_layers(host, [job])
                fit.assert_called_once()
                predict.assert_not_called()
                topk.assert_not_called()
                self.assertEqual(job.runner.bonus_ids, [])
                self.assertEqual(
                    job.req.clear_tree_lease.layer_slots, ((100, 101), (200, 201))
                )
                self.assertEqual(job.req.kv_allocated_len, 3)
                self.assertEqual(pool[0, 3:7].tolist(), [-1] * 4)
                self.assertIsNone(host.last_batch)
                self.assertIsNone(host.cur_batch)
                host._sr_pause_req.assert_called_once_with(job.req)
                job.req.output_ids = [20, 21, 99]
                job.req.sr_align_result = SimpleNamespace(
                    kind="append_n", old_local_len=3
                )
                self.lease.consume_clear_tree_lease(host, job.req)
                self.assertEqual(pool[0, 3:5].tolist(), [100, 200])
                self.assertEqual(job.req.kv_committed_len, 5)
                self.assertEqual(
                    len(job.req.origin_input_ids)
                    + len(job.req.output_ids)
                    - job.req.kv_committed_len,
                    1,
                )
                self.assertCountEqual(freed, [101, 201])

    def test_deferred_final_layers_group_by_depth(self):
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        for depths, expected in (((2, 2), [["a", "b"]]), ((1, 2), [["a"], ["b"]])):
            with self.subTest(depths=depths), _bonus_prediction("0"):
                host, _pool, _freed = self._host()
                jobs = [self._job(host), self._job(host)]
                for job, rid, depth in zip(jobs, ("a", "b"), depths):
                    job.req.rid = rid
                    job.state.depth = depth
                groups = []

                def fitting(_host, runners, _steps, **_kwargs):
                    groups.append([runner.req.rid for runner in runners])
                    return [], 1

                with patch.object(
                    self.forward, "_forward_verify_fitting", side_effect=fitting
                ), patch.object(self.forward, "_publish_or_rollback"):
                    self.forward.forward_deferred_final_layers(host, jobs)
                self.assertEqual(groups, expected)
                self.assertEqual(
                    get_sr_round_metrics(host, "Draft").counts[
                        "opt_layer_forwards_deferred"
                    ],
                    len(expected),
                )

    def test_deferred_failure_drops_partial_layer_and_finished_releases_tree(self):
        torch = self.torch
        for finished in (False, True):
            with self.subTest(finished=finished), _bonus_prediction("0"):
                host, pool, freed = self._host(finished=finished)
                job = self._job(host)
                pool[0, 3:5] = torch.tensor([100, 101])

                def fail(_host, runners, _steps, **_kwargs):
                    runner = runners[0]
                    runner.layer_slots.append(torch.tensor([200, 201]))
                    runner.req.kv_allocated_len = 7
                    pool[0, 5:7] = torch.tensor([200, 201])
                    raise RuntimeError("last layer failed")

                with patch.object(
                    self.forward, "_forward_verify_fitting", side_effect=fail
                ) as fit:
                    self.forward.forward_deferred_final_layers(host, [job])
                self.assertEqual(fit.call_count, 0 if finished else 1)
                self.assertEqual(job.runner.bonus_ids, [])
                self.assertEqual(pool[0, 5:7].tolist(), [-1, -1])
                if finished:
                    self.assertIsNone(job.req.clear_tree_lease)
                    self.assertCountEqual(freed, [100, 101])
                    self.assertEqual(job.req.kv_allocated_len, 3)
                    host._sr_pause_req.assert_not_called()
                else:
                    self.assertEqual(
                        job.req.clear_tree_lease.layer_slots, ((100, 101),)
                    )
                    self.assertCountEqual(freed, [200, 201])
                    self.assertEqual(job.req.kv_committed_len, 3)

    def test_enabled_prediction_precedes_publish_and_always_clears_ids(self):
        for fail in (False, True):
            with self.subTest(fail=fail), _bonus_prediction("1"):
                host, pool, _freed = self._host()
                job = self._job(host, complete=True)
                job.runner._lookahead_satisfied = True
                job.runner._alloc_layer_slots = Mock()
                pool[0, 3:7] = self.torch.tensor([100, 101, 200, 201])
                events = []
                plans = [self._candidate()]
                publish = self.forward._publish_or_rollback

                def predict(_host, entries, width, *_args, **_kwargs):
                    self.assertIs(entries[0][0], job)
                    self.assertEqual([p for p in entries[0][1] if p.keep], plans)
                    self.assertIsNone(job.req.clear_tree_lease)
                    self.assertEqual(pool[0, 3:7].tolist(), [100, 101, 200, 201])
                    self.assertTrue(job.runner.bonus_ids)
                    events.append("predict")
                    if fail:
                        raise RuntimeError("bonus failed")
                    return True

                def published(*args):
                    self.assertEqual(job.runner.bonus_ids, [])
                    events.append("publish")
                    return publish(*args)

                with patch.object(
                    self.forward, "select_bonus_candidates", return_value=plans
                ), patch.object(
                    self.forward, "_run_bonus_group", side_effect=predict
                ), patch.object(
                    self.forward, "_publish_or_rollback", side_effect=published
                ), patch.object(
                    self.forward, "_forward_verify_fitting"
                ) as fit:
                    self.forward.forward_deferred_final_layers(host, [job])
                self.assertEqual(events, ["predict", "publish"])
                self.assertIsNotNone(job.req.clear_tree_lease)
                fit.assert_not_called()

    def test_enabled_bonus_hit_and_miss_free_unused_guesses(self):
        torch = self.torch
        for hit in (False, True):
            with self.subTest(hit=hit), _bonus_prediction("1"):
                host, pool, freed = self._host()
                req = self._req(allocated=3)
                req.output_ids = [20, 30 if hit else 99]
                req.sr_align_result = SimpleNamespace(kind="append_n", old_local_len=3)
                req.clear_tree_lease = self.lease.ClearTreeKVLease(
                    keep=3,
                    layer_slots=((100, 101),),
                    tokens=(20,),
                    parents=(-1,),
                    cols=(0,),
                    depths=(0,),
                )
                seed = torch.tensor([1.0, 2.0, 3.0])
                req.opt_bonus_guesses = [
                    self.lease.OptBonusGuess(parent=0, token=30, slot=200, logits=seed),
                    self.lease.OptBonusGuess(
                        parent=-1, token=8, slot=201, logits=torch.zeros(3)
                    ),
                ]
                self.lease.consume_clear_tree_lease(host, req)
                self.assertEqual(req.kv_committed_len, 5 if hit else 4)
                self.assertEqual(pool[0, 3].item(), 100)
                self.assertIsNone(req.opt_bonus_guesses)
                self.assertCountEqual(freed, [101, 201] if hit else [101, 200, 201])
                if hit:
                    self.assertEqual(pool[0, 4].item(), 200)
                    self.assertTrue(
                        torch.equal(self.forward.take_cached_tail_logits(req, 5), seed)
                    )
                else:
                    self.assertIsNone(getattr(req, "opt_prefill_tail_logits", None))
                self.lease.release_opt_bonus_guesses(host, req)
                self.assertEqual(len(freed), 2 if hit else 3)

    def test_lookahead_runtime_bonus_buffer_follows_prediction_flag(self):
        torch = self.torch
        for value, enabled in ((None, True), ("0", False), ("1", True)):
            with self.subTest(value=value), _bonus_prediction(value):
                host, _pool, _freed = self._host()
                runner = SimpleNamespace(req=self._req())
                batch = SimpleNamespace(
                    seq_lens=object(),
                    seq_lens_cpu=object(),
                    orig_seq_lens=object(),
                    req_pool_indices=object(),
                )
                with patch.object(
                    self.forward, "_lookahead_batch", return_value=batch
                ), patch.object(
                    self.forward, "_round_width", return_value=2
                ), patch.object(
                    self.forward, "_PinnedLayer"
                ), patch.object(
                    self.forward, "_PinnedBonus"
                ) as bonus, patch.object(
                    torch.cuda, "Event"
                ):
                    runtime = self.forward.prepare_lookahead_runtime(host, runner)
                self.assertIs(runtime[0], batch)
                self.assertEqual(bonus.call_count, int(enabled))
                self.assertIs(runtime[2], bonus.return_value if enabled else None)
                self.assertEqual(runner.bonus_ids, [])

    def test_lookahead_disabled_skips_final_bonus_topk(self):
        torch = self.torch
        # A one-layer tree still launches its final layer, but must not score
        # that layer solely to predict bonus ids when prediction is disabled.
        config = self.config.ClearTreeConfig(width=2, tau=-1.0, max_depth=2)
        for value, enabled in ((None, True), ("0", False), ("1", True)):
            with self.subTest(value=value), _bonus_prediction(value):
                host, _pool, _freed = self._host()
                runner = SimpleNamespace(
                    bonus_ids=[],
                    prefix_len=3,
                    _last_logits=torch.zeros(2, 4),
                    launch_layer=Mock(),
                )
                slot = Mock()
                slot.clone_cpu.return_value = (
                    torch.tensor([0.6, 0.4]),
                    torch.tensor([20, 30]),
                    torch.zeros(2, dtype=torch.long),
                    torch.tensor([[20, 30, 40], [0, 0, 0]]),
                    "seed",
                )
                bonus = Mock() if enabled else None
                with patch.object(
                    self.forward, "_vocab_topk", wraps=self.forward._vocab_topk
                ) as topk:
                    windows, state, layers = self.forward.grow_lookahead(
                        host,
                        runner,
                        config,
                        torch.zeros(4),
                        (object(), (slot, slot), bonus),
                    )
                    # Growth scores only the seed. The final layer waits for
                    # the reply.
                    self.assertEqual(topk.call_count, 1)
                    self.assertIsNone(getattr(runner, "_lookahead_bonus", None))
                    if enabled:
                        bonus.copy.assert_not_called()
                        self.assertIs(runner._lookahead_final.bonus, bonus)
                    else:
                        self.assertIsNone(getattr(runner, "_lookahead_final", None))
                    self.forward._submit_final_bonus([runner])
                    self.assertEqual(topk.call_count, 2 if enabled else 1)
                self.assertEqual(layers, 1)
                self.assertEqual(state.depth, 1)
                self.assertTrue(windows)
                runner.launch_layer.assert_called_once()
                self.assertTrue(runner.lookahead_inflight)
                self.assertEqual(len(runner.bonus_ids), int(enabled))
                self.assertIs(getattr(runner, "_lookahead_bonus", None), bonus)
                if enabled:
                    bonus.copy.assert_called_once()

    def test_lookahead_without_bonus_waits_before_publish_and_never_reforwards(self):
        with _bonus_prediction("0"):
            host, _pool, _freed = self._host()
            job = self._job(host, complete=True)
            runner = job.runner
            runner.lookahead_inflight = True
            runner._lookahead_bonus = None
            runner._lookahead_satisfied = False
            events = []

            def wait():
                self.assertTrue(runner.lookahead_inflight)
                self.assertFalse(runner._lookahead_satisfied)
                self.assertIsNone(job.req.clear_tree_lease)
                events.append("launch_wait")

            runner._lookahead_launch_event = SimpleNamespace(
                synchronize=Mock(side_effect=wait)
            )
            publish = self.forward._publish_or_rollback

            def published(*args):
                self.assertFalse(runner.lookahead_inflight)
                self.assertTrue(runner._lookahead_satisfied)
                events.append("publish")
                return publish(*args)

            with patch.object(
                self.forward, "_forward_verify_fitting"
            ) as fit, patch.object(
                self.forward, "_run_bonus_group"
            ) as predict, patch.object(
                self.forward, "_publish_or_rollback", side_effect=published
            ):
                self.forward.forward_deferred_final_layers(host, [job])
                self.forward._settle_lookahead_job(host, job)
            self.assertEqual(events, ["launch_wait", "publish"])
            runner._lookahead_launch_event.synchronize.assert_called_once()
            fit.assert_not_called()
            predict.assert_not_called()
            self.assertEqual(
                job.req.clear_tree_lease.layer_slots, ((100, 101), (200, 201))
            )
            self.assertEqual(runner.bonus_ids, [])

    def test_lookahead_disabled_omits_candidate_copies_and_bonus_kv_budget(self):
        torch = self.torch
        for value, enabled in ((None, True), ("0", False), ("1", True)):
            with self.subTest(value=value), _bonus_prediction(value):
                host, _pool, _freed = self._host()
                host.server_args.clear_tree_max_depth = 4
                self.assertEqual(
                    self.forward._lookahead_kv_need(host, 1),
                    7 + (65 if enabled else 0),
                )

                def cpu_empty(*args, **kwargs):
                    kwargs.pop("pin_memory", None)
                    return torch.zeros(*args, **kwargs)

                with patch.object(torch, "empty", side_effect=cpu_empty), patch.object(
                    torch.cuda, "Event"
                ):
                    slot = self.forward._PinnedLayer(2)
                self.assertEqual(slot.ids is not None, enabled)
                slot.copy_seed(torch.ones(3), torch.arange(3))
                self.assertEqual(slot.clone_cpu()[3] is not None, enabled)
                slot.copy_expand(
                    torch.ones(2),
                    torch.arange(2),
                    torch.zeros(2, dtype=torch.long),
                    torch.zeros(2, 3, dtype=torch.long),
                )
                self.assertEqual(slot.clone_cpu()[3] is not None, enabled)
                self.assertEqual(slot.event.synchronize.call_count, 2)

    def test_lookahead_budget_reserves_maximum_bonus_and_conservative_split_tail(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        install_candidates(None, None)
        self.addCleanup(install_candidates, None, None)
        for width, expected in ((65, 72), (33, 73), (17, 75), (9, 79)):
            with self.subTest(width=width), _bonus_prediction("1"):
                host, _pool, _freed = self._host()
                host.server_args.clear_tree_max_depth = 4
                host.tree_cache.token_to_kv_pool_allocator = (
                    host.token_to_kv_pool_allocator
                )
                available = Mock(return_value=expected - 1)
                host.token_to_kv_pool_allocator.available_size = available
                with patch.object(
                    self.forward, "_bonus_width", return_value=(width, True)
                ) as choose:
                    self.assertEqual(self.forward._lookahead_kv_need(host, 1), expected)
                    self.assertTrue(self.forward._lookahead_would_evict(host, 1))
                    available.return_value = expected
                    self.assertFalse(self.forward._lookahead_would_evict(host, 1))
                choose.assert_called_with(host, 1, 65)
        with _bonus_prediction("0"), patch.object(
            self.forward, "_bonus_width"
        ) as choose:
            self.assertEqual(self.forward._lookahead_kv_need(host, 1), 7)
        choose.assert_not_called()

    def test_cascade_workspace_capacity_is_static_across_layer_and_bonus_widths(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        self.addCleanup(install_candidates, None, None)
        install_candidates([4, 8], [8, 64])
        allocated = []

        def allocate(device, queries, heads, dim, context, columns):
            workspace = SimpleNamespace(
                device=device,
                max_queries=queries,
                heads=heads,
                dim=dim,
                max_prefix=context,
                max_tree=columns,
            )
            allocated.append(workspace)
            return workspace

        namespace = _source_methods(
            "python/sglang/srt/speculative/clear_tree_remote/clear_tree_attention.py",
            None,
            {"_query_capacities", "tree_limit", "ensure_workspace"},
            {
                "torch": self.torch,
                "_WORKSPACE": None,
                "_Workspace": SimpleNamespace(allocate=allocate),
            },
        )
        backend = SimpleNamespace(
            device="cpu",
            num_draft_tokens=4,
            speculative_num_steps=8,
            num_head=2,
            v_head_dim=16,
            max_context_len=128,
        )
        with _bonus_prediction(None):
            self.assertEqual(namespace["tree_limit"](backend), 7 * 8 + 65)
            first = namespace["ensure_workspace"](backend, 4)
            self.assertEqual((first.max_queries, first.max_tree), (65, 121))
            for width in (8, 9, 17, 33, 65, 4):
                self.assertIs(namespace["ensure_workspace"](backend, width), first)
            self.assertEqual(len(allocated), 1)
        namespace["_WORKSPACE"] = None
        with _bonus_prediction("0"):
            without_bonus = namespace["ensure_workspace"](backend, 4)
            self.assertEqual(
                (without_bonus.max_queries, without_bonus.max_tree), (8, 56)
            )
            backend.speculative_num_steps = 0
            self.assertEqual(namespace["tree_limit"](backend), 8)

    def test_lookahead_failed_wait_requires_completion_before_lease_publish(self):
        for sync_fails in (False, True):
            with self.subTest(sync_fails=sync_fails), _bonus_prediction("0"):
                host, _pool, freed = self._host()
                host.device = "cpu"
                host._sr_clear_stamps_after_poison = Mock()
                job = self._job(host, complete=True)
                runner = job.runner
                runner.lookahead_inflight = True
                runner._lookahead_bonus = None
                runner._lookahead_launch_event = SimpleNamespace(
                    synchronize=Mock(side_effect=RuntimeError("event failed"))
                )
                sync = Mock(
                    side_effect=RuntimeError("sync failed") if sync_fails else None
                )
                with patch.object(
                    self.torch,
                    "get_device_module",
                    return_value=SimpleNamespace(synchronize=sync),
                ), patch.object(self.forward, "_forward_verify_fitting") as fit:
                    self.forward.forward_deferred_final_layers(host, [job])
                sync.assert_called_once()
                fit.assert_not_called()
                self.assertFalse(runner.lookahead_inflight)
                self.assertTrue(runner._lookahead_satisfied)
                self.assertEqual(host._sr_device_poisoned, sync_fails)
                self.assertEqual(
                    bool(getattr(runner, "lookahead_dropped", False)), sync_fails
                )
                self.assertEqual(
                    host._sr_clear_stamps_after_poison.call_count, int(sync_fails)
                )
                if sync_fails:
                    self.assertIsNone(job.req.clear_tree_lease)
                    host._clear_rollback.assert_not_called()
                    self.assertEqual(freed, [])
                else:
                    self.assertIsNotNone(job.req.clear_tree_lease)

    def test_lookahead_bonus_copy_failed_wait_requires_confirmed_completion_before_publish(
        self,
    ):
        for sync_fails in (False, True):
            with self.subTest(sync_fails=sync_fails), _bonus_prediction("1"):
                host, pool, freed = self._host()
                host.device = "cpu"
                host._sr_clear_stamps_after_poison = Mock()
                job = self._job(host, complete=True)
                pool[0, 3:7] = self.torch.tensor([100, 101, 200, 201])
                runner = job.runner
                runner.lookahead_inflight = True
                bonus = self.forward._PinnedBonus.__new__(self.forward._PinnedBonus)
                bonus.ready = True
                bonus.ids = self.torch.tensor([[1, 2, 3], [4, 5, 6]])
                bonus.event = SimpleNamespace(
                    synchronize=Mock(
                        side_effect=RuntimeError("bonus copy event failed")
                    )
                )
                runner._lookahead_bonus = bonus
                sync = Mock(
                    side_effect=(
                        RuntimeError("completion unknown") if sync_fails else None
                    )
                )
                publish = self.lease.publish_clear_tree_lease
                with patch.object(
                    self.torch,
                    "get_device_module",
                    return_value=SimpleNamespace(synchronize=sync),
                ), patch.object(
                    self.forward, "_forward_verify_fitting"
                ) as fit, patch.object(
                    self.forward, "_run_bonus_group"
                ) as launch, patch.object(
                    self.lease, "publish_clear_tree_lease", wraps=publish
                ) as published:
                    self.forward.forward_deferred_final_layers(host, [job])
                    self.forward._settle_lookahead_job(host, job)
                bonus.event.synchronize.assert_called_once()
                sync.assert_called_once()
                fit.assert_not_called()
                launch.assert_not_called()
                self.assertFalse(runner.lookahead_inflight)
                self.assertTrue(runner._lookahead_satisfied)
                self.assertTrue(runner.lookahead_dropped)
                self.assertEqual(host._sr_device_poisoned, sync_fails)
                self.assertEqual(
                    host._sr_clear_stamps_after_poison.call_count, int(sync_fails)
                )
                self.assertEqual(published.call_count, int(not sync_fails))
                self.assertEqual(freed, [])
                host._clear_rollback.assert_not_called()
                if sync_fails:
                    self.assertIsNone(job.req.clear_tree_lease)
                    self.assertEqual(pool[0, 3:7].tolist(), [100, 101, 200, 201])
                else:
                    self.assertEqual(
                        job.req.clear_tree_lease.layer_slots, ((100, 101), (200, 201))
                    )
                    self.assertEqual(pool[0, 3:7].tolist(), [-1] * 4)
                self.assertEqual(runner.bonus_ids, [])

    def test_target_worker_can_keep_live_mask_when_graph_buffer_is_too_small(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_layout as layout
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            TARGET_CAPACITY,
            VERIFY_KS,
        )

        torch = self.torch
        construct = _source_methods(
            "python/sglang/srt/speculative/clear_tree_remote/clear_tree_worker.py",
            "ClearTreeRemoteWorker",
            {"construct_draft_input"},
            dict(
                torch=torch,
                EagleVerifyInput=SimpleNamespace,
                align_draft_row=layout.align_draft_row,
                build_tree_from_parents=layout.build_tree_from_parents,
                clear_opt_no_draft_links=layout.clear_opt_no_draft_links,
                pack_verify_draft_token=layout.pack_verify_draft_token,
            ),
        )["construct_draft_input"]
        _, backend = self._direct_capture_types()
        backend.cuda_graph_custom_mask = torch.zeros(1, dtype=torch.uint8)
        worker = SimpleNamespace(
            server_args=_args(speculative_num_draft_tokens=TARGET_CAPACITY),
            _attn_backend=lambda: backend,
            _verify_mask_position_bufs=Mock(),
            _maybe_update_graph_verify_buffers=Mock(),
            _target_capture_hidden_mode=Mock(),
            _attach_rpd_input=Mock(),
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            batch_size=lambda: 1,
            device="cpu",
            seq_lens_cpu=torch.tensor([8]),
            reqs=[
                SimpleNamespace(
                    output_ids=[1],
                    draft_tokens_and_logits=None,
                )
            ],
            sampling_info=SimpleNamespace(
                penalizer_orchestrator=SimpleNamespace(is_required=False)
            ),
        )
        spec = construct(worker, batch)
        self.assertEqual(spec.draft_token_num, VERIFY_KS[0] + 1)
        self.assertEqual(spec.custom_mask.numel(), spec.draft_token_num * (8 + spec.draft_token_num))
        self.assertEqual(spec.target_verify_attention.standard_query_width, spec.draft_token_num)
        worker._verify_mask_position_bufs.assert_not_called()
        worker._maybe_update_graph_verify_buffers.assert_not_called()

    def test_target_verify_metadata_uses_round_width_and_preserves_real_masks(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_attention import (
            ClearTreeTargetVerifyMetadata,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_layout import (
            build_tree_from_parents,
        )

        torch = self.torch
        kv_index_kernel = {(bs,): Mock() for bs in (3, 4)}
        names = (
            "_verify_query_width",
            "init_forward_metadata",
            "init_forward_metadata_capture_cuda_graph",
            "init_forward_metadata_replay_cuda_graph",
        )
        scope = _source_methods(
            "python/sglang/srt/layers/attention/triton_backend.py",
            "TritonAttnBackend",
            names,
            dict(
                torch=torch,
                ForwardMetadata=lambda _logits, _lse, width, _splits, _kvp, _kvi, qo, mask, maskp, *_a, **_kw: SimpleNamespace(
                    max_extend_len=width,
                    qo_indptr=qo,
                    custom_mask=mask,
                    mask_indptr=maskp,
                ),
                create_flashinfer_kv_indices_triton=kv_index_kernel,
            ),
        )
        backend = type("CpuTritonMetadata", (), {name: scope[name] for name in names})()
        backend.num_draft_tokens = 65
        backend.max_context_len = 73
        backend.device = "cpu"
        backend.sliding_window_size = None
        backend.req_to_token = torch.zeros((4, 138), dtype=torch.int64)
        backend.window_kv_indptr = None
        backend.cuda_graph_kv_indices = torch.zeros(292, dtype=torch.int64)
        backend.kv_indptr = torch.zeros(5, dtype=torch.int32)
        backend.qo_indptr = torch.zeros_like(backend.kv_indptr)
        backend.mask_indptr = torch.zeros_like(backend.kv_indptr)
        backend.cuda_graph_custom_mask = torch.zeros(4 * 65 * 73, dtype=torch.uint8)
        mode = SimpleNamespace(
            is_decode_or_idle=lambda: False, is_target_verify=lambda: True
        )
        capture_seq_lens = torch.ones(4, dtype=torch.int32)
        real_lens = torch.tensor([72, 71, 70], dtype=torch.int32)
        padded_lens = torch.cat((real_lens, capture_seq_lens[:1]))
        pool_ids = torch.arange(4)

        def mask_offsets(width, lens):
            return [0] + (width * (lens + width)).cumsum(0).tolist()

        def eager(lens, spec):
            return backend.init_forward_metadata(
                SimpleNamespace(
                    batch_size=len(lens),
                    forward_mode=mode,
                    spec_info=spec,
                    req_pool_indices=pool_ids[: len(lens)],
                    seq_lens=lens,
                    seq_lens_sum=int(lens.sum()),
                )
            )

        def replay(lens, spec):
            backend.init_forward_metadata_replay_cuda_graph(
                4, pool_ids, lens, int(lens.sum()), None, mode, spec, lens
            )

        graph_ptr = None
        for width in (65, 33, 17, 33):
            with self.subTest(width=width):
                capture = SimpleNamespace(
                    draft_token_num=width,
                    custom_mask=torch.empty(0, dtype=torch.bool),
                    target_verify_attention=ClearTreeTargetVerifyMetadata(width, 0, 260),
                )
                backend.init_forward_metadata_capture_cuda_graph(
                    4, 4 * width, pool_ids, capture_seq_lens, None, mode, capture
                )
                meta = backend.forward_metadata
                self.assertEqual(meta.max_extend_len, width)
                self.assertEqual(meta.qo_indptr.tolist(), [i * width for i in range(5)])
                self.assertEqual(meta.mask_indptr.tolist(), mask_offsets(width, capture_seq_lens))
                self.assertTrue(meta.custom_mask[: int(meta.mask_indptr[-1])].all())
                self.assertFalse(capture.target_verify_attention.ready)
                graph_mask = backend.cuda_graph_custom_mask
                self.assertGreaterEqual(graph_mask.numel(), 260 * (73 + 65))
                if graph_ptr is None:
                    graph_ptr = graph_mask.data_ptr()
                self.assertEqual(graph_mask.data_ptr(), graph_ptr)

                parents = torch.full((3, width - 1), -2, dtype=torch.long)
                parents[:2, 0] = -1
                parents[0, 1] = 0
                real_mask = build_tree_from_parents(parents, real_lens.long()).tree_mask
                size = real_mask.numel()
                spec = SimpleNamespace(
                    draft_token_num=width,
                    custom_mask=real_mask,
                    seq_lens_sum=int(real_lens.sum()),
                    target_verify_attention=ClearTreeTargetVerifyMetadata(width, 3),
                )
                eager(real_lens, spec)
                meta = backend.forward_metadata
                self.assertIs(meta.custom_mask, real_mask)
                self.assertEqual(meta.qo_indptr.tolist(), [i * width for i in range(4)])
                self.assertEqual(meta.mask_indptr.tolist(), mask_offsets(width, real_lens))
                eager(padded_lens, spec)
                meta = backend.forward_metadata
                self.assertEqual(meta.mask_indptr.tolist(), mask_offsets(width, padded_lens))
                torch.testing.assert_close(meta.custom_mask[:size], real_mask)
                self.assertTrue(meta.custom_mask[size:].all())

                for aliases_graph in (False, True):
                    graph_mask.zero_()  # Simulate stale/empty dummy rows from the last replay.
                    if aliases_graph:
                        graph_mask[:size].copy_(real_mask)
                        spec.custom_mask = graph_mask[:size]
                    else:
                        spec.custom_mask = real_mask
                    replay(padded_lens, spec)
                    offsets = mask_offsets(width, padded_lens)
                    self.assertEqual(backend.qo_indptr.tolist(), [i * width for i in range(5)])
                    self.assertEqual(backend.mask_indptr.tolist(), offsets)
                    torch.testing.assert_close(graph_mask[:size].bool(), real_mask)
                    self.assertTrue(graph_mask[size : offsets[-1]].all())
                    self.assertIs(backend.cuda_graph_custom_mask, graph_mask)

        # Capacity mistakes at replay must not silently replace captured storage.
        undersized = torch.empty(1, dtype=torch.uint8)
        backend.cuda_graph_custom_mask = undersized
        with self.assertRaisesRegex(ValueError, "exceeds CUDA graph capacity"):
            replay(capture_seq_lens, capture)
        self.assertIs(backend.cuda_graph_custom_mask, undersized)

        legacy = SimpleNamespace(draft_token_num=33)
        self.assertEqual(backend._verify_query_width(legacy), 65)
        legacy.apply_prefix_custom_mask = True
        legacy.num_tokens_per_req = 17
        self.assertEqual(backend._verify_query_width(legacy), 17)

    def test_capture_mask_capacity_retains_replacements_and_reuses_sufficient_shared_buffer(
        self,
    ):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_graph as graph

        torch = self.torch
        shared = torch.ones(100, dtype=torch.bool)
        runner = SimpleNamespace(
            seq_len_fill_value=5, buffers=SimpleNamespace(custom_mask=shared)
        )
        small = graph._capture_mask(runner, 6, 3)
        self.assertEqual(small.numel(), 48)
        self.assertEqual(small.data_ptr(), shared.data_ptr())
        self.assertFalse(hasattr(runner, "_clear_tree_capture_masks"))
        for bs, width in ((1, 65), (4, 33), (2, 17)):
            required = bs * width * (5 + width)
            replacement = graph._capture_mask(runner, bs * width, width)
            self.assertEqual(replacement.numel(), required)
            self.assertEqual(replacement.dtype, shared.dtype)
            self.assertEqual(replacement.device, shared.device)
            self.assertTrue(replacement.all())
            self.assertIs(runner._clear_tree_capture_masks[required], replacement)
            self.assertIs(graph._capture_mask(runner, bs * width, width), replacement)
        # The production capture hook must pass the grown mask into its spec.
        runner.model_runner = SimpleNamespace(
            server_args=_args(clear_tree_role="draft")
        )
        runner.buffers.positions = torch.arange(132)
        runner.num_tokens_per_bs = 64
        runner._active_capture_extra = 0
        from sglang.srt.speculative.clear_tree_remote import (
            clear_tree_attention as attention,
        )

        with patch.object(attention, "capture_attention", return_value=None):
            spec = graph.ClearTreeGraphCapture.capture_verify_spec(
                runner, 132, 33, True
            )
        self.assertIs(spec.custom_mask, runner._clear_tree_capture_masks[132 * 38])
        self.assertEqual(spec.positions.numel(), 132)
        self.assertFalse(spec.is_bonus)
        self.assertEqual(spec.draft_token_num, 33)

    def _direct_capture_types(self):
        model = type(
            "Qwen3ForCausalLM", (), {"__module__": "sglang.srt.models.qwen3"}
        )()
        backend = type(
            "TritonAttnBackend",
            (),
            {"__module__": "sglang.srt.layers.attention.triton_backend"},
        )()
        return model, backend

    def _shared_cuda_runner(
        self, *, role="draft", device="cuda", nvidia_cuda=True, tp_size=1, **overrides
    ):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_graph import (
            ClearTreeGraphCapture,
        )

        mode = SimpleNamespace(
            DECODE=SimpleNamespace(is_target_verify=lambda: False),
            TARGET_VERIFY=SimpleNamespace(is_target_verify=lambda: True),
        )
        patch_model = Mock(side_effect=lambda *_a, **_kw: nullcontext(object()))
        namespace = dict(
            torch=self.torch,
            ForwardMode=mode,
            CaptureHiddenMode=SimpleNamespace(NULL=0),
            _uses_dual_ntpb=lambda runner: runner.dual_ntpb,
            is_cuda=lambda: nvidia_cuda,
            _dual_ntpb_log_tag=lambda _runner: "test",
            _is_spectre=lambda _runner: False,
            empty_context=nullcontext,
            freeze_gc=lambda *_a, **_kw: nullcontext(),
            graph_capture=lambda **_kw: nullcontext(SimpleNamespace(stream=object())),
            patch_model=patch_model,
            get_available_gpu_memory=lambda *_a, **_kw: 100.0,
            get_tensor_model_parallel_rank=lambda: 1,
            get_current_stream_idx=lambda: None,
            log_info_on_rank0=Mock(),
            logger=Mock(),
            cuda_graph_hidden_mode_can_run=lambda requested, captured: requested
            <= captured,
            decode_cuda_graph_accepts_spec_info=lambda _spec: True,
        )
        names = {
            "capture",
            "can_run",
            "_capture_extra_keys",
            "_replay_graph_extra",
            "_graph_bs_supported",
            "_make_graph_key",
            "_graph_key_captured",
            "_get_actual_ntpb",
        }
        scope = _source_methods(
            "python/sglang/srt/model_executor/cuda_graph_runner.py",
            "CudaGraphRunner",
            names,
            namespace,
        )
        runner_type = type(
            "ExtractedCudaGraphRunner", (), {name: scope[name] for name in names}
        )
        runner = runner_type()
        capacity = 65 if role == "target" else 64
        args = _args(clear_tree_role=role, speculative_num_draft_tokens=capacity)
        args.enable_cudagraph_gc = False
        model, attn_backend = self._direct_capture_types()
        runner.model_runner = SimpleNamespace(
            server_args=args,
            spec_algorithm=SpeculativeAlgorithm.CLEAR_TREE_REMOTE,
            device=device,
            gpu_id=0,
            model=model,
            attn_backend=attn_backend,
            tp_size=tp_size,
            tp_group=None,
        )
        runner.dual_ntpb = True
        runner.enable_torch_compile = False
        runner.patch_model = patch_model
        runner.enable_profile_cuda_graph = False
        runner.enable_pdmux = False
        runner.require_mlp_tp_gather = False
        runner.require_mlp_sync = False
        runner.disable_padding = False
        runner.enable_two_batch_overlap = False
        runner.is_encoder_decoder = False
        runner.capture_hidden_mode = 0
        runner.capture_forward_mode = mode.TARGET_VERIFY
        runner.capture_bs = [1, 2, 4]
        runner.compile_bs = []
        runner.max_bs = 4
        runner.max_num_token = runner.max_bs * capacity
        runner.num_tokens_per_bs = capacity
        runner.spectre_ntpb_options = ClearTreeGraphCapture.dual_ntpb_options(args)
        runner.graphs = {}
        runner.output_buffers = {}
        runner.capture_one_batch_size = Mock(
            side_effect=lambda *_a, **_kw: (object(), object())
        )
        for name, value in overrides.items():
            setattr(runner, name, value)
        return runner, mode

    def test_shared_capture_executes_default_38_graphs_and_skips_oversized_bonus(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        install_candidates(None, None)
        self.addCleanup(install_candidates, None, None)
        with _bonus_prediction(None):
            runner, _mode = self._shared_cuda_runner()
            runner.capture()
        expected = {
            f"r{w}_{bs}" for bs in (1, 2, 4) for w in (1, 2, 4, 8, 16, 32, 64)
        } | {
            f"r{g}_{bs}"
            for bs in (1, 2, 4)
            for g in (3, 5, 9, 17, 33, 65)
            if bs * g <= 256
        }
        calls = runner.capture_one_batch_size.call_args_list
        self.assertEqual(len(calls), 38)
        self.assertTrue(all("phase" not in capture.kwargs for capture in calls))
        self.assertEqual(set(runner.graphs), expected)
        self.assertEqual(len(runner.graphs), 38)
        self.assertNotIn("r65_4", runner.graphs)
        self.assertIn("r33_4", runner.graphs)
        self.assertFalse(any(str(key).endswith("_s0") for key in runner.graphs))

    def test_cuda_tp_target_records_later_shapes_without_eager_or_model_compile(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        install_candidates(None, None)
        self.addCleanup(install_candidates, None, None)
        runner, _mode = self._shared_cuda_runner(role="target", tp_size=2)
        runner.capture()

        calls = runner.capture_one_batch_size.call_args_list
        self.assertEqual(len(calls), 21)
        self.assertEqual(calls[0].args[0], 4)
        self.assertEqual(calls[0].kwargs, {"ntpb_override": 65})
        self.assertEqual(calls[1].args[0], 4)
        self.assertEqual(calls[1].kwargs, {"ntpb_override": 33, "phase": "record"})
        self.assertTrue(all(c.kwargs["phase"] == "record" for c in calls[1:]))
        self.assertEqual(
            [c.args[1] for c in runner.patch_model.call_args_list],
            [False] * 21,
        )
        self.assertEqual(
            set(runner.graphs),
            {f"r{ntpb}_{bs}" for bs in (1, 2, 4) for ntpb in (65, 33, 17, 9, 5, 3, 1)},
        )

    def test_non_target_or_non_nvidia_capture_keeps_warmup_and_compile(self):
        for name, kwargs, algorithm in (
            ("target TP1", {"role": "target"}, SpeculativeAlgorithm.CLEAR_TREE_REMOTE),
            ("draft TP2", {"tp_size": 2}, SpeculativeAlgorithm.CLEAR_TREE_REMOTE),
            (
                "NPU TP2",
                {"role": "target", "device": "npu", "tp_size": 2},
                SpeculativeAlgorithm.CLEAR_TREE_REMOTE,
            ),
            (
                "ROCm TP2",
                {"role": "target", "nvidia_cuda": False, "tp_size": 2},
                SpeculativeAlgorithm.CLEAR_TREE_REMOTE,
            ),
            (
                "other dual-ntpb",
                {"role": "target", "tp_size": 2},
                SpeculativeAlgorithm.SPECTRE,
            ),
        ):
            with self.subTest(name=name):
                runner, _mode = self._shared_cuda_runner(**kwargs)
                runner.model_runner.spec_algorithm = algorithm
                runner.capture_bs = runner.compile_bs = [4]
                runner.capture()
                self.assertGreater(len(runner.graphs), 1)
                self.assertTrue(
                    all(
                        "phase" not in c.kwargs
                        for c in runner.capture_one_batch_size.call_args_list
                    )
                )
                self.assertTrue(
                    all(c.args[1] for c in runner.patch_model.call_args_list)
                )

    def test_other_models_and_backends_or_explicit_compile_keep_per_shape_warmup(self):
        for variation in ("moe", "other_backend", "explicit_compile"):
            with self.subTest(variation=variation):
                runner, _ = self._shared_cuda_runner(role="target", tp_size=2)
                runner.capture_bs = [1, 4]
                runner.spectre_ntpb_options = [65, 33]
                if variation == "moe":
                    runner.model_runner.model = type("Qwen3MoeForCausalLM", (), {})()
                elif variation == "other_backend":
                    runner.model_runner.attn_backend = object()
                else:
                    runner.enable_torch_compile = True
                    runner.compile_bs = [1]  # The first captured batch is ineligible.
                runner.capture()
                self.assertEqual(runner.capture_one_batch_size.call_count, 4)
                self.assertTrue(
                    all(
                        "phase" not in c.kwargs
                        for c in runner.capture_one_batch_size.call_args_list
                    )
                )
                self.assertEqual(
                    [c.args[1] for c in runner.patch_model.call_args_list],
                    [False, False, True, True]
                    if variation == "explicit_compile"
                    else [False] * 4,
                )

    def test_ordinary_cuda_and_legacy_eagle_capture_use_old_signature(self):
        def capture_one_batch_size(bs, forward, stream_idx):
            return object(), object()

        for algorithm in (SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.EAGLE):
            with self.subTest(algorithm=algorithm):
                runner, _mode = self._shared_cuda_runner(tp_size=2, dual_ntpb=False)
                runner.model_runner.spec_algorithm = algorithm
                runner.num_tokens_per_bs = 1
                runner.compile_bs = [1, 2, 4]
                runner._capture_extra_keys = lambda _ntpb: [None]
                runner.capture_one_batch_size = Mock(side_effect=capture_one_batch_size)
                runner.capture()
                self.assertEqual(set(runner.graphs), {1, 2, 4})
                self.assertEqual(runner.capture_one_batch_size.call_count, 3)
                self.assertTrue(
                    all(c.args[1] for c in runner.patch_model.call_args_list)
                )

    def test_record_only_runs_plain_vocab_mask_and_restores_it_on_failure(self):
        torch = self.torch
        embedding_path = "python/sglang/srt/layers/vocab_parallel_embedding.py"
        scope = _source_methods(
            embedding_path,
            None,
            {"_get_masked_input_and_mask", "use_uncompiled_vocab_mask"},
        )
        mask = scope["_get_masked_input_and_mask"]
        compiled_mask = scope["get_masked_input_and_mask"] = Mock(
            side_effect=torch.compile(mask, dynamic=True, backend="eager")
        )
        uncompiled_scope = contextmanager(scope["use_uncompiled_vocab_mask"])
        scope.update(
            use_symmetric_memory=lambda _group, *, disabled: nullcontext(),
            get_tp_group=lambda: None,
            is_allocation_symmetric=lambda: False,
            get_attn_tp_context=lambda: SimpleNamespace(input_scattered=False),
            tensor_model_parallel_all_reduce=Mock(side_effect=lambda output: output),
        )
        # Exercise the real forward on CPU without loading GPU-only quantization code.
        forward = _source_methods(
            embedding_path, "VocabParallelEmbedding", {"forward"}, scope
        )["forward"]
        embedding_type = scope["VocabParallelEmbedding"] = type(
            "VocabParallelEmbedding", (torch.nn.Module,), {"forward": forward}
        )

        def make_embedding():
            embedding = embedding_type()
            embedding.tp_size = 2
            embedding._use_uncompiled_vocab_mask = False
            embedding.use_attn_tp_group = False
            embedding.shard_indices = SimpleNamespace(
                org_vocab_start_index=4,
                org_vocab_end_index=7,
                num_org_vocab_padding=1,
                added_vocab_start_index=10,
                added_vocab_end_index=12,
            )
            embedding.quant_method = SimpleNamespace(
                embedding=Mock(side_effect=lambda _layer, ids: (ids + 1).unsqueeze(-1))
            )
            return embedding

        embedding, other_model = make_embedding(), make_embedding()
        ids = torch.tensor([3, 4, 6, 7, 9, 10, 11, 12])
        expected_indices = torch.tensor([0, 0, 2, 0, 0, 4, 5, 0])
        expected_mask = torch.tensor(
            [True, False, False, True, True, False, False, True]
        )
        actual_indices, actual_mask = mask(ids, 4, 7, 1, 10, 12)
        torch.testing.assert_close(actual_indices, expected_indices)
        torch.testing.assert_close(actual_mask, expected_mask)
        expected_output = torch.tensor([[0], [1], [3], [0], [0], [5], [6], [0]])
        torch.testing.assert_close(embedding(ids), expected_output)
        compiled_mask.assert_called_once()
        compiled_mask.reset_mock()

        runner, _ = self._shared_cuda_runner(role="target", tp_size=2)
        runner.capture_bs = [1]
        runner.spectre_ntpb_options = [65, 33]
        runner.pp_size = 1
        runner.require_attn_tp_gather = False
        runner.device_module = SimpleNamespace(synchronize=Mock())
        runner.model_runner.server_args.enable_lora = False
        runner.model_runner.model = embedding
        runner.model_runner.tp_group = SimpleNamespace(barrier=Mock())
        runner.model_runner.req_to_token_pool = None
        runner.model_runner.token_to_kv_pool = None
        runner.model_runner.hisparse_coordinator = None
        runner.model_runner.attn_backend.init_forward_metadata_capture_cuda_graph = Mock()
        runner.model_runner.attn_backend.forward_metadata = SimpleNamespace()
        runner.buffers = SimpleNamespace(
            input_ids=ids.repeat(9),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.ones(1, dtype=torch.int32),
            seq_lens_cpu=torch.ones(1, dtype=torch.int32),
            out_cache_loc=torch.zeros(65, dtype=torch.int64),
            positions=torch.arange(65),
            mrope_positions=torch.zeros((3, 65), dtype=torch.int64),
            next_token_logits_buffer=torch.empty((65, 1)),
            num_token_non_padded=torch.zeros(1, dtype=torch.int32),
            global_num_tokens_gpu=None,
            global_num_tokens_for_logprob_gpu=None,
            mamba_track_indices=None,
            mamba_track_mask=None,
            ngram_embedding_info=None,
        )
        runner.get_spec_info = lambda *_a, ntpb_override: SimpleNamespace(
            draft_token_num=ntpb_override
        )
        runner.tbo_plugin = SimpleNamespace(capture_one_batch_size=Mock())
        runner.deepep_adapter = SimpleNamespace(capture=Mock())
        runner._create_device_graph = object
        events = []
        recording = False
        fail_record = False

        def model_forward(input_ids, _positions, _batch):
            events.append((input_ids.numel(), recording, embedding._use_uncompiled_vocab_mask))
            self.assertFalse(other_model._use_uncompiled_vocab_mask)
            output = embedding(input_ids)
            torch.testing.assert_close(output[: len(ids)], expected_output)
            if fail_record and input_ids.numel() == 33:
                raise RuntimeError("recording failed")
            return output

        def capture_graph(_graph, _pool, _stream, run_once):
            nonlocal recording
            recording = True
            try:
                return run_once()
            finally:
                recording = False

        runner._capture_graph = capture_graph
        runner.patch_model.side_effect = lambda *_a, **_kw: nullcontext(model_forward)
        capture_scope = runner.capture.__func__.__globals__
        capture_scope.update(
            CaptureHiddenMode=int,
            ForwardBatch=SimpleNamespace,
            resolve_cuda_graph_capture_hidden_mode=lambda current, _spec: current,
            DpPaddingMode=SimpleNamespace(
                get_default_mode_in_cuda_graph=lambda: SimpleNamespace(is_max_len=lambda: False)
            ),
            set_dp_buffer_len=Mock(),
            set_is_extend_in_batch=Mock(),
            get_global_graph_memory_pool=object,
            set_graph_pool_id=Mock(),
            use_uncompiled_vocab_mask=uncompiled_scope,
        )
        # The integration test stubs only the allowlist, not the graph loop or
        # single-shape runner. Its embedding fixture is not a full Qwen3 model.
        delegate = runner.model_runner.spec_algorithm.graph_capture_delegate()
        real_capture = _source_methods(
            "python/sglang/srt/model_executor/cuda_graph_runner.py",
            "CudaGraphRunner",
            {"capture_one_batch_size"},
            capture_scope,
        )["capture_one_batch_size"]
        runner.capture_one_batch_size = real_capture.__get__(runner)
        expected_events = [(65, False, False)] * 2 + [(65, True, False), (33, True, True)]
        with patch.object(delegate, "records_later_cuda_shapes", return_value=True):
            for _ in range(2):  # The second pass replaces already populated graph keys.
                events.clear()
                compiled_mask.reset_mock()
                runner.device_module.synchronize.reset_mock()
                runner.model_runner.tp_group.barrier.reset_mock()
                runner.capture()
                self.assertEqual(events, expected_events)
                self.assertEqual(compiled_mask.call_count, 3)
                self.assertEqual(runner.device_module.synchronize.call_count, 2)
                self.assertEqual(runner.model_runner.tp_group.barrier.call_count, 2)
                self.assertFalse(embedding._use_uncompiled_vocab_mask)

            fail_record = True
            with self.assertRaisesRegex(RuntimeError, "recording failed"):
                runner.capture()
            self.assertFalse(embedding._use_uncompiled_vocab_mask)
            compiled_mask.reset_mock()
            torch.testing.assert_close(embedding(ids), expected_output)
            compiled_mask.assert_called_once()

    def test_shared_can_run_unsuffixed_bonus_pads_and_eager_blocks(self):
        with _bonus_prediction("1"):
            runner, mode = self._shared_cuda_runner()
            spec = self.forward.ClearLayerSpec(
                custom_mask=None,
                positions=None,
                draft_token_num=9,
                num_tokens_per_req=9,
                capture_hidden_mode=0,
                is_bonus=True,
            )
            batch = SimpleNamespace(
                batch_size=3,
                forward_mode=mode.TARGET_VERIFY,
                spec_info=spec,
                capture_hidden_mode=0,
            )
            runner.graphs = {"r9_4": object()}
            self.assertTrue(runner.can_run(batch))
            self.assertIsNone(runner._replay_graph_extra(batch))
            spec.bonus_eager = True
            self.assertFalse(runner.can_run(batch))

    def test_capture_k_plus_one_is_independent_of_w_and_intersection_has_one_key(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_graph import (
            ClearTreeGraphCapture,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        self.addCleanup(install_candidates, None, None)
        install_candidates([3, 4, 8], [2, 8, 16])
        args = _args(clear_tree_role="draft", speculative_num_draft_tokens=8)
        with _bonus_prediction("1"):
            self.assertEqual(self.forward.opt_draft_bonus_ntpbs(args), [17, 9, 3])
            self.assertEqual(
                ClearTreeGraphCapture.dual_ntpb_options(args), [17, 9, 8, 4, 3, 1]
            )
            self.assertEqual(self.forward.opt_draft_capture_extra_keys(args, 3), [None])
            self.assertEqual(self.forward.opt_draft_capture_extra_keys(args, 9), [None])
            self.assertEqual(self.forward.opt_draft_capture_extra_keys(args, 8), [None])
            runner, _mode = self._shared_cuda_runner()
            runner.spectre_ntpb_options = ClearTreeGraphCapture.dual_ntpb_options(args)
            runner.capture()
            for bs in (1, 2, 4):
                self.assertIn(f"r3_{bs}", runner.graphs)
                self.assertNotIn(f"r3_{bs}_s0", runner.graphs)

    def test_bonus_capture_graphs_follow_flag_without_changing_layer_or_target(self):
        from sglang.srt.speculative.clear_tree_remote.clear_tree_graph import (
            ClearTreeGraphCapture,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            install_candidates,
        )

        install_candidates(None, None)
        self.addCleanup(install_candidates, None, None)
        draft = _args(clear_tree_role="draft", speculative_num_draft_tokens=64)
        target = _args(clear_tree_role="target", speculative_num_draft_tokens=65)
        for value, enabled in ((None, True), ("0", False), ("1", True)):
            with self.subTest(value=value), _bonus_prediction(value):
                expected = [65, 33, 17, 9, 5, 3] if enabled else []
                self.assertEqual(self.forward.opt_draft_bonus_ntpbs(draft), expected)
                self.assertEqual(
                    ClearTreeGraphCapture.bonus_ntpbs_for_capture(draft), []
                )
                self.assertEqual(self.forward.opt_draft_bonus_ntpbs(target), [])
                self.assertEqual(
                    self.forward.opt_draft_capture_extra_keys(draft, 3), [None]
                )
                for width in (1, 2, 4, 8, 16, 32, 64):
                    self.assertEqual(
                        self.forward.opt_draft_capture_extra_keys(draft, width), [None]
                    )
                self.assertEqual(
                    self.forward.opt_draft_capture_extra_keys(target, 65), [None]
                )
                self.assertEqual(
                    SpeculativeAlgorithm.CLEAR_TREE_REMOTE.dual_ntpb_cuda_graph_options(
                        draft
                    ),
                    (
                        [65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]
                        if enabled
                        else [64, 32, 16, 8, 4, 2, 1]
                    ),
                )
                self.assertEqual(
                    SpeculativeAlgorithm.CLEAR_TREE_REMOTE.dual_ntpb_cuda_graph_options(
                        target
                    ),
                    [65, 33, 17, 9, 5, 3, 1],
                )

    def test_single_and_batch_growth_only_collect_ids_when_enabled(self):
        from sglang.srt.speculative.clear_tree_remote import clear_tree_policy as policy
        from sglang.srt.speculative.clear_tree_remote import clear_tree_replay as replay
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        # Importing the scheduler pulls GPU/model dependencies (and dill) into
        # CPU CI. Execute only this unchanged method from its parsed source;
        # all forward, config, and lease logic uses the real ClearTree modules.
        path = Path(self.forward.__file__).with_name("clear_tree_scheduler.py")
        mixin = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "ClearTreeSchedulerMixin"
        )
        method = next(
            node
            for node in mixin.body
            if isinstance(node, ast.FunctionDef) and node.name == "_clear_expand_one"
        )
        for value, enabled in ((None, True), ("0", False), ("1", True)):
            for batch in (False, True):
                with self.subTest(value=value, batch=batch), _bonus_prediction(
                    value
                ), ExitStack() as stack:
                    host, _pool, _freed = self._host()
                    reqs = [self._req(allocated=3) for _ in range(2 if batch else 1)]
                    for index, req in enumerate(reqs):
                        req.rid = str(index)
                    host._sr_resume_req = Mock()
                    host._sr_isolate_need = Mock()
                    host._clear_release_uncommitted = Mock()
                    runners = []

                    def make_runner(_host, req, keep):
                        runner = SimpleNamespace(
                            req=req,
                            prefix_len=keep,
                            cached_len=keep,
                            bonus_ids=[],
                            forward_layer=Mock(),
                        )
                        runners.append(runner)
                        return runner

                    def grow(
                        _config, _tails, _forward, _host, *, states_out, topk_out, depth_caps=None
                    ):
                        self.assertEqual(
                            topk_out, [[] for _ in reqs] if enabled else None
                        )
                        states_out.extend([self._state() for _ in reqs])
                        if enabled:
                            for rows in topk_out:
                                rows.append(self.torch.tensor([1, 2, 3]))
                        return [([20, 21], [-1, 0], [0, 0]) for _ in reqs]

                    def finish(_host, _req, runner, *_args):
                        self.assertEqual(len(runner.bonus_ids), int(enabled))
                        return None

                    stack.enter_context(
                        patch.object(
                            policy,
                            "attach_round",
                            return_value=SimpleNamespace(width=2),
                        )
                    )
                    stack.enter_context(patch.object(policy, "remember_choice"))
                    stack.enter_context(patch.object(replay, "queue_hold_replay"))
                    stack.enter_context(
                        patch.object(
                            self.forward, "OptLayerForward", side_effect=make_runner
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            self.forward,
                            "ingest_tail_logits",
                            return_value=[self.torch.zeros(4) for _ in reqs],
                        )
                    )
                    grow_mock = stack.enter_context(
                        patch.object(
                            self.forward, "grow_active_layers", side_effect=grow
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            self.forward, "finish_opt_expand_req", side_effect=finish
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            self.forward, "commit_deferred_expands", return_value=None
                        )
                    )
                    stack.enter_context(
                        patch.object(self.forward, "drain_opt_layer_gpu_us")
                    )
                    stack.enter_context(
                        patch.object(
                            self.forward, "lookahead_supported", return_value=False
                        )
                    )
                    if batch:
                        result = self.forward.grow_batch(host, reqs)
                        self.assertEqual(len(result), 2)
                    else:
                        namespace = dict(
                            vars(self.forward),
                            get_sr_round_metrics=get_sr_round_metrics,
                        )
                        exec(
                            compile(
                                ast.Module(body=[method], type_ignores=[]),
                                str(path),
                                "exec",
                            ),
                            namespace,
                        )
                        result = namespace[method.name](host, reqs[0])
                        self.assertEqual(result[0], [20, 21])
                    grow_mock.assert_called_once()
                    self.assertEqual(len(runners), len(reqs))


if __name__ == "__main__":
    unittest.main()
