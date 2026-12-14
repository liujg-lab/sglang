"""CLEAR_TREE_REMOTE scheduling.

The send/recv loop follows the standalone-remote RPC session: Target asks,
Draft answers, and a missed reply falls back inside that session. Tree growth
does not use the EAGLE top-k drafter. Each kept layer is one masked forward.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
    ClearTreeConfig,
    bonus_prediction_enabled,
    draft_phase_timing_enabled,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
    LookaheadFallback,
    LookaheadUnsettled,
    OptLayerForward,
    _admit_lookahead,
    _reraise_device_context,
    clear_prefill_tail_logits,
    count_row_capped,
    critical_layer_forwards,
    drain_opt_layer_gpu_us,
    drop_lookahead_request,
    forward_deferred_final_layers,
    grow_active_layers,
    grow_lookahead,
    ingest_tail_logits,
    lookahead_supported,
    note_forwarded_layers,
    opt_other_seconds,
    prepare_lookahead_runtime,
    produce_opt_windows,
    release_uncommitted,
    row_max_depths,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_graph import (
    draft_host_timing,
    draft_step_timing,
)
from sglang.srt.speculative.standalone_remote.sr_circuit_breaker import SRRpcBreaker
from sglang.srt.speculative.clear_tree_remote.clear_tree_protocol import (
    CLEAR_PROTOCOL_VERSION,
    ClearAction,
    ClearBatchReply,
    ClearBatchRequest,
    ClearDraftRequest,
    ClearReplyStatus,
    action_value,
    as_clear_action,
    attach_verify_report,
    clear_batch_reply,
    protocol_mismatch_reply,
    supported_clear_protocol,
)
from sglang.srt.speculative.clear_tree_remote.clear_tree_transport import (
    ClearDraftServer,
    ClearTargetClient,
)
from sglang.srt.speculative.standalone_remote.sr_mm_payload import SRMMPayload
from sglang.srt.speculative.standalone_remote.sr_protocol import (
    SRAction,
    local_spec_shape,
)
from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
    get_sr_round_metrics,
    idle_sr_round_metrics,
)
from sglang.srt.utils import DynamicGradMode

logger = logging.getLogger(__name__)


def make_clear_tree_transport(server_args):
    """Bind or connect the OPT RPC socket. Addresses come from ``--clear-tree-*``."""
    role = server_args.clear_tree_role
    addr = server_args.clear_tree_addr or "127.0.0.1"
    port = str(server_args.clear_tree_port or "30019")
    if role == "draft":
        return ClearDraftServer(addr, port)
    timeout_ms = int(
        getattr(server_args, "standalone_remote_rpc_timeout_ms", 5000) or 5000
    )
    return ClearTargetClient(addr, port, timeout_ms=timeout_ms)


def run_opt_draft_round(metrics, measure, work) -> None:
    """Run one draft step, then ``work``'s post-reply, before the window flushes.

    ``round`` snapshots and clears ``counts`` on the way out of a full window.
    ``work`` receives that same counter and must finish its adds before return.
    ``host["total"]`` covers this whole call, including the deferred final
    layer and a later layer-event drain. The pre-reply wall clock is
    ``counts["opt_pre_reply_us"]``.
    """
    with metrics.round() if measure else nullcontext():
        work(metrics.counts)


def _tree_dump_enabled() -> bool:
    value = os.environ.get("SGLANG_CLEAR_TREE_DUMP", "")
    return value.strip().lower() in {"1", "true", "yes", "y"}


class _ReplyBatch:
    """Attribute carrier for replies that the shared helpers still build."""

    def __init__(self, session_id, rpc_seq, reqs):
        self.session_id = session_id
        self.rpc_seq = rpc_seq
        self.reqs = reqs


def dump_tree_reply(reply) -> None:
    """Log an already-built STEP tree. The reply bytes stay unchanged."""
    if not _tree_dump_enabled():
        return
    try:
        rpc_seq = int(getattr(reply, "rpc_seq", 0) or 0)
        for item in list(getattr(reply, "reqs", None) or []):
            tokens = getattr(item, "draft_tokens", None) or []
            parents = getattr(item, "parent_list", None)
            record = {
                "rpc_seq": rpc_seq,
                "step_id": int(getattr(item, "step_id", 0) or 0),
                "draft_tokens": [int(token) for token in tokens],
                "parent_list": (
                    None if parents is None else [int(parent) for parent in parents]
                ),
            }
            logger.info("[CLEAR tree] %s", json.dumps(record, separators=(",", ":")))
    except Exception:
        logger.warning("[CLEAR tree] dump failed", exc_info=True)


_LAYER_PAIR = re.compile(r"r(\d+)_(\d+)(?:_s\d+)?$")


def captured_layer_pairs(graph) -> tuple:
    """``(width, batch)`` keys that were actually captured, such as ``r8_1``."""
    graphs = getattr(graph, "graphs", None)
    if not isinstance(graphs, dict):
        return ()
    found = set()
    for key in graphs:
        match = _LAYER_PAIR.search(str(key))
        if match:
            found.add((int(match.group(1)), int(match.group(2))))
    return tuple(sorted(found))


def drain_deferred_layer_events(scheduler, metrics, *, defer_drain, jobs) -> None:
    """Read layer events after the reply when this step still has queued work.

    Lookahead sets ``defer_drain`` because its last layer was submitted before
    the reply. ``grow_batch`` and a non-lookahead expand do not. A deferred
    final layer still queues events inside ``forward_deferred_final_layers``.
    Either case is drained here, after the reply, so the sync stays in this
    step. An empty queue does not synchronize.
    """
    if defer_drain or jobs:
        drain_opt_layer_gpu_us(scheduler, metrics)


class ClearTreeSchedulerMixin:
    def _clear_step_rtt_enabled(self) -> bool:
        """STEP RTT is an OPT Target counter. This mixin is on every scheduler."""
        algo = getattr(self, "spec_algorithm", None)
        args = getattr(self, "server_args", None)
        return (
            algo is not None
            and algo.is_clear_tree_remote()
            and getattr(args, "clear_tree_role", None) == "target"
        )

    def _sr_send(self, action, reqs, include_full_context):
        """Stamp every OPT Target STEP, including ``rpc_next_draft``.

        The accept path reaches this through ``_sr_send_step``. PREFILL,
        FINISH, and ABORT leave a previous STEP stamp alone. A failed STEP
        clears it.
        """
        if self._clear_step_rtt_enabled():
            inflight = self._clear_send(action, reqs, include_full_context)
        else:
            inflight = super()._sr_send(action, reqs, include_full_context)
        if not self._clear_step_rtt_enabled() or action_value(action) != "step":
            return inflight
        ok = (
            inflight is not None
            and getattr(inflight, "send_ok", False)
            and getattr(inflight, "wait_reply", False)
        )
        if ok:
            self._clear_step_sent_at = time.perf_counter()
            self._clear_step_inflight_id = id(inflight)
        else:
            self._clear_step_sent_at = None
            self._clear_step_inflight_id = None
        return inflight

    def _sr_recv(self, inflight):
        sent = getattr(self, "_clear_step_sent_at", None)
        expected = getattr(self, "_clear_step_inflight_id", None)
        if self._clear_step_rtt_enabled():
            result = self._clear_recv(inflight)
        else:
            result = super()._sr_recv(inflight)
        if sent is None or id(inflight) != expected or not self._clear_step_rtt_enabled():
            return result
        self._clear_step_sent_at = None
        self._clear_step_inflight_id = None
        if result[0]:
            counts = get_sr_round_metrics(self, "Target").counts
            counts["opt_step_rtt_us"] += int((time.perf_counter() - sent) * 1e6)
            counts["opt_step_rtt_samples"] += 1
        return result

    def _sr_recv_packet(self):
        algo = getattr(self, "spec_algorithm", None)
        if algo is None or not algo.is_clear_tree_remote():
            return super()._sr_recv_packet()
        from sglang.srt.speculative.standalone_remote.sr_align import broadcast_sr_obj

        packet = None
        if self.tp_size == 1 or self.tp_rank == 0:
            if self.sr_server is not None:
                packet = self.sr_server.recv_batch(timeout_ms=50)
                self._clear_recv_queued = bool(
                    getattr(self.sr_server, "last_recv_queued", False)
                )
                if packet is not None and self.tp_size == 1:
                    return packet
                if packet is not None:
                    batch, mm = packet
                    packet = (
                        batch.to_dict(),
                        {rid: payload.to_pickleable() for rid, payload in mm.items()},
                    )
                    estimator = getattr(self, "_clear_w_pgc", None)
                    child = getattr(self, "_clear_w_cpg_gamma", None)
                    if child is not None:
                        # Other ranks only read gamma; the bins stay on rank 0.
                        estimator = ("w_cpg", dict(child))
                    elif estimator is None:
                        estimator = getattr(self, "_clear_top1_ema", None)
                    if estimator is not None:
                        packet += (estimator,)
        if self.tp_size > 1:
            packet = broadcast_sr_obj(
                packet,
                self.tp_size,
                self.tp_rank,
                self.tp_group,
                self.tp_cpu_group,
            )
        if packet is None:
            return None
        if len(packet) == 3 and self.tp_rank != 0:
            snapshot = packet[2]
            if (
                isinstance(snapshot, tuple)
                and len(snapshot) == 2
                and snapshot[0] == "w_cpg"
            ):
                self._clear_w_cpg_gamma = snapshot[1]
            elif isinstance(snapshot, dict):
                self._clear_w_pgc = snapshot
            else:
                self._clear_top1_ema = snapshot
        batch_d, mm_d = packet[:2]
        batch = ClearBatchRequest.from_dict(batch_d)
        from sglang.srt.speculative.clear_tree_remote.clear_tree_mm_source import (
            payload_from_pickleable,
        )

        mm = {rid: payload_from_pickleable(item) for rid, item in (mm_d or {}).items()}
        return batch, mm

    def _clear_spec_shape_rejected(self, batch) -> bool:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            shape_check_covers,
            verify_ks_rejected,
        )

        if not shape_check_covers(batch.action):
            return False
        if batch.spec_shape is None:
            return True
        if tuple(batch.spec_shape) != local_spec_shape(self.server_args):
            return True
        # The spec shape does not carry the K list; the Target header does.
        return verify_ks_rejected(self, batch)

    def _build_clear_request(self, req, action, include_full_context):
        from sglang.srt.speculative.standalone_remote.sr_commit import note_commit_send
        from sglang.srt.speculative.standalone_remote.sr_protocol import (
            is_health_check_req,
        )
        from sglang.srt.speculative.standalone_remote.verifier.sr_target_scheduler_mixin import (
            _mm_features_alive,
        )

        self._sr_ensure_cursor(req)
        metrics = get_sr_round_metrics(self, "Target")
        clear_action = as_clear_action(action)
        num_draft = (
            int(self.server_args.speculative_num_draft_tokens or 0)
            or int(self.server_args.speculative_num_steps or 0) + 1
        )
        if clear_action in (ClearAction.FINISH, ClearAction.ABORT):
            return (
                ClearDraftRequest(
                    rid=req.rid,
                    step_id=self._sr_step_id(req),
                    base_committed_len=self._sr_base_committed_len(req),
                    num_draft_tokens=0,
                ),
                None,
            )
        snapshot = (
            include_full_context
            or bool(req.sr_force_snapshot)
            or req.sr_ack_commit_version is None
        )
        version = int(req.sr_next_commit_version)
        req.sr_next_commit_version = version + 1
        sent_len = len(req.output_ids or [])
        req.sr_sent_commit_version = version
        mm_items = getattr(getattr(req, "multimodal_inputs", None), "mm_items", None)
        requires_mm = isinstance(mm_items, list) and len(mm_items) > 0
        if snapshot:
            committed = list(req.output_ids or [])
            mm_payload = None
            has_mm = False
            if requires_mm and _mm_features_alive(req):
                from sglang.srt.speculative.clear_tree_remote.clear_tree_mm_source import (
                    source_payload,
                )

                has_mm = True
                # The original image bytes when the tokenizer kept them; the
                # pixel tensors otherwise.
                mm_payload = source_payload(req) or SRMMPayload.from_req(req)
                if not isinstance(mm_payload, SRMMPayload):
                    metrics.counts["mm_source_sent"] += 1
                    metrics.counts["mm_source_bytes"] += sum(
                        len(raw) for raw in mm_payload.images
                    )
            note_commit_send(metrics, "snapshot", len(committed))
            req.sr_accepted_tree_candidate_indices = None
            return (
                ClearDraftRequest(
                    rid=req.rid,
                    step_id=self._sr_step_id(req),
                    base_committed_len=self._sr_base_committed_len(req),
                    committed_ids=committed,
                    num_draft_tokens=num_draft,
                    padded_input_ids=list(req.origin_input_ids),
                    sampling_params=req.sampling_params,
                    has_mm=has_mm,
                    commit_mode="snapshot",
                    commit_version=version,
                    requires_mm=requires_mm,
                ),
                mm_payload,
            )
        acked = int(req.sr_ack_output_len or 0)
        delta_ids = list((req.output_ids or [])[acked:sent_len])
        tree_version, tree_base, path = self._sr_candidate_path(req, delta_ids)
        req.sr_accepted_tree_candidate_indices = None
        note_commit_send(metrics, "delta", len(delta_ids))
        return (
            ClearDraftRequest(
                rid=req.rid,
                step_id=self._sr_step_id(req),
                base_committed_len=self._sr_base_committed_len(req),
                num_draft_tokens=num_draft,
                commit_mode="delta",
                commit_version=version,
                base_commit_version=req.sr_ack_commit_version,
                base_output_len=acked,
                delta_ids=delta_ids,
                requires_mm=requires_mm,
                commit_tree_version=tree_version,
                commit_tree_base_committed_len=tree_base,
                commit_candidate_indices=path,
            ),
            None,
        )

    def _clear_send(self, action, reqs, include_full_context):
        from sglang.srt.speculative.standalone_remote.sr_protocol import (
            is_health_check_req,
        )
        from sglang.srt.speculative.standalone_remote.verifier.sr_target_scheduler_mixin import (
            SRInflight,
            SRPendingEntry,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            restore_verify_samples,
            take_verify_samples,
        )
        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
            get_sr_round_metrics,
        )

        clear_action = as_clear_action(action)
        if not reqs:
            return None
        if self.sr_speculation_stopped and clear_action in (
            ClearAction.PREFILL,
            ClearAction.STEP,
        ):
            return None
        self._sr_sync_connection()
        pending = {}
        draft_reqs = []
        mm_by_rid = {}
        for req in reqs:
            if is_health_check_req(req):
                continue
            dreq, mm = self._build_clear_request(req, clear_action, include_full_context)
            draft_reqs.append(dreq)
            pending[req.rid] = SRPendingEntry(
                step_id=dreq.step_id,
                base_committed_len=dreq.base_committed_len,
                commit_version=dreq.commit_version,
                sent_output_len=dreq.base_committed_len
                - len(req.origin_input_ids or []),
            )
            if mm is not None:
                mm_by_rid[req.rid] = mm
        if not draft_reqs:
            return None
        rpc_seq = self._sr_take_rpc_seq()
        samples = None
        sample_metrics = None
        if self.tp_size == 1 or self.tp_rank == 0:
            sample_metrics = get_sr_round_metrics(self, "Target")
            samples = take_verify_samples(sample_metrics) or None
        batch = ClearBatchRequest(
            session_id=self.sr_session_id,
            rpc_seq=rpc_seq,
            action=clear_action,
            reqs=draft_reqs,
            protocol_version=CLEAR_PROTOCOL_VERSION,
            spec_shape=local_spec_shape(getattr(self, "server_args", None)),
            verify_samples=samples,
        )
        report = (
            getattr(sample_metrics, "_clear_verify_report", None)
            if sample_metrics is not None
            else None
        )
        if clear_action == ClearAction.STEP and isinstance(report, dict):
            attach_verify_report(batch, report, self.sr_session_id)
            sample_metrics._clear_verify_report = None
        if clear_action == ClearAction.PREFILL and (
            self.tp_size == 1 or self.tp_rank == 0
        ):
            from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
                target_info,
            )

            batch.target_info = target_info(self)
        send_ok = True
        if self.tp_size == 1 or self.tp_rank == 0:
            if self.sr_client is None:
                logger.warning("[CLEAR] Target has no ZMQ client")
                send_ok = False
            else:
                try:
                    self.sr_client.send_batch(batch, mm_by_rid or None)
                except Exception as exc:
                    logger.warning("[CLEAR] Target RPC send failed: %s", exc)
                    send_ok = False
        if self.tp_size > 1:
            send_ok = self._sr_broadcast_obj(send_ok)
        if not send_ok and samples:
            restore_verify_samples(sample_metrics, samples)
        inflight = SRInflight(
            session_id=self.sr_session_id,
            rpc_seq=rpc_seq,
            pending=pending,
            wait_reply=clear_action not in (ClearAction.FINISH, ClearAction.ABORT),
            send_ok=send_ok,
        )
        inflight.clear_action = clear_action
        return inflight

    def _clear_recv(self, inflight):
        from sglang.srt.speculative.standalone_remote.sr_protocol import SRReplyStatus

        if inflight is None:
            return {}, {}
        reply = None
        if inflight.wait_reply and inflight.send_ok:
            if self.tp_size == 1 or self.tp_rank == 0:
                if self.sr_client is not None:
                    try:
                        reply = self.sr_client.recv_batch(
                            inflight.session_id, inflight.rpc_seq
                        )
                    except Exception as exc:
                        logger.warning("[CLEAR] Target RPC recv failed: %s", exc)
                        reply = None
        if self.tp_size > 1:
            payload = reply.to_dict() if reply is not None else None
            payload = self._sr_broadcast_obj(payload)
            reply = ClearBatchReply.from_dict(payload) if payload is not None else None
        result = {}
        got_packet = reply is not None
        pending = inflight.pending
        if reply is None:
            self._sr_observe_rpc(inflight, got_packet=False)
            return result, pending
        if reply.session_id != self.sr_session_id or reply.rpc_seq != inflight.rpc_seq:
            self._sr_note_stale(
                "session" if reply.session_id != self.sr_session_id else "rpc_seq"
            )
            self._sr_observe_rpc(inflight, got_packet=True)
            return result, pending
        shape_mismatch = [
            item for item in reply.reqs if item.reason == "spec_shape_mismatch"
        ]
        protocol_mismatch = any(item.reason == "protocol_mismatch" for item in reply.reqs)
        if (
            not supported_clear_protocol(reply.protocol_version)
            or protocol_mismatch
            or shape_mismatch
        ):
            if shape_mismatch:
                local_shape = local_spec_shape(getattr(self, "server_args", None))
                draft_shape = shape_mismatch[0].spec_shape
                logger.warning(
                    "[CLEAR] spec_shape_mismatch target=%s draft=%s",
                    local_shape,
                    draft_shape,
                )
                if draft_shape is not None and tuple(draft_shape) == tuple(
                    local_shape
                ):
                    # The Draft rejects a Target missing one of its verify
                    # counts with this same reason; its log names the lists.
                    logger.warning(
                        "[CLEAR] spec shapes are equal; see the Draft log for "
                        "verify_ks_mismatch and start both ends with the same "
                        "--clear-tree-ks"
                    )
                self._sr_stop_speculation("spec_shape_mismatch")
            else:
                self._sr_stop_speculation(
                    "protocol_mismatch" if protocol_mismatch else "protocol_version"
                )
            self._sr_observe_rpc(inflight, got_packet=True)
            return result, pending
        for item in reply.reqs:
            value = item.status.value if isinstance(item.status, ClearReplyStatus) else item.status
            item.status = SRReplyStatus(value)
            pending_entry = pending.get(item.rid)
            if pending_entry is None:
                continue
            ok, reason = item.matches(pending_entry)
            if not ok:
                self._sr_note_stale(reason or "step")
                continue
            result[item.rid] = item
        if self.tp_size == 1 or self.tp_rank == 0:
            from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
                note_prefill_fit,
                publish_fit_status,
            )

            if getattr(reply, "fit_status", None):
                publish_fit_status(self, reply.fit_status)
            if getattr(inflight, "clear_action", None) == ClearAction.PREFILL:
                note_prefill_fit(self, reply)
        self._sr_observe_rpc(inflight, got_packet=got_packet)
        return result, pending

    @property
    def is_remote_spec_draft(self) -> bool:
        if (
            self.spec_algorithm.is_clear_tree_remote()
            and self.server_args.clear_tree_role == "draft"
        ):
            return True
        return super().is_remote_spec_draft

    def _sr_materialize_prefix_batch(
        self,
        reqs,
        on_extend_logits=None,
        logits_survive=None,
        capture_tree_seed: bool = True,
    ):
        """OPT grows from tail logits and does not read ``sr_tree_seed``."""
        if self.spec_algorithm.is_clear_tree_remote():
            capture_tree_seed = False
        return super()._sr_materialize_prefix_batch(
            reqs,
            on_extend_logits=on_extend_logits,
            logits_survive=logits_survive,
            capture_tree_seed=capture_tree_seed,
        )

    def maybe_notify_remote_draft_finished(self, req) -> None:
        if (
            self.spec_algorithm.is_clear_tree_remote()
            and self.server_args.clear_tree_role == "target"
        ):
            self.notify_sr_draft_finished(req, SRAction.FINISH)
            return
        return super().maybe_notify_remote_draft_finished(req)

    def maybe_abort_remote_target(self) -> None:
        """Tell the draft to drop KV before the target session rotates."""
        if not (
            self.spec_algorithm.is_clear_tree_remote()
            and self.server_args.clear_tree_role == "target"
        ):
            parent = getattr(super(), "maybe_abort_remote_target", None)
            if callable(parent):
                parent()
            return
        notify_active = getattr(self, "notify_sr_draft_aborted_active", None)
        if callable(notify_active):
            notify_active()
        reset = getattr(self, "reset_standalone_remote_target_state", None)
        if callable(reset):
            reset()

    def maybe_notify_remote_draft_aborted(self, reqs) -> None:
        """Same single-request draft abort as standalone-remote, for OPT target."""
        if not (
            self.spec_algorithm.is_clear_tree_remote()
            and self.server_args.clear_tree_role == "target"
        ):
            return super().maybe_notify_remote_draft_aborted(reqs)
        if not reqs:
            return
        notify = getattr(self, "notify_sr_draft_aborted", None)
        if callable(notify):
            notify(reqs)

    def init_clear_tree_communication(self) -> None:
        if not self.spec_algorithm.is_clear_tree_remote():
            return
        role = self.server_args.clear_tree_role
        if role not in ("target", "draft"):
            raise ValueError(f"Invalid CLEAR_TREE_REMOTE role: {role}")
        self.sr_client = None
        self.sr_breaker = None
        self.sr_speculation_stopped = False
        if role == "draft":
            self.paused_reqs: List = []
            self.paused_reqs_lock = threading.RLock()
            self.draft_paused_reqs: List = []

    def _init_clear_tree_target(self) -> None:
        self._sync_sr_session_id()
        self.sr_rpc_seq = 0
        self._clear_fit_state = "unknown"
        self._clear_fit_reason = None
        self._clear_fit_run = None
        self._clear_fit_snapshot = None
        self._clear_fit_timeouts = 0
        self._clear_fit_next_at = 0.0
        self._clear_fit_box = {"cond": threading.Condition(), "items": {}}
        self.sr_client = None
        self._sr_hold_finish_flush = False
        self.sr_breaker = SRRpcBreaker(
            failure_threshold=int(
                getattr(self.server_args, "standalone_remote_breaker_failures", 3)
                or 3
            ),
            cooldown_steps=int(
                getattr(self.server_args, "standalone_remote_breaker_cooldown", 32)
                or 32
            ),
        )
        if self.tp_size == 1 or self.tp_rank == 0:
            client = make_clear_tree_transport(self.server_args)
            assert isinstance(client, ClearTargetClient)
            client.drop_callback = self._sr_note_stale
            self.sr_client = client
        worker = getattr(self, "model_worker", None)
        if worker is not None:
            worker._clear_target_scheduler = self
        if self.tp_rank == 0:
            logger.info(
                "[OPT] Target session_id=%s addr=%s port=%s",
                self.sr_session_id,
                self.server_args.clear_tree_addr,
                self.server_args.clear_tree_port,
            )

    def _init_clear_tree_draft(self) -> None:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
            TOP1_EMA_DECAY,
            top1_ema_p_init,
            top1_ema_trace_rounds,
            width_child_gain_enabled,
            width_child_trace_rounds,
            width_paired_gain_enabled,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import Top1EMA
        from sglang.srt.speculative.standalone_remote.drafter.sr_draft_state import (
            SRDraftStateManager,
        )
        from sglang.srt.speculative.standalone_remote.sr_kv_rollbacker import (
            SRKVRollbacker,
        )

        ttl = float(
            getattr(self.server_args, "standalone_remote_draft_ttl_s", 60.0) or 0.0
        )
        self.sr_state = SRDraftStateManager(timeout_threshold=ttl)
        self.sr_kv = SRKVRollbacker(
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            tree_cache=self.tree_cache,
            page_size=self.server_args.page_size or 1,
            tp_rank=self.tp_rank,
        )
        self.sr_server = None
        if self.tp_size == 1 or self.tp_rank == 0:
            server = make_clear_tree_transport(self.server_args)
            assert isinstance(server, ClearDraftServer)
            self.sr_server = server
        self.draft_paused_reqs = []
        self.sr_tree_drafter = None
        self._sr_device_poisoned = False
        self._opt_deferred = []
        self._clear_draft_phase_timing = (
            draft_phase_timing_enabled() and torch.device(self.device).type == "cuda"
        )
        p_init = top1_ema_p_init()
        self._clear_top1_ema = None if p_init is None else Top1EMA(p_init)
        self._clear_w_pgc = {} if width_paired_gain_enabled() else None
        child_gain = width_child_gain_enabled()
        # W-CPG: rank 0 keeps the bins; every rank reads {W: (gamma, n)}.
        self._clear_w_cpg = {} if child_gain else None
        self._clear_w_cpg_gamma = {} if child_gain else None
        self._clear_w_cpg_trace_left = (
            width_child_trace_rounds() if child_gain and self.tp_rank == 0 else 0
        )
        self._clear_top1_trace_left = top1_ema_trace_rounds() if self.tp_rank == 0 else 0
        if self.tp_rank == 0:
            logger.info(
                "[OPT] Draft scheduler ready width=%s max_depth=%s tau=%s addr=%s port=%s",
                self.server_args.clear_tree_width,
                self.server_args.clear_tree_max_depth,
                self.server_args.clear_tree_tau,
                self.server_args.clear_tree_addr,
                self.server_args.clear_tree_port,
            )
            from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
                ablation_switch_line,
            )
            from sglang.srt.speculative.clear_tree_remote.clear_tree_smart import (
                smart_rule_line,
            )

            logger.info(ablation_switch_line())
            if p_init is not None:
                logger.info(
                    "[CLEAR] top1 EMA p_init=%g decay=%.12g", p_init, TOP1_EMA_DECAY
                )
            elif self._clear_w_pgc is not None:
                logger.info("[CLEAR] width-wise paired gain calibration (winning K)")
            elif self._clear_w_cpg is not None:
                logger.info("[CLEAR] width-wise child-scored paired gain (winning K)")
            smart_line = smart_rule_line()
            if smart_line is not None:
                logger.info(smart_line)
        self._clear_cache_layer_capture()
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            load_draft_part,
        )

        load_draft_part(self)

    def _clear_cache_layer_capture(self) -> None:
        """Remember the captured layer batches. A missing runner leaves them unset."""
        try:
            worker = getattr(self, "model_worker", None)
            runner = getattr(worker, "model_runner", None)
            graph = getattr(runner, "graph_runner", None)
            capture = None if graph is None else getattr(graph, "capture_bs", None)
            if not capture:
                return
            self._clear_layer_capture_bs = tuple(sorted(int(item) for item in capture))
            self._clear_layer_disable_padding = bool(
                getattr(graph, "disable_padding", False)
            )
            self._clear_layer_capture_pairs = captured_layer_pairs(graph)
        except Exception:
            logger.warning("[OPT] layer capture batches were not cached", exc_info=True)

    def _clear_run_verify_round(self, batch) -> None:
        """Same verify round as standalone-remote.

        Target ``--speculative-num-draft-tokens`` is already N + 1, the
        committed tail plus the N draft nodes, so the default forward length
        is the verify length.
        """
        self._sr_run_verify_round(batch)

    def _clear_rollback(self, req, keep_len: int) -> None:
        kv = getattr(self, "sr_kv", None)
        if kv is None:
            return
        allocated = int(getattr(req, "kv_allocated_len", 0) or 0)
        if allocated <= int(keep_len):
            return
        if getattr(self, "_sr_device_poisoned", False):
            # Poisoned slots stay owned until teardown; never return them here.
            raise RuntimeError(
                f"OPT draft {req.rid}: device poisoned, KV rollback refused"
            )
        if not kv.rollback(req, int(keep_len), allocated):
            raise RuntimeError(
                f"OPT draft {req.rid} could not roll KV back to {keep_len} "
                f"from {allocated}"
            )

    def _clear_release_uncommitted(self, req) -> int:
        """Free slots past ``kv_committed_len`` before extend reuses that span."""
        return release_uncommitted(req, self._clear_rollback)

    def _clear_draft_lease_active(self) -> bool:
        """True only on an OPT Draft. Missing fields stay inactive."""
        try:
            algo = getattr(self, "spec_algorithm", None)
            is_opt = getattr(algo, "is_clear_tree_remote", None)
            if not callable(is_opt) or not is_opt():
                return False
            args = getattr(self, "server_args", None)
            return getattr(args, "clear_tree_role", None) == "draft"
        except Exception:
            return False

    def _sr_finish_rid(self, rid, release_mm: bool = True, state=None, entry=None):
        """FINISH and ABORT free a page-1 tree lease before the prefix KV.

        TTL cleanup and ``_sr_wipe_all`` both enter here. A poisoned device
        leaves the lease for ``_sr_abandon_poisoned_kv``. Other algorithms
        keep the standalone-remote path unchanged.
        """
        if not self._clear_draft_lease_active():
            return super()._sr_finish_rid(
                rid, release_mm=release_mm, state=state, entry=entry
            )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_lease import (
            opt_finish_req,
            opt_kv_release_allowed,
            release_opt_bonus_guesses,
            release_clear_tree_lease,
        )

        if opt_kv_release_allowed(self):
            req = opt_finish_req(self, rid, state)
            if req is not None:
                release_clear_tree_lease(self, req)
                release_opt_bonus_guesses(self, req)
        drop_lookahead_request(self, rid)
        return super()._sr_finish_rid(
            rid, release_mm=release_mm, state=state, entry=entry
        )

    def _sr_rollback_else_reprefill(self, req, fork, allocated, on_refused) -> bool:
        """A prefix rollback makes the previous OPT tree stale."""
        if not self._clear_draft_lease_active():
            return super()._sr_rollback_else_reprefill(
                req, fork, allocated, on_refused
            )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_lease import (
            opt_kv_release_allowed,
            release_opt_bonus_guesses,
            release_clear_tree_lease,
        )

        if opt_kv_release_allowed(self):
            release_clear_tree_lease(self, req)
            release_opt_bonus_guesses(self, req)
        return super()._sr_rollback_else_reprefill(req, fork, allocated, on_refused)

    def _sr_reset_linear_kv_state(self, req, fill_ids) -> None:
        """Reprefill and retract drop OPT tree slots the length no longer covers."""
        if not self._clear_draft_lease_active():
            return super()._sr_reset_linear_kv_state(req, fill_ids)
        from sglang.srt.speculative.clear_tree_remote.clear_tree_lease import (
            opt_kv_release_allowed,
            release_opt_bonus_guesses,
            release_clear_tree_lease,
        )

        if opt_kv_release_allowed(self):
            release_clear_tree_lease(self, req)
            release_opt_bonus_guesses(self, req)
        return super()._sr_reset_linear_kv_state(req, fill_ids)

    def _sr_abandon_poisoned_kv(self, req) -> None:
        """Keep an OPT Draft lease. Do not return its slots to the allocator."""
        if not self._clear_draft_lease_active():
            return super()._sr_abandon_poisoned_kv(req)
        from sglang.srt.speculative.clear_tree_remote.clear_tree_lease import (
            detach_clear_tree_lease,
        )
        from sglang.srt.speculative.standalone_remote.drafter.sr_resource_quarantine import (
            quarantine,
        )

        lease = detach_clear_tree_lease(req)
        try:
            return super()._sr_abandon_poisoned_kv(req)
        finally:
            if lease is not None:
                quarantine(self).retain((req, lease))

    def _clear_expand_one(self, req) -> Tuple[List[int], Optional[List[int]], Optional[List[int]]]:
        import time

        from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
            OptPhaseClock,
            commit_deferred_expands,
            drain_opt_layer_gpu_us,
            finish_opt_expand_req,
            flush_opt_ingest_phases,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_lease import (
            consume_clear_tree_lease,
        )

        metrics = get_sr_round_metrics(self, "Draft")
        if getattr(self, "_sr_device_poisoned", False):
            # Slots of a quarantined tree may still be mapped on this request;
            # neither roll them back nor grow on a poisoned device.
            clear_prefill_tail_logits(req)
            metrics.counts["opt_expand_skipped_poisoned"] += 1
            return [], None, None
        resume_start = time.perf_counter()
        self._sr_resume_req(req)
        self._sr_isolate_need({req.rid})
        metrics.add_host("opt_resume", time.perf_counter() - resume_start)
        committed = len(req.origin_input_ids or []) + len(req.output_ids or [])
        runner = None
        expanded = False
        window = None
        completed_plan = None
        tree_states = []
        try:
            consume_clear_tree_lease(self, req)
            self._clear_release_uncommitted(req)
            from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
                attach_round,
                remember_choice,
            )

            plan = attach_round(self, [req])
            config = ClearTreeConfig(
                width=int(plan.width),
                tau=float(self.server_args.clear_tree_tau),
                max_depth=int(self.server_args.clear_tree_max_depth),
            )
            runner = OptLayerForward(self, req, committed)
            self._opt_lookahead_active = False
            self._opt_defer_layer_drain = False
            lookahead_runtime = None
            if lookahead_supported(self):
                t_prep = time.perf_counter()
                try:
                    lookahead_runtime = prepare_lookahead_runtime(self, runner)
                except Exception as exc:
                    _reraise_device_context(self, exc)
                    logger.info("[OPT] lookahead setup fell back: %s", exc)
                    metrics.counts["opt_lookahead_fallbacks"] += 1
                    lookahead_runtime = None
                finally:
                    metrics.add_host(
                        "opt_lookahead_prepare", time.perf_counter() - t_prep
                    )
            if lookahead_runtime is not None:
                t_admit = time.perf_counter()
                try:
                    _admit_lookahead(self, runner, lookahead_runtime[0])
                    self._opt_lookahead_active = True
                except LookaheadFallback as exc:
                    logger.info("[OPT] lookahead admit fell back: %s", exc)
                    metrics.counts["opt_lookahead_fallbacks"] += 1
                    lookahead_runtime = None
                except Exception as exc:
                    # Admission has not allocated KV. An ordinary error, including
                    # OOM, can still grow this step one layer at a time.
                    _reraise_device_context(self, exc)
                    logger.info("[OPT] lookahead admit fell back: %s", exc)
                    metrics.counts["opt_lookahead_fallbacks"] += 1
                    lookahead_runtime = None
                finally:
                    if metrics.active:
                        metrics.counts["opt_lookahead_admit_us"] += int(
                            (time.perf_counter() - t_admit) * 1e6
                        )

            def _sync():
                # Metrics sync here waits out the ingest forward and leaves no
                # room to overlap the seed. Lookahead times layers with events.
                if metrics.active and not self._opt_lookahead_active:
                    torch.get_device_module(self.device).synchronize()

            phases = OptPhaseClock()
            t0 = time.perf_counter()
            tail_logits = ingest_tail_logits(self, [runner], phases=phases)[0]
            _sync()
            phases.lap("opt_ingest_forward")
            flush_opt_ingest_phases(
                metrics, phases.parts, time.perf_counter() - t0
            )
            written = int(getattr(req, "kv_committed_len", 0) or 0)
            if written != committed:
                raise RuntimeError(
                    f"OPT draft {req.rid} committed KV {written} != {committed} tokens"
                )
            layers = 0

            def timed_forward(step):
                nonlocal layers
                layers += 1
                return runner.forward_layer(step)

            t1 = time.perf_counter()
            topk_out = [[]] if bonus_prediction_enabled() else None
            windows = None
            seed_logits = tail_logits
            lookahead_launched = None
            if lookahead_runtime is not None:
                from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
                    restore_round_learning,
                    snapshot_round_learning,
                )

                round_plan = getattr(self, "_clear_round_plan", None)
                learning = snapshot_round_learning(round_plan)
                try:
                    windows, state, launched = grow_lookahead(
                        self, runner, config, tail_logits, lookahead_runtime
                    )
                    tree_states.append(state)
                    layers += launched
                    lookahead_launched = int(launched)
                    self._opt_defer_layer_drain = True
                except LookaheadFallback:
                    logger.info("[OPT] lookahead fell back for %s", req.rid)
                    # The failed attempt already queued layer samples and
                    # policy notes; keep this round out of the fits.
                    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                        mark_round_fallback,
                    )

                    mark_round_fallback(self, "lookahead_retry")
                    # Undo the attempt's gain observations; skip its width replay.
                    restore_round_learning(round_plan, learning)
                    self._clear_round_retried = True
                    windows = None
                    tree_states.clear()
                    saved = getattr(runner, "_lookahead_tail", None)
                    if saved is not None:
                        seed_logits = saved
                except LookaheadUnsettled:
                    # Slots are quarantined; the round fails without a rebuild.
                    from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                        mark_round_fallback,
                    )

                    mark_round_fallback(self, "lookahead_failed")
                    restore_round_learning(round_plan, learning)
                    self._clear_round_retried = True
                    raise
            if windows is None:
                self._opt_lookahead_active = False
                self._opt_defer_layer_drain = False
                windows = grow_active_layers(
                    config,
                    [seed_logits],
                    lambda steps, _idx: [timed_forward(steps[0])],
                    self,
                    states_out=tree_states,
                    topk_out=topk_out,
                    depth_caps=row_max_depths(self, [runner], config),
                )
                runner.bonus_ids = topk_out[0] if topk_out is not None else []
            if not windows or windows[0] is None:
                raise RuntimeError("OPT layer forward failed")
            tokens, parents, cols = windows[0]
            metrics.add_host("opt_grow", time.perf_counter() - t1)
            remember_choice(self, len(tokens), plan.width)
            from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
                queue_hold_replay,
            )

            count_row_capped(self, tree_states)
            note_forwarded_layers(tree_states, [runner], config.width)
            queue_hold_replay(self, [req], tree_states, plan)
            metrics.counts["opt_layer_forwards"] += layers
            if lookahead_launched is not None:
                metrics.counts["opt_layer_forwards_critical"] += critical_layer_forwards(
                    lookahead_launched
                )
            metrics.counts["opt_rounds"] += 1
            window = (tokens, parents, cols)
            expanded = True
            from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                mark_stop,
            )

            mark_stop(self)
            if getattr(plan, "learns_online", False):
                completed_plan = plan
            return tokens, parents, cols
        except Exception as exc:
            _reraise_device_context(self, exc)
            from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                mark_draft_failure,
            )

            mark_draft_failure(self, "draft_build_failed")
            logger.warning("[OPT] tree expand failed for %s: %s", req.rid, exc)
            get_sr_round_metrics(self, "Draft").counts["opt_expand_failures"] += 1
            return [], None, None
        finally:
            import sys

            # Layers forwarded after this (another request's expand, or the
            # post-reply final layers) are not lookahead layers.
            self._opt_lookahead_active = False
            if not getattr(self, "_opt_defer_layer_drain", False):
                drain_opt_layer_gpu_us(self, metrics)
            finish_start = time.perf_counter()
            try:
                pending = sys.exc_info()[1]
                clear_prefill_tail_logits(req)
                rollback_error = None
                deferred = []
                try:
                    job = finish_opt_expand_req(
                        self,
                        req,
                        runner,
                        committed,
                        window,
                        expanded,
                        tree_states[0] if tree_states else None,
                    )
                    if job is not None:
                        deferred.append(job)
                except Exception as rollback_exc:
                    logger.warning(
                        "[OPT] rollback after expand failed for %s: %s",
                        req.rid,
                        rollback_exc,
                    )
                    rollback_error = rollback_exc
                cancel_error = commit_deferred_expands(
                    self,
                    deferred,
                    keep=pending is None and rollback_error is None,
                )
                if cancel_error is not None and rollback_error is None:
                    rollback_error = cancel_error
                self.last_batch = None
                self.cur_batch = None
                if rollback_error is not None and pending is None:
                    raise rollback_error
                if completed_plan is not None and pending is None:
                    completed_plan.stage_round_learning((req.rid,))
            finally:
                metrics.add_host("opt_finish", time.perf_counter() - finish_start)

    def _sr_take_rpc_seq(self) -> int:
        """One RPC number for every rank. Rank 0 allocates it; the rest copy it."""
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            allocate_rpc_seq,
        )

        return allocate_rpc_seq(self)

    def _clear_handle_batch_impl(self, batch: ClearBatchRequest, mm_by_rid: Dict[str, SRMMPayload]):
        if batch.action == ClearAction.CONTROL:
            from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
                execute_control,
            )

            status = execute_control(self, batch)
            reply = ClearBatchReply(
                session_id=batch.session_id,
                rpc_seq=batch.rpc_seq,
                protocol_version=CLEAR_PROTOCOL_VERSION,
                fit_status=status if isinstance(status, dict) else None,
            )
            if isinstance(status, dict) and type(status.get("ready")) is bool:
                reply.fit_ready = status["ready"]
            self._sr_note_handled(batch)
            return reply
        if batch.action == ClearAction.FIT:
            from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
                fit_handshake_status,
            )

            status = fit_handshake_status(self)
            reply = ClearBatchReply(
                session_id=batch.session_id,
                rpc_seq=batch.rpc_seq,
                protocol_version=CLEAR_PROTOCOL_VERSION,
                fit_status=status,
            )
            if status.get("state") == "ready":
                reply.fit_ready = True
            elif status.get("state") == "need_prefit":
                reply.fit_ready = False
            self._sr_note_handled(batch)
            return reply
        metrics = get_sr_round_metrics(self, "Draft")
        prepare_start = time.perf_counter()
        last_session = self.sr_state.session_id
        if last_session is not None and batch.session_id > last_session:
            self._sr_wipe_all()
        self.sr_state.session_id = batch.session_id
        self._sr_cleanup_stale_drafts(keep_rids={d.rid for d in batch.reqs})
        sr_action = SRAction(batch.action.value)
        if (
            batch.action not in (ClearAction.FINISH, ClearAction.ABORT)
            and self._sr_draft_busy()
        ):
            logger.info(
                "[OPT] Draft busy, REJECT rpc_seq=%s n=%s",
                batch.rpc_seq,
                len(batch.reqs),
            )
            return self._clear_apply_fit_ready(
                batch,
                ClearBatchReply(
                    session_id=batch.session_id,
                    rpc_seq=batch.rpc_seq,
                    protocol_version=CLEAR_PROTOCOL_VERSION,
                    reqs=[
                        ClearDraftReply(
                            rid=d.rid,
                            step_id=d.step_id,
                            base_committed_len=d.base_committed_len,
                            draft_tokens=[],
                            status=ClearReplyStatus.REJECT,
                        )
                        for d in batch.reqs
                    ],
                ),
            )
        n = len(batch.reqs)
        replies: List[Optional[object]] = [None] * n
        gpu_pairs = []
        vision_jobs = [] if batch.action == ClearAction.PREFILL else None
        source_failed = self._clear_materialize_sources(mm_by_rid, metrics)
        for i, dreq in enumerate(batch.reqs):
            if dreq.rid in source_failed:
                from sglang.srt.speculative.standalone_remote.sr_protocol import (
                    SRReplyStatus,
                )

                # Wrong or unreadable pixels must not reach the ViT. The Target
                # serves this request without drafts.
                self._sr_mark_degraded(
                    dreq.rid, "image source " + source_failed[dreq.rid]
                )
                replies[i] = self._sr_v2_reply(
                    dreq, SRReplyStatus.REJECT, reason="image_source"
                )
                continue
            reply, req = self._sr_prepare_v2(
                dreq,
                sr_action,
                batch.session_id,
                mm_by_rid.get(dreq.rid),
                vision_jobs,
            )
            if reply is not None:
                replies[i] = reply
            else:
                gpu_pairs.append((i, dreq, req))
        if metrics.active:
            metrics.add_host("align_prepare", time.perf_counter() - prepare_start)
        if vision_jobs:
            self._sr_flush_vision_jobs(vision_jobs)
        if gpu_pairs:
            windows = produce_opt_windows(
                self, sr_action, [(dreq, req) for _, dreq, req in gpu_pairs]
            )
            for (i, dreq, req), window in zip(gpu_pairs, windows):
                pending_wire = getattr(req, "sr_pending_wire_request", None)
                wire = pending_wire if getattr(pending_wire, "rid", None) else dreq
                reply = self._sr_stamp_window(wire, window, batch.session_id)
                if batch.action == ClearAction.PREFILL:
                    reply = self._sr_annotate_prompt_compaction(req, reply)
                replies[i] = self._sr_finalize_v2_commit(wire, req, reply)
        self._sr_note_handled(batch)
        return self._clear_apply_fit_ready(
            batch,
            clear_batch_reply(
                _ReplyBatch(
                    batch.session_id,
                    batch.rpc_seq,
                    [
                        item if item is not None else self._sr_empty_reply(req)
                        for item, req in zip(replies, batch.reqs)
                    ],
                )
            ),
        )

    def _clear_materialize_sources(self, mm_by_rid, metrics) -> Dict[str, str]:
        """Turn image-source payloads into pixel payloads with the Draft processor.

        Replaces each entry in ``mm_by_rid`` in place. Returns ``{rid: reason}``
        for the ones that failed; those entries are removed.
        """
        from sglang.srt.speculative.clear_tree_remote.clear_tree_mm_source import (
            ClearImageSourcePayload,
            materialize,
        )

        failed: Dict[str, str] = {}
        if not mm_by_rid:
            return failed
        for rid, payload in list(mm_by_rid.items()):
            if not isinstance(payload, ClearImageSourcePayload):
                continue
            started = time.perf_counter()
            done, reason = materialize(payload, getattr(self, "processor", None))
            if metrics.active:
                metrics.add_host("mm_source_decode", time.perf_counter() - started)
            metrics.counts["mm_source_" + reason] += 1
            if done is None:
                failed[rid] = reason
                del mm_by_rid[rid]
            else:
                mm_by_rid[rid] = done
        return failed

    def _clear_apply_fit_ready(self, batch, reply):
        """Attach a commit result, or whether this Draft already has a covering fit."""
        status = getattr(self, "_clear_fit_reply_status", None)
        if batch.action == ClearAction.PREFILL and isinstance(status, dict):
            reply.fit_status = status
            if type(status.get("ready")) is bool:
                reply.fit_ready = status["ready"]
            self._clear_fit_reply_status = None
            return reply
        if batch.action != ClearAction.PREFILL or not getattr(batch, "target_info", None):
            return reply
        ready = getattr(self, "_clear_fit_ready", None)
        if type(ready) is bool:
            reply.fit_ready = ready
        return reply

    def _clear_fit_query(self):
        """Ask the Draft whether a saved fit covers this Target. Idle only."""
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import target_info

        rpc_seq = self._sr_take_rpc_seq()
        payload = None
        if self.tp_size == 1 or self.tp_rank == 0:
            client = getattr(self, "sr_client", None)
            if client is not None:
                batch = ClearBatchRequest(
                    session_id=self.sr_session_id,
                    rpc_seq=rpc_seq,
                    action=ClearAction.FIT,
                    reqs=[],
                    protocol_version=CLEAR_PROTOCOL_VERSION,
                    target_info=target_info(self),
                )
                old_rebuild = client.rebuild_on_timeout
                old_timeout = client.timeout_ms
                client.rebuild_on_timeout = False
                client.timeout_ms = 5000
                try:
                    client.send_batch(batch)
                    reply = client.recv_batch(batch.session_id, batch.rpc_seq)
                    payload = None if reply is None else reply.to_dict()
                except Exception:
                    logger.warning("[CLEAR] fit query failed", exc_info=True)
                    payload = None
                finally:
                    client.rebuild_on_timeout = old_rebuild
                    client.timeout_ms = old_timeout
        if self.tp_size > 1:
            payload = self._sr_broadcast_obj(payload)
        if not isinstance(payload, dict):
            return None
        try:
            return ClearBatchReply.from_dict(payload)
        except Exception:
            logger.warning("[CLEAR] fit query reply was unreadable", exc_info=True)
            return None

    def _clear_send_control(self, control: dict):
        """Send one control RPC. Every rank allocates the same sequence first."""
        rpc_seq = self._sr_take_rpc_seq()
        payload = None
        if self.tp_size == 1 or self.tp_rank == 0:
            client = getattr(self, "sr_client", None)
            if client is not None:
                batch = ClearBatchRequest(
                    session_id=self.sr_session_id,
                    rpc_seq=rpc_seq,
                    action=ClearAction.CONTROL,
                    reqs=[],
                    protocol_version=CLEAR_PROTOCOL_VERSION,
                    spec_shape=local_spec_shape(getattr(self, "server_args", None)),
                    control=dict(control),
                )
                old_rebuild = client.rebuild_on_timeout
                old_timeout = client.timeout_ms
                client.rebuild_on_timeout = False
                client.timeout_ms = 5000
                try:
                    client.send_batch(batch)
                    reply = client.recv_batch(batch.session_id, batch.rpc_seq)
                    payload = None if reply is None else reply.to_dict()
                except Exception:
                    logger.warning("[CLEAR] control RPC failed", exc_info=True)
                    payload = None
                finally:
                    client.rebuild_on_timeout = old_rebuild
                    client.timeout_ms = old_timeout
        if self.tp_size > 1:
            payload = self._sr_broadcast_obj(payload)
        if not isinstance(payload, dict):
            return None
        try:
            return ClearBatchReply.from_dict(payload)
        except Exception:
            logger.warning("[CLEAR] control reply was unreadable", exc_info=True)
            return None

    def _clear_service_idle(self) -> None:
        """Drain one control op, then maybe one FIT. Both collectives include every rank."""
        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
            apply_fit_query,
            fit_query_due,
            mirror_fit_reply,
            mirror_fit_terminal,
            pop_control,
            publish_fit_status,
        )

        now = time.monotonic()
        control = None
        if self.tp_size == 1 or self.tp_rank == 0:
            control = pop_control(self)
        if self.tp_size > 1:
            control = self._sr_broadcast_obj(control)
        if isinstance(control, dict):
            reply = self._clear_send_control(control)
            if self.tp_size == 1 or self.tp_rank == 0:
                status = None if reply is None else getattr(reply, "fit_status", None)
                if isinstance(status, dict):
                    publish_fit_status(self, status)
        due = False
        if self.tp_size == 1 or self.tp_rank == 0:
            due = fit_query_due(self, now)
        if self.tp_size > 1:
            snapshot = (
                getattr(self, "_clear_fit_snapshot", None) if self.tp_rank == 0 else None
            )
            due, snapshot = self._sr_broadcast_obj((due, snapshot))
            if self.tp_rank != 0:
                mirror_fit_terminal(self, snapshot)
        if not due:
            return
        reply = self._clear_fit_query()
        if self.tp_size == 1 or self.tp_rank == 0:
            apply_fit_query(self, reply, now)
        else:
            mirror_fit_reply(self, reply)

    def _clear_fit_idle(self) -> None:
        self._clear_service_idle()

    @DynamicGradMode()
    def event_loop_normal_clear_tree_target(self):
        self._init_clear_tree_target()
        while True:
            recv_reqs = self.recv_requests()
            self.process_input_requests(recv_reqs)
            if self._engine_paused:
                continue

            batch = self.get_next_batch_to_run()
            self.cur_batch = batch

            if batch:
                is_extend = (
                    batch.forward_mode is not None and batch.forward_mode.is_extend()
                ) or getattr(batch, "is_extend_in_batch", False)

                if is_extend:
                    live = [
                        r for r in self._sr_select_reqs(batch) if not r.finished()
                    ]
                    gap_started = time.perf_counter()
                    inflight = (
                        self._sr_send(
                            SRAction.PREFILL, live, include_full_context=True
                        )
                        if live
                        else None
                    )
                    batch.draft_num_tokens = self.server_args.speculative_num_draft_tokens
                    try:
                        result = self.run_batch(batch)
                        self.process_batch_result(batch, result)
                    finally:
                        if inflight is not None:
                            try:
                                replies, pending = self._sr_recv(inflight)
                                still = [r for r in live if not r.finished()]
                                self._sr_apply_commit_acks(still, replies, pending)
                                self._sr_note_draft_prompt_lens(still, replies)
                                self._sr_maybe_align_chain_replies(
                                    still, replies, prefill=True
                                )
                                self._sr_attach_replies(still, replies)
                            finally:
                                from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                                    note_target_prefill,
                                )

                                note_target_prefill(
                                    getattr(inflight, "session_id", ""),
                                    getattr(inflight, "rpc_seq", 0),
                                    [getattr(req, "rid", "") for req in live],
                                    int(
                                        round(
                                            (time.perf_counter() - gap_started)
                                            * 1e6
                                        )
                                    ),
                                    self.tp_rank,
                                )
                elif skip_reason := self._sr_skip_draft_rpc(batch):
                    get_sr_round_metrics(self, "Target").note_skip(
                        skip_reason, batch.batch_size()
                    )
                    batch.draft_num_tokens = 1
                    result = self.run_batch(batch)
                    self.process_batch_result(batch, result)
                else:
                    self._clear_run_verify_round(batch)
            else:
                self.self_check_during_idle()
                idle_sr_round_metrics(self)
                self._clear_fit_idle()

            self.last_batch = batch
            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.self_check_during_busy()

    def _clear_run_layer_bench(self, path: str) -> None:
        """Run one local layer-forward grid, then return. Unset means unused."""
        import importlib.util

        spec = importlib.util.spec_from_file_location("clear_layer_bench", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"SGLANG_CLEAR_LAYER_BENCH cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.run(self)

    @DynamicGradMode()
    def event_loop_normal_clear_tree_draft(self) -> None:
        self._init_clear_tree_draft()
        bench = os.environ.get("SGLANG_CLEAR_LAYER_BENCH", "").strip()
        if bench:
            self._clear_run_layer_bench(bench)
            return
        while True:
            recv_reqs = self.recv_requests()
            self.process_input_requests(recv_reqs)
            packet = self._sr_recv_packet()
            if packet is not None:
                batch, mm = packet
                if self._sr_batch_is_stale(batch):
                    if self.tp_rank == 0:
                        logger.info(
                            "[OPT] Draft drop stale session=%s rpc_seq=%s",
                            batch.session_id,
                            batch.rpc_seq,
                        )
                else:
                    metrics = get_sr_round_metrics(self, "Draft")
                    measure = batch.action == ClearAction.STEP
                    last_session = self.sr_state.session_id
                    if last_session is not None and batch.session_id > last_session:
                        from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
                            on_external_event,
                        )
                        from sglang.srt.speculative.standalone_remote.sr_round_metrics import (
                            flush_sr_round_metrics,
                        )

                        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                            run_deferred_close,
                        )

                        flush_sr_round_metrics(self, "session_reset")
                        # A detached close belongs to the old session's state.
                        run_deferred_close(self)
                        on_external_event(self, batch)
                    timing = False
                    with draft_step_timing(
                        self,
                        batch,
                        measure and getattr(self, "_clear_draft_phase_timing", False),
                    ) as phase_timing:
                        def _work(counts):
                            nonlocal timing
                            # Sync stays outside round(), after active is cleared.
                            timing = bool(getattr(metrics, "active", False))
                            from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                                mark_post,
                                mark_send,
                                note_packet,
                                note_w_cpg_reply,
                            )

                            if self.tp_rank == 0:
                                from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
                                    ingest_verify_samples,
                                )

                                ingest_verify_samples(
                                    getattr(batch, "verify_samples", None)
                                )
                            note_packet(self, batch)
                            reply = None
                            reply_completed = False
                            try:
                                round_start = time.perf_counter()
                                if not supported_clear_protocol(batch.protocol_version):
                                    reply = protocol_mismatch_reply(batch)
                                    self._sr_note_handled(batch)
                                elif self._clear_spec_shape_rejected(batch):
                                    reply = clear_batch_reply(
                                        self._sr_spec_shape_mismatch_reply(batch)
                                    )
                                    if batch.action == ClearAction.CONTROL:
                                        from sglang.srt.speculative.clear_tree_remote.clear_tree_fit import (
                                            control_shape_status,
                                        )

                                        status = control_shape_status(batch)
                                        if status is not None:
                                            reply.fit_status = status
                                    self._sr_note_handled(batch)
                                else:
                                    reply = self._clear_handle_batch_impl(batch, mm)
                                valid_reply = (
                                    batch.action == ClearAction.STEP
                                    and supported_clear_protocol(batch.protocol_version)
                                    and supported_clear_protocol(reply.protocol_version)
                                    and reply.session_id == batch.session_id
                                    and reply.rpc_seq == batch.rpc_seq
                                    and bool(reply.reqs)
                                    and len(reply.reqs) == len(batch.reqs)
                                    and all(
                                        getattr(item.status, "value", item.status)
                                        in {"ok", "empty", "idempotent"}
                                        and getattr(item, "reason", None)
                                        != "commit_incomplete"
                                        for item in reply.reqs
                                    )
                                )
                                if (
                                    (self.tp_size == 1 or self.tp_rank == 0)
                                    and self.sr_server is not None
                                    and batch.action not in (ClearAction.FINISH, ClearAction.ABORT)
                                ):
                                    if batch.action == ClearAction.STEP:
                                        dump_tree_reply(reply)
                                    with metrics.phase("reply_send"):
                                        self.sr_server.send_batch(reply)
                                    if phase_timing is not None:
                                        phase_timing.reply_sent = (
                                            self.sr_server._last_identity is not None
                                        )
                                    reply_completed = (
                                        valid_reply
                                        and getattr(self.sr_server, "_last_identity", None) is not None
                                    )
                                elif self.tp_size > 1 and self.tp_rank != 0:
                                    # This rank follows the successfully built
                                    # reply; only rank 0 owns the transport.
                                    reply_completed = valid_reply
                                if batch.action == ClearAction.STEP:
                                    mark_send(self)
                                if measure and getattr(metrics, "active", False):
                                    # Reply path is done, whether or not this rank sent.
                                    # A failed send skips this stamp.
                                    counts["opt_pre_reply_us"] += int(
                                        (time.perf_counter() - round_start) * 1e6
                                    )
                                    host = getattr(metrics, "_round_host", None)
                                    ingest = 0.0 if host is None else host["opt_ingest"]
                                    grow = 0.0 if host is None else host["opt_grow"]
                                    metrics.add_host(
                                        "opt_other",
                                        opt_other_seconds(
                                            time.perf_counter() - round_start,
                                            ingest,
                                            grow,
                                        ),
                                    )
                            finally:
                                if (
                                    self.tp_rank == 0
                                    and measure
                                    and getattr(self, "_clear_w_cpg", None) is not None
                                ):
                                    note_w_cpg_reply(self, batch, reply, reply_completed)
                                if (
                                    getattr(self, "_clear_learning_pending", None)
                                    is not None
                                ):
                                    from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
                                        settle_round_learning_reply,
                                    )

                                    settle_round_learning_reply(
                                        self, batch, reply, reply_completed
                                    )
                                if phase_timing is not None:
                                    phase_timing.post_reply = True
                                # Still inside round(), so a full-window clear
                                # cannot move these adds into the next window.
                                jobs = self._opt_deferred
                                self._opt_deferred = []
                                defer_drain = bool(
                                    getattr(self, "_opt_defer_layer_drain", False)
                                )
                                self._opt_defer_layer_drain = False
                                if jobs:
                                    started = time.perf_counter()
                                    try:
                                        forward_deferred_final_layers(self, jobs)
                                    finally:
                                        counts["opt_post_reply_us"] += int(
                                            (time.perf_counter() - started) * 1e6
                                        )
                                drain_deferred_layer_events(
                                    self,
                                    metrics,
                                    defer_drain=defer_drain,
                                    jobs=jobs,
                                )
                                # The previous round's accounting runs here,
                                # after the reply, so the Target never waits for
                                # it. It runs before the post step, which reads
                                # the prices it updates, and also when the reply
                                # failed.
                                from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                                    run_deferred_close,
                                )

                                run_deferred_close(self)
                                if reply_completed and sys.exc_info()[0] is None:
                                    from sglang.srt.speculative.clear_tree_remote.clear_tree_replay import (
                                        run_post_reply,
                                    )

                                    run_post_reply(self)
                                if batch.action == ClearAction.STEP:
                                    mark_post(self)

                        try:
                            run_opt_draft_round(metrics, measure, _work)
                        finally:
                            if timing:
                                with draft_host_timing(
                                    "draft_device_sync_host_us", stage="step_end"
                                ):
                                    torch.get_device_module(self.device).synchronize()
                self.last_batch = None
                self._sr_resume_http_reqs()
                self._sr_poll_deferred_finishes()
                continue
            self._sr_cleanup_stale_drafts()
            self._sr_poll_deferred_finishes()
            self._sr_run_http_batch()
            from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
                note_idle,
            )

            note_idle(self)
            idle_sr_round_metrics(self)
