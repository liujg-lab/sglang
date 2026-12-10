"""CUDA-graph capture for CLEAR_TREE_REMOTE.

The shared runner asks ``SpeculativeAlgorithm.graph_capture_delegate`` and
then calls these methods. It does not read ClearTree fields itself.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import MutableMapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Optional

logger = logging.getLogger(__name__)

_draft_timing = ContextVar("clear_tree_draft_timing", default=None)
_no_timing = nullcontext()
_missing = object()


@contextmanager
def draft_step_timing(scheduler, batch, enabled):
    if not enabled:
        yield None
        return

    import torch

    device = torch.get_device_module(scheduler.device)
    timing = _DraftPhaseTiming(device, scheduler.device)
    token = _draft_timing.set(timing)
    try:
        yield timing
    finally:
        _draft_timing.reset(token)
        if getattr(scheduler, "_sr_device_poisoned", False):
            timing.events.clear()
        else:
            timing.read_events()
        logger.info(
            "[CLEAR ledger d_timing] %s",
            json.dumps(
                {
                    "session_id": batch.session_id,
                    "rpc_seq": batch.rpc_seq,
                    "tp_rank": scheduler.tp_rank,
                    "reply_sent": timing.reply_sent,
                    "samples": timing.samples,
                },
                separators=(",", ":"),
            ),
        )


def draft_host_timing(metric, **fields):
    timing = _draft_timing.get()
    if timing is None:
        return _no_timing
    return timing.host(metric, timing.sample(fields))


def draft_cuda_timing(metric, **fields):
    timing = _draft_timing.get()
    if timing is None:
        return _no_timing
    return timing.cuda(metric, timing.sample(fields))


def draft_graph_timing(scheduler, phase, batch_size, layer=None):
    timing = _draft_timing.get()
    if timing is None:
        return _no_timing
    worker = getattr(scheduler, "model_worker", None)
    runner = getattr(getattr(worker, "model_runner", None), "graph_runner", None)
    if runner is None:
        return _no_timing

    def replay(*args, **kwargs):
        timing.launch_id += 1
        sample = timing.sample(
            {"phase": phase, "b": batch_size, "launch_id": timing.launch_id}
        )
        if layer is not None:
            sample["layer"] = layer
        original_prepare = runner.replay_prepare

        def prepare(*args, **kwargs):
            with timing.host("graph_prepare_host_us", sample):
                return original_prepare(*args, **kwargs)

        with _graph_override(runner, "replay_prepare", prepare), _graph_override(
            runner, "graphs", _TimedGraphs(runner.graphs, runner, timing, sample)
        ):
            return original_replay(*args, **kwargs)

    original_replay = runner.replay
    return _graph_override(runner, "replay", replay)


@contextmanager
def _graph_override(runner, name, value):
    previous = vars(runner).get(name, _missing)
    setattr(runner, name, value)
    try:
        yield
    finally:
        if previous is _missing:
            delattr(runner, name)
        else:
            setattr(runner, name, previous)


class _TimedGraphs(MutableMapping):
    def __init__(self, graphs, runner, timing, sample):
        self.graphs = graphs
        self.runner = runner
        self.timing = timing
        self.sample = sample

    def __getitem__(self, key):
        return _TimedReplay(
            self.graphs[key], key, self.runner, self.timing, self.sample
        )

    def __setitem__(self, key, graph):
        self.graphs[key] = graph

    def __delitem__(self, key):
        del self.graphs[key]

    def __iter__(self):
        return iter(self.graphs)

    def __len__(self):
        return len(self.graphs)

    def __contains__(self, key):
        return key in self.graphs


class _TimedReplay:
    def __init__(self, graph, key, runner, timing, sample):
        self.graph = graph
        self.key = key
        self.runner = runner
        self.timing = timing
        self.sample = sample

    def replay(self):
        self.sample.update(graph_key=self.key, graph_b=self.runner.bs)
        with self.timing.cuda("graph_replay_event_us", self.sample), self.timing.host(
            "graph_replay_host_us", self.sample
        ):
            return self.graph.replay()


class _DraftPhaseTiming:
    def __init__(self, device, device_index):
        self.device = device
        self.device_index = device_index
        self.samples = []
        self.events = []
        self.post_reply = False
        self.reply_sent = False
        self.launch_id = 0

    def sample(self, fields):
        sample = {"post_reply": self.post_reply, **fields}
        self.samples.append(sample)
        return sample

    @contextmanager
    def host(self, metric, sample):
        started = time.perf_counter_ns()
        try:
            yield
        finally:
            sample[metric] = (time.perf_counter_ns() - started) // 1000

    @contextmanager
    def cuda(self, metric, sample):
        sample[metric] = None
        try:
            stream = self.device.current_stream(self.device_index)
            start = self.device.Event(enable_timing=True)
            end = self.device.Event(enable_timing=True)
            start.record(stream)
        except Exception:
            start = None

        yield
        if start is None:
            return
        try:
            end.record(stream)
        except Exception:
            return
        self.events.append((sample, metric, start, end))

    def read_events(self):
        for sample, metric, start, end in self.events:
            try:
                if end.query():
                    sample[metric] = int(round(start.elapsed_time(end) * 1000))
            except Exception:
                continue
        self.events.clear()


def _capture_mask(runner, num_tokens: int, query_width: int):
    """Synthetic all-visible mask for this bs/G, retained for graph lifetime.

    Shared input buffers are sized using the layer width, which can be
    smaller than a K+1 bonus graph. Capture metadata reads
    ``bs * G * (seq_len_fill_value + G)`` entries even when the shared mask
    was allocated with fewer. Keep any replacement on the runner rather
    than letting capture refer to a temporary allocation.
    """
    required = int(num_tokens) * (int(runner.seq_len_fill_value) + int(query_width))
    mask = runner.buffers.custom_mask
    if mask.numel() >= required:
        return mask[:required]
    import torch

    masks = getattr(runner, "_clear_tree_capture_masks", None)
    if masks is None:
        masks = {}
        runner._clear_tree_capture_masks = masks
    if required not in masks:
        masks[required] = torch.ones(required, dtype=mask.dtype, device=mask.device)
    return masks[required]


class ClearTreeGraphCapture:
    log_tag = "[ClearTree CudaGraph]"

    @staticmethod
    def dual_ntpb_options(server_args) -> list:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            capture_ntpb,
        )

        return capture_ntpb(getattr(server_args, "clear_tree_role", None))

    @staticmethod
    def draft_buffer_tokens(server_args) -> Optional[int]:
        """Keep max K + 1 draft capacity; target keeps its verify capacity."""
        if getattr(server_args, "clear_tree_role", None) != "draft":
            return None
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            BONUS_NTPBS,
        )

        return max(BONUS_NTPBS)

    @staticmethod
    def capture_extra_keys(server_args, ntpb) -> list:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
            opt_draft_capture_extra_keys,
        )

        return opt_draft_capture_extra_keys(server_args, ntpb)

    @staticmethod
    def replay_graph_extra(server_args, forward_batch):
        if getattr(server_args, "clear_tree_role", None) != "draft":
            return None
        if not forward_batch.forward_mode.is_target_verify():
            return None
        from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
            opt_bonus_graph_extra,
        )

        return opt_bonus_graph_extra(forward_batch.spec_info)

    @staticmethod
    def bonus_ntpbs_for_capture(server_args) -> list:
        """No bs=1-only extras: bonus widths are already in ``dual_ntpb_options``.

        The shared runner treats this supplemental list as unconditionally
        bs=1-only. ClearTree captures bonus graphs at every batch size that
        fits the ordinary token buffers instead.
        """
        return []

    @staticmethod
    def is_draft(server_args) -> bool:
        return getattr(server_args, "clear_tree_role", None) == "draft"

    @staticmethod
    def records_later_cuda_shapes(server_args, model, attn_backend) -> bool:
        if getattr(server_args, "clear_tree_role", None) != "target":
            return False
        from sglang.srt.speculative.clear_tree_remote.clear_tree_attention import (
            is_direct_triton_backend,
        )

        # Inspect the actual model without importing CUDA model code for
        # configurations that are not eligible for the workaround.
        model_type = type(model)
        return (
            model_type.__module__ == "sglang.srt.models.qwen3"
            and model_type.__name__ == "Qwen3ForCausalLM"
            and is_direct_triton_backend(attn_backend)
        )

    @staticmethod
    def owns_verify_capture(server_args) -> bool:
        return getattr(server_args, "clear_tree_role", None) in ("target", "draft")

    @staticmethod
    def layer_verify_graph_matches(spec_info, actual_ntpb: int) -> bool:
        from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
            opt_layer_verify_graph_matches,
        )

        return opt_layer_verify_graph_matches(spec_info, actual_ntpb)

    @staticmethod
    def capture_verify_spec(runner, num_tokens: int, ntpb_override, uses_dual: bool):
        """Spec info recorded into one TARGET_VERIFY graph, or None for DECODE."""
        server_args = runner.model_runner.server_args
        role = getattr(server_args, "clear_tree_role", None)
        draft_token_num = (
            ntpb_override if ntpb_override is not None else runner.num_tokens_per_bs
        )
        if uses_dual and draft_token_num == 1:
            return None
        if role not in ("target", "draft"):
            return None
        if role == "target":
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
            from sglang.srt.speculative.clear_tree_remote.clear_tree_attention import (
                ClearTreeTargetVerifyMetadata,
            )
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            spec_info = EagleVerifyInput(
                draft_token=None,
                custom_mask=runner.buffers.custom_mask,
                positions=None,
                retrive_index=None,
                retrive_next_token=None,
                retrive_next_sibling=None,
                retrive_cum_len=None,
                spec_steps=int(server_args.clear_tree_max_depth),
                topk=max(int(server_args.speculative_eagle_topk or 2), 2),
                draft_token_num=int(draft_token_num),
                capture_hidden_mode=CaptureHiddenMode.FULL,
                seq_lens_sum=None,
                seq_lens_cpu=None,
            )
            spec_info.target_verify_attention = ClearTreeTargetVerifyMetadata(
                draft_token_num, raw_bs=0, capture_max_tokens=runner.max_num_token
            )
            return spec_info
        if role != "draft":
            return None
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.speculative.clear_tree_remote.clear_tree_attention import (
            capture_attention,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
            bonus_prediction_enabled,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_forward import (
            ClearLayerSpec,
        )
        from sglang.srt.speculative.clear_tree_remote.clear_tree_width import (
            BONUS_NTPBS,
            LAYER_WIDTHS,
        )

        query_width = int(draft_token_num)
        allowed = {int(width) for width in LAYER_WIDTHS}
        if bonus_prediction_enabled():
            allowed.update(int(width) for width in BONUS_NTPBS)
        if query_width not in allowed:
            raise RuntimeError(
                f"CLEAR_TREE_REMOTE draft TARGET_VERIFY graph ntpb {query_width} "
                f"is not a layer width {LAYER_WIDTHS} or a bonus width {BONUS_NTPBS}"
            )
        spec_info = ClearLayerSpec(
            custom_mask=_capture_mask(runner, num_tokens, query_width),
            positions=runner.buffers.positions[:num_tokens],
            draft_token_num=query_width,
            num_tokens_per_req=query_width,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            apply_prefix_custom_mask=True,
            is_bonus=False,
        )
        capture_bs = num_tokens // query_width if query_width else 0
        spec_info.target_verify_attention = capture_attention(
            runner.model_runner, query_width, capture_bs
        )
        return spec_info
