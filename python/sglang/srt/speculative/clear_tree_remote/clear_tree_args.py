"""Argument checks for CLEAR_TREE_REMOTE.

Kept separate from ``ServerArgs`` so the rules can run without importing the
server module.
"""

from __future__ import annotations

import logging
import os

from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
    ClearTreeConfig,
    top1_ema_p_init,
    top1_ema_trace_rounds,
    width_child_gain_enabled,
    width_child_trace_rounds,
    width_paired_gain_enabled,
)

logger = logging.getLogger(__name__)


def _check_served_width_env(installed_widths, width_mod, max_depth=None) -> None:
    """Reject a bad ``SGLANG_CLEAR_INIT_W``, price scale or fixed depth.

    With ``max_depth``, a fixed depth above ``max_depth - 1`` is rejected too:
    the trees could not reach it. The removed ``SGLANG_CLEAR_GROW_WHOLE_BATCH``
    is rejected at any value, so an old script cannot think it chose a rule.
    Stop-rule switches must be a known on or off value; ``on`` or a typo
    would otherwise run the default.
    The SMART comparison rule (``SGLANG_CLEAR_SMART``) is checked last, by
    ``clear_tree_smart.check_smart_env``.

    This runs in ``ServerArgs.__post_init__``, before logging is configured,
    so the switches are logged by the Draft scheduler, not here.
    """
    try:
        initial = width_mod.initial_served_width()
    except ValueError as exc:
        raise ValueError(
            "SGLANG_CLEAR_INIT_W must be an integer width from --clear-tree-widths."
        ) from exc
    if initial is not None and initial not in installed_widths:
        raise ValueError(
            f"SGLANG_CLEAR_INIT_W={initial} is not in --clear-tree-widths "
            f"{list(installed_widths)}."
        )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
        REMOVED_WHOLE_BATCH_ENV,
        STOP_RULE_SWITCHES,
        SWITCH_OFF,
        SWITCH_ON,
        fixed_depth_from_env,
        group_select,
        locked_k_from_env,
        price_scale,
        stop_at_preset_k,
    )

    if REMOVED_WHOLE_BATCH_ENV in os.environ:
        raise ValueError(
            f"{REMOVED_WHOLE_BATCH_ENV} was removed: the whole batch now grows "
            "or stops together by default. Unset it; set "
            "SGLANG_CLEAR_GROUP_SELECT=1 for the subgroup ablation."
        )
    for name in STOP_RULE_SWITCHES:
        raw = os.environ.get(name)
        if raw is not None and raw.strip().lower() not in SWITCH_ON | SWITCH_OFF:
            raise ValueError(
                f"{name}={raw!r} is not a switch value: use 1/true/yes/y to turn "
                "it on, or 0/false/no/n (or leave it unset) to keep it off."
            )
    try:
        price_scale()
    except ValueError as exc:
        raise ValueError(
            "SGLANG_CLEAR_PRICE_SCALE must be a finite number above 0."
        ) from exc
    try:
        fixed = fixed_depth_from_env()
    except ValueError as exc:
        raise ValueError(
            "SGLANG_CLEAR_FIXED_DEPTH must be an integer depth >= 1."
        ) from exc
    if fixed is not None and max_depth is not None and fixed > int(max_depth) - 1:
        raise ValueError(
            f"SGLANG_CLEAR_FIXED_DEPTH={fixed} exceeds --clear-tree-max-depth "
            f"{int(max_depth)} minus 1."
        )
    # A fixed depth skips the stop rule, so these two would log but do nothing.
    if fixed is not None and (stop_at_preset_k() or group_select()):
        raise ValueError(
            "SGLANG_CLEAR_FIXED_DEPTH cannot be combined with "
            "SGLANG_CLEAR_STOP_PRESET_K or SGLANG_CLEAR_GROUP_SELECT: "
            "a fixed depth skips the stop rule they change."
        )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_smart import (
        check_smart_env,
        smart_enabled,
    )

    check_smart_env()
    for on, switch in (
        (width_paired_gain_enabled(), "SGLANG_CLEAR_W_PGC"),
        (width_child_gain_enabled(), "SGLANG_CLEAR_W_CPG"),
    ):
        if not on:
            continue
        from sglang.srt.speculative.clear_tree_remote.clear_tree_ledger import (
            ledger_enabled,
        )

        if not ledger_enabled():
            raise ValueError(f"{switch} requires SGLANG_CLEAR_LEDGER=1.")
        for enabled, name in (
            (locked_k_from_env() is not None, "SGLANG_CLEAR_LOCK_K"),
            (fixed is not None, "SGLANG_CLEAR_FIXED_DEPTH"),
            (smart_enabled(), "SGLANG_CLEAR_SMART"),
        ):
            if enabled:
                raise ValueError(f"{switch} cannot be combined with {name}.")
    top1_ema_p_init()
    top1_ema_trace_rounds()
    width_child_trace_rounds()


def ablation_switch_line() -> str:
    """One line naming the Draft ablation switches, for the scheduler log."""
    from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width_mod
    from sglang.srt.speculative.clear_tree_remote.clear_tree_policy import (
        fixed_depth_from_env,
        group_select,
        price_scale,
        stop_at_preset_k,
    )
    from sglang.srt.speculative.clear_tree_remote.clear_tree_smart import (
        smart_enabled,
    )

    initial = width_mod.initial_served_width()
    fixed = fixed_depth_from_env()
    if smart_enabled():
        stop = "smart"
    elif stop_at_preset_k():
        stop = "preset_k"
    else:
        stop = "joint"
    if smart_enabled():
        # SMART judges each tree on its own.
        group = "per_tree"
    else:
        group = "select" if group_select() else "whole_batch"
    return (
        "[CLEAR] ablation switches "
        f"frozen={width_mod.served_width_frozen()} "
        f"init={'flat' if initial is None else initial} "
        f"stop={stop} "
        f"group={group} "
        f"rho={price_scale()} "
        f"depth={'online' if fixed is None else fixed}"
    )


def apply_clear_tree_settings(server_args, *, on_npu: bool) -> None:
    """Check ClearTree flags and turn off overlap, mixed chunk, and co-located draft.

    ``--clear-tree-width`` stays the wire width shared by the two roles.
    ``--clear-tree-widths`` and ``--clear-tree-ks`` are the candidate tiers.
    Omitted lists are 2, 4, 8, 16, 32, 64.
    ``--speculative-num-draft-tokens`` is buffer capacity, not the per-round
    length: Target holds the longest verify graph (max K + 1) and Draft holds
    the widest layer (max W). An omitted value is filled with that capacity;
    an explicit value must already equal it.
    ``--clear-tree-max-depth`` defaults to 10 and includes the seed layer.
    Omitted ``--speculative-num-steps`` follows that depth; an explicit value
    must already equal it.
    """
    server_args.disable_overlap_schedule = True
    server_args.enable_mixed_chunk = False
    if server_args.max_running_requests is None:
        server_args.max_running_requests = 48
        logger.warning(
            "Max running requests is reset to 48 for CLEAR_TREE_REMOTE. "
            "You can override this by explicitly setting --max-running-requests."
        )
    if server_args.clear_tree_role not in ("target", "draft"):
        raise ValueError("CLEAR_TREE_REMOTE requires --clear-tree-role {target|draft}.")
    if (
        server_args.clear_tree_role == "draft"
        and int(getattr(server_args, "tp_size", 1) or 1) > 1
    ):
        raise ValueError(
            "CLEAR_TREE_REMOTE draft does not support tp_size > 1; "
            "the verify ledger is rank 0 only."
        )
    if (
        server_args.speculative_verify_mode == "rpd"
        and server_args.clear_tree_role != "target"
    ):
        raise ValueError(
            "CLEAR_TREE_REMOTE accepts --speculative-verify-mode rpd only on the target."
        )
    if server_args.clear_tree_width is None:
        raise ValueError("CLEAR_TREE_REMOTE requires --clear-tree-width.")
    if server_args.clear_tree_max_depth is None:
        server_args.clear_tree_max_depth = 10
    from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width_mod

    installed_widths, installed_ks = width_mod.install_candidates(
        getattr(server_args, "clear_tree_widths", None),
        getattr(server_args, "clear_tree_ks", None),
    )
    server_args.clear_tree_widths = installed_widths
    server_args.clear_tree_ks = installed_ks
    missing_widths = [item for item in (4, 8) if item not in installed_widths]
    missing_ks = [item for item in (8, 16) if item not in installed_ks]
    if missing_widths or missing_ks:
        raise ValueError(
            "CLEAR_TREE_REMOTE flat table needs widths 4 and 8 and verify "
            f"counts 8 and 16; missing widths {missing_widths or 'none'} "
            f"and verify counts {missing_ks or 'none'}."
        )
    if server_args.clear_tree_role == "draft":
        _check_served_width_env(
            installed_widths, width_mod, int(server_args.clear_tree_max_depth)
        )
    width = int(server_args.clear_tree_width)
    depth = int(server_args.clear_tree_max_depth)
    role = server_args.clear_tree_role
    expected_draft_tokens = (
        width_mod.TARGET_CAPACITY if role == "target" else width_mod.DRAFT_CAPACITY
    )
    if server_args.speculative_num_draft_tokens is None:
        server_args.speculative_num_draft_tokens = expected_draft_tokens
    elif int(server_args.speculative_num_draft_tokens) != expected_draft_tokens:
        if role == "target":
            raise ValueError(
                "CLEAR_TREE_REMOTE target requires --speculative-num-draft-tokens "
                f"to equal the verify capacity {expected_draft_tokens}."
            )
        raise ValueError(
            "CLEAR_TREE_REMOTE draft requires --speculative-num-draft-tokens "
            f"to equal the layer capacity {expected_draft_tokens}."
        )
    if server_args.speculative_num_steps is None:
        server_args.speculative_num_steps = depth
    elif int(server_args.speculative_num_steps) != depth:
        raise ValueError(
            "CLEAR_TREE_REMOTE requires --speculative-num-steps to equal "
            f"--clear-tree-max-depth ({depth})."
        )
    ClearTreeConfig(
        width=int(server_args.clear_tree_width),
        tau=float(server_args.clear_tree_tau),
        max_depth=int(server_args.clear_tree_max_depth),
    )
    server_args.remote_spec_shape = (width, depth, width)
    page = int(server_args.page_size or 1)
    if on_npu:
        expected_page, where = 128, "NPU"
    else:
        expected_page, where = 1, "CUDA"
    if page != expected_page:
        raise ValueError(
            f"CLEAR_TREE_REMOTE on {where} requires --page-size {expected_page}, "
            f"got {page}."
        )
    tree_topk = max(int(server_args.clear_tree_width), 2)
    if server_args.speculative_eagle_topk not in (None, tree_topk):
        logger.warning(
            "speculative_eagle_topk is set to %s so NPU tree verify keeps "
            "topk greater than 1. It is not the verify count.",
            tree_topk,
        )
    server_args.speculative_eagle_topk = tree_topk
    logger.warning(
        "The overlap scheduler and mixed chunked prefill are disabled "
        "because of using CLEAR_TREE_REMOTE speculative decoding."
    )


def install_process_settings(server_args) -> None:
    """Install the W and K candidates in this process from settled server args.

    ``apply_clear_tree_settings`` runs in the launcher. A spawned scheduler
    starts with the default candidate lists, so the served width could step
    past ``--clear-tree-widths`` and outgrow the layer buffers. This runs in
    every scheduler before the model and its graphs are built.
    """
    from sglang.srt.speculative.clear_tree_remote import clear_tree_width as width_mod

    width_mod.install_candidates(
        getattr(server_args, "clear_tree_widths", None),
        getattr(server_args, "clear_tree_ks", None),
    )
    role = getattr(server_args, "clear_tree_role", None)
    if role not in ("target", "draft"):
        return
    expected = (
        width_mod.TARGET_CAPACITY if role == "target" else width_mod.DRAFT_CAPACITY
    )
    actual = getattr(server_args, "speculative_num_draft_tokens", None)
    if actual is None or int(actual) != int(expected):
        raise RuntimeError(
            f"CLEAR_TREE_REMOTE {role} scheduler: --speculative-num-draft-tokens "
            f"{actual} != capacity {expected} of widths "
            f"{list(width_mod.CANDIDATE_WIDTHS)} and verify counts "
            f"{list(width_mod.VERIFY_KS)}."
        )
