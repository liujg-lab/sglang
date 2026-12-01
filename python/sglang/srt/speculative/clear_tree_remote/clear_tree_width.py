"""Flat layer width and tau verify count for one ClearTree round.

Batch size 1 starts at width 8 and verify count 16. Every other batch starts
at width 4 and verify count 8. A replay switch stores a width replacement
here. ``SGLANG_CLEAR_INIT_W`` replaces the flat starting width and
``SGLANG_CLEAR_FREEZE_W`` keeps the served width fixed (Draft ablations).
This module does not import the ledger.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

DEFAULT_WIDTHS = (2, 4, 8, 16, 32, 64)
DEFAULT_KS = (2, 4, 8, 16, 32, 64)

# Lists, not tuples: startup replaces their contents in place, so modules
# that already imported these names keep seeing the configured values.
LAYER_WIDTHS = [2, 4, 8, 16, 32, 64]
CANDIDATE_WIDTHS = [2, 4, 8, 16, 32, 64]
BONUS_NTPBS = [3, 5, 9, 17, 33, 65]
VERIFY_KS = [2, 4, 8, 16, 32, 64]
TARGET_CAPACITY = 65
DRAFT_CAPACITY = 64

# Keyed by (batch bucket, KV bucket). A None KV bucket is the batch-only key.
_persistent_w: Dict[tuple, int] = {}


def reset_persistent_widths() -> None:
    _persistent_w.clear()


def _width_key(bucket: int, kv: Optional[int]) -> tuple:
    return (int(bucket), None if kv is None else int(kv))


def assign_persistent_width(bucket: int, width: int, kv: Optional[int] = None) -> None:
    _persistent_w[_width_key(bucket, kv)] = int(width)


def flat_width(batch_size: int) -> int:
    """Layer width. One request uses 8; every larger batch uses 4."""
    return 8 if int(batch_size) == 1 else 4


def flat_k(batch_size: int) -> int:
    """Verify count on tau. One request uses 16; every larger batch uses 8."""
    return 16 if int(batch_size) == 1 else 8


def layer_width_supported(n: int) -> bool:
    """True when ``n`` is a configured draft layer graph width."""
    try:
        width = int(n)
    except (TypeError, ValueError):
        return False
    return width in LAYER_WIDTHS


def _normalize_tiers(values: Sequence[int], *, name: str) -> list:
    """Unique integers >= 2, ascending. A string is not a list of tiers."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a list of integers >= 2, got {values!r}.")
    found = []
    seen = set()
    for item in values:
        try:
            tier = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} values must be integers >= 2, got {item!r}."
            ) from exc
        if tier < 2:
            raise ValueError(f"{name} values must be integers >= 2, got {tier}.")
        if tier in seen:
            continue
        seen.add(tier)
        found.append(tier)
    if not found:
        raise ValueError(f"{name} must contain at least one integer >= 2.")
    found.sort()
    return found


def install_candidates(
    widths: Optional[Sequence[int]], ks: Optional[Sequence[int]]
) -> tuple:
    """Install W and K candidates and the buffer capacities they require.

    ``None`` uses the default tier list. The returned lists are ascending.
    """
    global TARGET_CAPACITY, DRAFT_CAPACITY
    width_list = (
        list(DEFAULT_WIDTHS)
        if widths is None
        else _normalize_tiers(widths, name="--clear-tree-widths")
    )
    k_list = (
        list(DEFAULT_KS) if ks is None else _normalize_tiers(ks, name="--clear-tree-ks")
    )
    LAYER_WIDTHS[:] = width_list
    CANDIDATE_WIDTHS[:] = width_list
    BONUS_NTPBS[:] = [item + 1 for item in k_list]
    VERIFY_KS[:] = k_list
    DRAFT_CAPACITY = max(width_list)
    TARGET_CAPACITY = max(k_list) + 1
    return list(width_list), list(k_list)


def capture_ntpb(role: Optional[str]) -> list:
    """Graph widths for this role, widest first, including the 1-token decode graph."""
    if role == "target":
        return sorted({int(k) + 1 for k in VERIFY_KS} | {1}, reverse=True)
    if role == "draft":
        from sglang.srt.speculative.clear_tree_remote.clear_tree_config import (
            bonus_prediction_enabled,
        )

        widths = {int(width) for width in LAYER_WIDTHS} | {1}
        if bonus_prediction_enabled():
            widths.update(int(width) for width in BONUS_NTPBS)
        return sorted(widths, reverse=True)
    return [1]


def bonus_ntpbs() -> tuple:
    """Draft bonus graphs, widest first. Each holds K verified tokens plus one."""
    return tuple(sorted((int(width) for width in BONUS_NTPBS), reverse=True))


def batch_bucket(batch_size: int) -> int:
    """Replay state is shared inside 1, 2–4, and 5 or more."""
    size = max(int(batch_size), 1)
    if size == 1:
        return 1
    if size <= 4:
        return 2
    return 5


def served_width_frozen() -> bool:
    """``SGLANG_CLEAR_FREEZE_W=1`` keeps the served width for the whole run.

    No narrow probe, superset build, width pairing, switch or replay hold.
    Online stop and online K are unchanged. Default off.
    """
    value = os.environ.get("SGLANG_CLEAR_FREEZE_W", "")
    return value.strip().lower() in {"1", "true", "yes", "y"}


def initial_served_width() -> Optional[int]:
    """``SGLANG_CLEAR_INIT_W``: starting served width for every key, or None.

    None keeps the flat table. Startup checks that the value is a candidate.
    """
    raw = os.environ.get("SGLANG_CLEAR_INIT_W", "").strip()
    if not raw:
        return None
    return int(raw)


def persistent_width(batch_size: int, kv: Optional[int] = None) -> int:
    """Width served after a replay switch, else the initial width.

    The initial width is ``SGLANG_CLEAR_INIT_W`` when set, else the flat table.
    ``kv`` is the round's KV bucket. None reads the batch-only key.
    """
    key = _width_key(batch_bucket(batch_size), kv)
    if key in _persistent_w:
        return int(_persistent_w[key])
    initial = initial_served_width()
    if initial is not None:
        return int(initial)
    return flat_width(batch_size)


def _next_wider(width: int) -> Optional[int]:
    """Next configured candidate above ``width``, or None at the widest."""
    wider = [int(item) for item in CANDIDATE_WIDTHS if int(item) > int(width)]
    if not wider:
        return None
    return min(wider)


def _next_narrower(width: int) -> Optional[int]:
    """Next configured candidate below ``width``, or None at the narrowest."""
    narrower = [int(item) for item in CANDIDATE_WIDTHS if int(item) < int(width)]
    if not narrower:
        return None
    return max(narrower)
