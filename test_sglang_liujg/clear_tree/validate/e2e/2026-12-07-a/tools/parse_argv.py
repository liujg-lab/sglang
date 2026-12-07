#!/usr/bin/env python3
"""Parse a ClearTree server argv and print the resolved settings.

Does not start a server. This session's target is CUDA, so ``on_npu`` follows
``--device``: only ``npu`` is true. The skill copy forces an NPU target and
would reject this session's page size of 1.
"""

from __future__ import annotations

import argparse
import sys


def flag(argv: list[str], name: str) -> str | None:
    for index, item in enumerate(argv):
        if item == name and index + 1 < len(argv):
            return argv[index + 1]
        prefix = name + "="
        if item.startswith(prefix):
            return item[len(prefix) :]
    return None


def comma(values) -> str:
    if not values:
        return ""
    return ",".join(str(item) for item in values)


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit(
            "usage: parse_argv.py --role {draft|target} -- <server argv>"
        )
    cut = sys.argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("draft", "target"))
    args = parser.parse_args(sys.argv[1:cut])
    server_argv = sys.argv[cut + 1 :]
    given = flag(server_argv, "--clear-tree-role")
    if given is not None and given != args.role:
        raise SystemExit(f"role flag is {args.role}, argv role is {given}")
    device = flag(server_argv, "--device") or "cuda"
    on_npu = device == "npu"
    from sglang.srt.server_args import ServerArgs, prepare_server_args
    from sglang.srt.speculative.clear_tree_remote.clear_tree_args import (
        apply_clear_tree_settings,
    )

    def apply_for_role(server_args) -> None:
        apply_clear_tree_settings(server_args, on_npu=on_npu)

    ServerArgs._handle_clear_tree_remote = apply_for_role
    try:
        server_args = prepare_server_args(server_argv)
        if server_args.clear_tree_role != args.role:
            raise SystemExit(
                f"role flag is {args.role}, argv role is {server_args.clear_tree_role}"
            )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    rows = (
        ("role", server_args.clear_tree_role),
        ("on_npu", on_npu),
        ("device", server_args.device),
        ("tp", server_args.tp_size),
        ("capacity", server_args.speculative_num_draft_tokens),
        ("widths", comma(server_args.clear_tree_widths)),
        ("ks", comma(server_args.clear_tree_ks)),
        ("depth", server_args.clear_tree_max_depth),
        ("steps", server_args.speculative_num_steps),
        ("cuda_graph_bs", comma(server_args.cuda_graph_bs)),
        ("page", server_args.page_size),
        ("attention_backend", server_args.attention_backend),
        ("verify", server_args.speculative_verify_mode),
        ("max_running_requests", server_args.max_running_requests),
        ("mem_fraction_static", server_args.mem_fraction_static),
    )
    sys.stdout.write("".join(f"{key} {value}\n" for key, value in rows))


if __name__ == "__main__":
    main()
