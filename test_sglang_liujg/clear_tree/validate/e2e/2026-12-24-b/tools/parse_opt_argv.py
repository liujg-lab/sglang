#!/usr/bin/env python3
"""Resolve an OPT_TREE_REMOTE argv without starting a server.

Draft is checked with on_npu false and target with on_npu true, from --role,
so the page-size rule follows the role even when this runs on the other machine.
"""

from __future__ import annotations

import argparse
import sys


def flag(argv: list[str], name: str) -> str | None:
    for index, item in enumerate(argv):
        if item == name and index + 1 < len(argv):
            return argv[index + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return None


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit("usage: parse_opt_argv.py --role {draft|target} -- <server argv>")
    cut = sys.argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("draft", "target"))
    args = parser.parse_args(sys.argv[1:cut])
    server_argv = sys.argv[cut + 1 :]
    given = flag(server_argv, "--opt-tree-role")
    if given != args.role:
        raise SystemExit(f"role flag is {args.role}, argv role is {given}")
    from sglang.srt.server_args import ServerArgs, prepare_server_args
    from sglang.srt.speculative.opt_tree_remote.opt_tree_args import (
        apply_opt_tree_settings,
    )

    on_npu = args.role == "target"

    def apply_for_role(server_args) -> None:
        apply_opt_tree_settings(server_args, on_npu=on_npu)

    ServerArgs._handle_opt_tree_remote = apply_for_role
    try:
        server_args = prepare_server_args(server_argv)
    except (ValueError, SystemExit) as exc:
        raise SystemExit(str(exc)) from None
    if server_args.opt_tree_role != args.role:
        raise SystemExit(f"resolved role is {server_args.opt_tree_role}")
    width = int(server_args.opt_tree_width)
    expected_tokens = width + 1 if args.role == "target" else width
    if int(server_args.speculative_num_draft_tokens) != expected_tokens:
        raise SystemExit(
            f"draft tokens {server_args.speculative_num_draft_tokens} != {expected_tokens}"
        )
    if int(server_args.speculative_num_steps) != int(server_args.opt_tree_max_depth):
        raise SystemExit("steps do not equal max_depth")
    if int(server_args.speculative_eagle_topk) != width:
        raise SystemExit("topk does not equal width")
    rows = (
        ("role", server_args.opt_tree_role),
        ("width", width),
        ("tau", server_args.opt_tree_tau),
        ("depth", server_args.opt_tree_max_depth),
        ("steps", server_args.speculative_num_steps),
        ("draft_tokens", server_args.speculative_num_draft_tokens),
        ("topk", server_args.speculative_eagle_topk),
        ("page", server_args.page_size),
        ("verify", server_args.speculative_verify_mode),
        ("device", server_args.device),
        ("tp", server_args.tp_size),
        ("mem", server_args.mem_fraction_static),
        ("cuda_graph_bs", ",".join(str(item) for item in server_args.cuda_graph_bs or ())),
        ("max_running", server_args.max_running_requests),
        ("attention_backend", server_args.attention_backend),
        ("mm_attention_backend", server_args.mm_attention_backend),
    )
    sys.stdout.write("".join(f"{key} {value}\n" for key, value in rows))


if __name__ == "__main__":
    main()
