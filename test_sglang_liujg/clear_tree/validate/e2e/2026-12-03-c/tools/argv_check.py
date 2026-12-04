#!/usr/bin/env python3
"""Resolve a STANDALONE_REMOTE argv without starting a server."""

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
        raise SystemExit("usage: argv_check.py --role {draft|target} -- <server argv>")
    cut = sys.argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("draft", "target"))
    args = parser.parse_args(sys.argv[1:cut])
    server_argv = sys.argv[cut + 1 :]
    given = flag(server_argv, "--standalone-remote-role")
    if given != args.role:
        raise SystemExit(f"role flag is {args.role}, argv role is {given}")
    from sglang.srt.server_args import prepare_server_args

    try:
        server_args = prepare_server_args(server_argv)
    except (ValueError, SystemExit) as exc:
        raise SystemExit(str(exc)) from None
    if server_args.speculative_algorithm != "STANDALONE_REMOTE":
        raise SystemExit(f"algorithm is {server_args.speculative_algorithm}")
    if server_args.standalone_remote_role != args.role:
        raise SystemExit(f"resolved role is {server_args.standalone_remote_role}")
    if server_args.speculative_verify_mode != "greedy":
        raise SystemExit(f"verify mode is {server_args.speculative_verify_mode}")
    topk = int(server_args.speculative_eagle_topk)
    steps = int(server_args.speculative_num_steps)
    draft_tokens = int(server_args.speculative_num_draft_tokens)
    if draft_tokens < 2:
        raise SystemExit(f"draft tokens {draft_tokens} are too small")
    total = topk + max(steps - 1, 0) * topk * topk
    if draft_tokens - 1 > total:
        raise SystemExit(
            f"draft window {draft_tokens - 1} exceeds candidate count {total}"
        )
    page = 128 if args.role == "target" else 1
    if int(server_args.page_size) != page:
        raise SystemExit(f"page {server_args.page_size} != {page}")
    rows = (
        ("role", server_args.standalone_remote_role),
        ("topk", topk),
        ("steps", steps),
        ("draft_tokens", draft_tokens),
        ("page", server_args.page_size),
        ("verify", server_args.speculative_verify_mode),
        ("device", server_args.device),
        ("cuda_graph_bs", ",".join(str(item) for item in server_args.cuda_graph_bs)),
    )
    sys.stdout.write("".join(f"{key} {value}\n" for key, value in rows))


if __name__ == "__main__":
    main()
