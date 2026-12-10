#!/usr/bin/env python3
"""Table 10 columns. Formal rounds are selected by request id."""
import ast
import json
import re
import statistics
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())

ROUNDS = "[CLEAR ledger d_round] "
LAYERS = "[CLEAR ledger d_layer] "
TIMING = "[CLEAR ledger d_timing] "
REFERENCE = {
    1: {"decode_tok_s": 59.42, "output_tok_s": 59.42, "accept_per_request": 359.02},
    4: {"decode_tok_s": 159.11, "output_tok_s": 159.11, "accept_per_request": 342.86},
}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def formal_ids(rows):
    found = set()
    for record in rows:
        meta = record.get("response_meta_info")
        rid = meta.get("id") if isinstance(meta, dict) else None
        if isinstance(rid, str) and rid:
            found.add(rid)
    return found


def _records(text, marker):
    rows = []
    for line in text.splitlines():
        if marker not in line:
            continue
        rows.append(json.loads(line.split(marker, 1)[1]))
    return rows


def load_rounds(text):
    return _records(text, ROUNDS)


def load_layers(text):
    return _records(text, LAYERS)


def load_timings(text):
    return _records(text, TIMING)


def classify(record, ids):
    rids = record.get("rids")
    if not isinstance(rids, list) or not rids or not all(isinstance(rid, str) and rid for rid in rids):
        return "unmatched"
    inside = [rid in ids for rid in rids]
    if all(inside):
        return "formal"
    if any(inside):
        return "mixed"
    return "unmatched"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _ids_of(record, name):
    value = record.get(name)
    require(isinstance(value, list), f"round {record.get('rpc_seq')} missing {name}")
    require(all(isinstance(item, str) for item in value), f"round {record.get('rpc_seq')} {name} is not a list of ids")
    return value


def _first_steps(rounds):
    first = {}
    for record in rounds:
        key = (record.get("session_id"), record.get("rpc_seq"))
        for rid in record.get("rids") or []:
            if isinstance(rid, str):
                first.setdefault(rid, key)
    return first


def check_shape(record, lock_k):
    require(record.get("k") == int(lock_k) and record.get("k_mode") == "locked",
            f"round {record.get('rpc_seq')} k={record.get('k')} mode={record.get('k_mode')}")
    batch = record.get("b")
    require(type(batch) is int and batch >= 1, f"round {record.get('rpc_seq')} batch {batch}")
    expect_w = 8 if batch == 1 else 4
    require(record.get("w") == expect_w, f"round {record.get('rpc_seq')} width {record.get('w')}")


def check_depth(record):
    """Return rpc seq when a request is row-capped below 5."""
    rows = record.get("e_rid")
    capped = False
    if not isinstance(rows, dict) or not rows:
        return False
    for rid, item in rows.items():
        require(isinstance(item, dict), f"round {record.get('rpc_seq')} rid {rid} is not an object")
        cap, got = item.get("depth_cap"), item.get("depth")
        require(type(cap) is int and type(got) is int,
                f"round {record.get('rpc_seq')} rid {rid} depth_cap={cap} depth={got}")
        if cap == 5:
            require(got == 5, f"round {record.get('rpc_seq')} rid {rid} depth {got} at cap 5")
        elif cap < 5:
            capped = True
        else:
            raise RuntimeError(f"round {record.get('rpc_seq')} rid {rid} depth_cap {cap} is above 5")
    return capped


def check_bonus(record, bonus, first):
    ready = _ids_of(record, "bonus_ready_rids")
    hits = _ids_of(record, "bonus_hit_rids")
    if int(bonus) == 0:
        require(not ready, f"round {record.get('rpc_seq')} carried a bonus guess while prediction was off")
        for rid in hits:
            require(first.get(rid) == (record.get("session_id"), record.get("rpc_seq")),
                    f"round {record.get('rpc_seq')} rid {rid} skipped ingest after its first STEP")
    return ready, hits


def _key(record):
    return (str(record.get("session_id")), record.get("rpc_seq"))


def first_forward(layers, record):
    chosen = None
    for sample in layers.get(_key(record), []):
        if sample.get("post_reply"):
            continue
        layer = sample.get("layer")
        if type(layer) is not int:
            continue
        if chosen is None or layer < chosen.get("layer"):
            chosen = sample
    if chosen is None or type(chosen.get("wall_us")) is not int:
        return None
    return chosen["wall_us"] / 1000.0


def post_reply_ms(layers, record):
    total = 0.0
    seen = missing = 0
    for sample in layers.get(_key(record), []):
        if not sample.get("post_reply"):
            continue
        seen += 1
        wall = sample.get("wall_us")
        if type(wall) is not int:
            missing += 1
            continue
        total += wall / 1000.0
    return total, seen, missing


def _mean(values):
    return None if not values else sum(values) / len(values)


def _median(values):
    return None if not values else statistics.median(values)


def _batch_skipped(rids, ready, hits):
    return bool(rids) and bool(ready) and set(rids) <= (set(hits) & set(ready))


def align_timing(text, owned):
    """One rank-0 d_timing per owned round, with the reply actually sent."""
    found = {}
    for record in load_timings(text):
        if record.get("tp_rank") not in (0, "0"):
            continue
        key = (str(record.get("session_id")), record.get("rpc_seq"))
        found.setdefault(key, []).append(record)
    aligned = []
    missing = []
    for record in owned:
        key = (str(record.get("session_id")), record.get("rpc_seq"))
        rows = found.get(key, [])
        if len(rows) != 1 or rows[0].get("reply_sent") is not True:
            missing.append(record.get("rpc_seq"))
            continue
        aligned.append(rows[0])
    require(not missing, f"d_timing missing or reply not sent for rpc_seq {missing[:8]}")
    buckets = {}
    for record in aligned:
        samples = record.get("samples")
        require(isinstance(samples, list), f"rpc_seq {record.get('rpc_seq')} d_timing samples are not a list")
        for sample in samples:
            require(isinstance(sample, dict), "d_timing sample is not an object")
            post = bool(sample.get("post_reply"))
            for key, value in sample.items():
                if not str(key).endswith("_us"):
                    continue
                slot = buckets.setdefault((str(key), post), {"sum": 0, "n": 0, "nulls": 0})
                if value is None:
                    slot["nulls"] += 1
                else:
                    require(type(value) is int and value >= 0, f"{key} is not a microsecond count")
                    slot["sum"] += value
                    slot["n"] += 1
    summary = []
    for (metric, post), slot in sorted(buckets.items()):
        summary.append({
            "metric": metric,
            "post_reply": post,
            "sum_us": slot["sum"],
            "n": slot["n"],
            "nulls": slot["nulls"],
        })
    return {"aligned": len(aligned), "samples": summary}


def bonus_windows(text):
    """Rank-0 draft windows. A missing eager key and an unflushed tail stay missing."""
    windows = []
    for line in text.splitlines():
        if "tp_rank=0" not in line or "counters=" not in line:
            continue
        blob = line.split("counters=", 1)[1]
        if not blob.startswith("{"):
            continue
        depth = 0
        end = None
        for index, char in enumerate(blob):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            raise RuntimeError("draft window counters are truncated")
        counters = ast.literal_eval(blob[:end])
        reason = re.search(r"reason=(\w+)", line)
        require(reason is not None, "rank 0 draft window has no reason")
        windows.append((reason.group(1), counters))
    require(windows, "no rank 0 draft windows")
    totals = {}
    eager_seen = False
    for reason, counters in windows:
        for key in ("opt_bonus_forwards", "opt_bonus_requests", "opt_bonus_graph"):
            value = counters.get(key, 0)
            require(type(value) is int and value >= 0, f"{key} is not a count")
            totals[key] = totals.get(key, 0) + value
        if "opt_bonus_eager" in counters:
            value = counters["opt_bonus_eager"]
            require(type(value) is int and value >= 0, "opt_bonus_eager is not a count")
            totals["opt_bonus_eager"] = totals.get("opt_bonus_eager", 0) + value
            eager_seen = True
    last = windows[-1][0]
    return {
        "windows": len(windows),
        "full": sum(1 for reason, _ in windows if reason == "full"),
        "idle": sum(1 for reason, _ in windows if reason == "idle"),
        "tail": "flushed" if last == "idle" else "missing",
        "forwards": totals.get("opt_bonus_forwards", 0),
        "requests": totals.get("opt_bonus_requests", 0),
        "graph": totals.get("opt_bonus_graph", 0),
        "eager": totals["opt_bonus_eager"] if eager_seen else "missing",
    }


def final_topk_failed(text):
    """Rank 0 printed windows. A missing key is zero failures."""
    total = windows = 0
    for line in text.splitlines():
        if "tp_rank=0" not in line or "counters=" not in line:
            continue
        blob = line.split("counters=", 1)[1]
        if not blob.startswith("{"):
            continue
        depth = 0
        end = None
        for index, char in enumerate(blob):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            raise RuntimeError("draft window counters are truncated")
        counters = ast.literal_eval(blob[:end])
        value = counters.get("opt_bonus_final_topk_failed", 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError("opt_bonus_final_topk_failed is not a count")
        windows += 1
        total += value
    if windows == 0:
        raise RuntimeError("no rank 0 draft windows")
    if total:
        raise RuntimeError(f"opt_bonus_final_topk_failed={total}")
    return total


def measure(text, clients, row):
    topk_failed = final_topk_failed(text)
    if "wrote fit file" in text or "prefit started" in text:
        raise RuntimeError("fit file was written during the trial")
    if "spec_shape_mismatch" in text:
        raise RuntimeError("spec shape mismatch during the trial")
    if "group lookahead fell back" in text or "batch tree expand failed" in text:
        raise RuntimeError("lookahead fell back or a batch tree expand failed")
    ids = formal_ids(clients)
    require(len(ids) == len(clients), "formal response ids are missing or duplicated")
    rounds = load_rounds(text)
    layers = {}
    for sample in load_layers(text):
        layers.setdefault(_key(sample), []).append(sample)
    classes = {"formal": [], "mixed": [], "unmatched": []}
    for record in rounds:
        kind = classify(record, ids)
        classes[kind].append(record)
        reasons = record.get("exclude_reason") or []
        if kind != "unmatched" and isinstance(reasons, list) and "target_fallback" in reasons:
            raise RuntimeError(f"target fallback in round {record.get('rpc_seq')}")
    owned = [record for record in classes["formal"] if not record.get("excluded") and record.get("prefit") is None]
    require(owned, "no formal d_round after dropping warmup and excluded rounds")
    first = _first_steps(rounds)
    capped = []
    depth_rows = lookahead_rows = 0
    post_work, post_ms, close_ms, reply_ms, price_ms = [], [], [], [], []
    floors = forwards = 0
    forward_ms, skipped_ms, kept_ms = [], [], []
    ready_count = hit_count = skipped_rounds = 0
    for record in owned:
        check_shape(record, row["lock_k"])
        if check_depth(record):
            capped.append(record.get("rpc_seq"))
        rows = record.get("e_rid")
        if isinstance(rows, dict):
            depth_rows += sum(1 for item in rows.values() if isinstance(item, dict))
        for sample in layers.get(_key(record), []):
            lookahead_rows += 1
            require(sample.get("lookahead") is True,
                    f"round {record.get('rpc_seq')} layer {sample.get('layer')} is not lookahead")
        ready, hits = check_bonus(record, row["bonus"], first)
        ready_count += len(ready)
        hit_count += len(set(hits) & set(ready))
        rids = record.get("rids") or []
        skipped = _batch_skipped(rids, ready, hits)
        if skipped:
            skipped_rounds += 1
        send, post = record.get("t_send"), record.get("t_post")
        if isinstance(send, (int, float)) and isinstance(post, (int, float)) and post >= send:
            post_work.append((post - send) * 1000.0)
        if isinstance(record.get("post_ms"), (int, float)):
            post_ms.append(float(record["post_ms"]))
        if isinstance(record.get("close_ms"), (int, float)):
            close_ms.append(float(record["close_ms"]))
        reply, _seen, _missing = post_reply_ms(layers, record)
        if _seen:
            reply_ms.append(reply)
        if record.get("draft_floor") is True:
            floors += 1
        if isinstance(record.get("price_ms"), (int, float)) and record["price_ms"] > 0:
            price_ms.append(float(record["price_ms"]))
        forward = first_forward(layers, record)
        if forward is None:
            continue
        forwards += 1
        forward_ms.append(forward)
        (skipped_ms if skipped else kept_ms).append(forward)
    require(depth_rows > 0, "formal rounds have no per-request depth")
    require(lookahead_rows > 0, "formal rounds have no lookahead layer samples")
    if int(row["bonus"]) == 1:
        require(ready_count > 0, "bonus prediction produced no ready request rounds")
    accepted = 0
    drafted = 0
    for client in clients:
        accepted += int(client.get("spec_accept_token_num") or 0)
        drafted += int(client.get("spec_draft_token_num") or 0)
    bonus_on = int(row["bonus"]) == 1
    return {
        "measured_rounds": len(owned),
        "mixed_rounds": len(classes["mixed"]),
        "formal_rounds": len(classes["formal"]),
        "row_capped": sorted(set(capped)),
        "depth_rows": depth_rows,
        "post_work_ms": _mean(post_work),
        "post_ms": _mean(post_ms),
        "close_ms": _mean(close_ms),
        "post_reply_ms": _mean(reply_ms),
        "draft_floor_ratio": floors / len(owned),
        "first_forward_ms": _mean(forward_ms),
        "first_forward_covered": forwards,
        "first_forward_coverage": forwards / len(owned),
        "first_forward_skipped_median_ms": _median(skipped_ms) if bonus_on else None,
        "first_forward_kept_median_ms": _median(kept_ms) if bonus_on else None,
        "bonus_hit_rate": None if not bonus_on else (None if not ready_count else hit_count / ready_count),
        "ingest_skip_rate": None if not bonus_on else skipped_rounds / len(owned),
        "price_ms": _mean(price_ms),
        "accept_tokens": accepted,
        "draft_tokens": drafted,
        "accept_per_request": accepted / len(clients),
        "opt_bonus_final_topk_failed": topk_failed,
        "opt_bonus": bonus_windows(text),
        "d_timing": align_timing(text, owned),
    }
