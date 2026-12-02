#!/usr/bin/env python3
"""Table 10 columns. Formal rounds are selected by request id."""
import json
import statistics
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
META = json.loads((RUN / "meta.json").read_text())

ROUNDS = "[CLEAR ledger d_round] "
LAYERS = "[CLEAR ledger d_layer] "
REFERENCE = {
    1: {"decode_tok_s": 59.290, "output_tok_s": 58.360, "accept_per_request": 35902 / 100},
    4: {"decode_tok_s": 40.870, "output_tok_s": 157.490, "accept_per_request": 34580 / 100},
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


def measure(text, clients, row):
    if "wrote fit file" in text or "prefit started" in text:
        raise RuntimeError("fit file was written during the trial")
    if "spec_shape_mismatch" in text:
        raise RuntimeError("spec shape mismatch during the trial")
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
    depth_rows = 0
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
    }
