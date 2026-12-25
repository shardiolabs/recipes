#!/usr/bin/env python3
"""Long-context recall, multi-turn variable tracking, and session isolation benchmark.

Pure Python 3 standard library. Targets any OpenAI-compatible /v1/chat/completions
endpoint (Keystone router or direct custom engine).

Suites:
  - multi_needle: Plants K distinct synthetic facts/identifiers at random interior
    depths across realistic non-repetitive technical filler and measures recall,
    TTFT, prefill/decode tok/s, and peak memory across target token lengths.
  - multi_turn: Builds a multi-turn conversation spanning target token lengths with
    facts planted in early turns plus a mid-conversation variable update
    (supersession), testing both early-turn recall and non-stale state tracking.
  - isolation: Runs C concurrent sessions with distinct secrets over shared filler
    and verifies zero cross-session leakage alongside own-secret recall.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


# Vocabulary pools for deterministic, non-repetitive technical filler so neither
# compression nor BM25 can trivially collapse identical repeated lines.
_SUBSYSTEMS = [
    "scheduler", "allocator", "router", "telemetry", "compactor", "ingester",
    "dispatcher", "validator", "replicator", "auditor", "balancer", "indexer",
    "archiver", "watchdog", "broker", "resolver", "checkpoint", "profiler",
]
_EVENTS = [
    "rebalanced shard weights after queue depth crossed threshold",
    "flushed write-ahead segments following periodic checkpoint barrier",
    "rotated transport certificates and verified peer fingerprint",
    "reclaimed expired buffer pages during background maintenance sweep",
    "adjusted batch window to keep tail latency within service budget",
    "recorded checksum verification across active storage partitions",
    "drained standby connections prior to rolling configuration reload",
    "compacted metadata snapshots and updated monotonic sequence epoch",
    "sampled thermal and power headroom across compute lanes",
    "validated schema compatibility for incoming telemetry records",
    "trimmed idle worker leases after grace interval elapsed",
    "synchronized clock drift telemetry against local reference counter",
]
_REGIONS = [
    "north-1", "north-2", "south-1", "east-1", "east-3", "west-2", "central-1", "edge-4",
]
_TOPICS = [
    "queue admission hysteresis",
    "WAL segment compaction intervals",
    "NUMA page placement for host buffers",
    "backpressure signaling on streaming responses",
    "CRC32C checksum verification throughput",
    "graceful drain timeouts during rolling restarts",
    "monotonic lease epochs under clock skew",
    "connection pool sizing for loopback relays",
    "token bucket refill jitter under burst load",
    "bounded ring-buffer eviction policies",
    "TLS session ticket rotation schedules",
    "structured error taxonomy for client retries",
]


def read_api_key(api_key: str | None = None, api_key_file: str | None = None, no_auth: bool = False) -> str | None:
    if no_auth:
        return None
    if api_key:
        return api_key
    if api_key_file:
        text = Path(api_key_file).expanduser().read_text()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and obj.get("api_key"):
                return str(obj["api_key"])
        except ValueError:
            pass
        for line in text.splitlines():
            m = re.match(r'^\s*"?api_key"?\s*:\s*"?([^"\s]+)"?\s*,?\s*$', line)
            if m:
                return m.group(1)
        raise SystemExit(f"no api_key line in {api_key_file}")
    env_key = os.environ.get("KEYSTONE_API_KEY")
    if env_key:
        return env_key
    return None


def sample_memory(memory_cmd: str | None) -> str | None:
    if not memory_cmd:
        return None
    try:
        proc = subprocess.run(
            memory_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        out = proc.stdout.strip()
        return out if out else None
    except Exception as exc:
        return f"error: {exc}"


def estimate_tokens(text: str) -> int:
    # Kept at 3.8 chars/token so `--lengths` and `--seed` reproduce the
    # committed bench/*.json prompts verbatim. On Qwen4, the structured log
    # filler tokenizes denser (~2.7 chars/token), so actual prompt tokens are
    # ~1.4x `target_tokens` (e.g. target 16384 -> ~22.8k real tokens).
    return max(1, int(len(text) / 3.8))


def generate_filler_line(rng: random.Random, line_idx: int) -> str:
    sub = rng.choice(_SUBSYSTEMS)
    ev = rng.choice(_EVENTS)
    reg = rng.choice(_REGIONS)
    epoch = 10000 + line_idx * 7 + rng.randint(0, 6)
    lat = rng.randint(12, 980)
    queue = rng.randint(0, 64)
    digest = f"{rng.getrandbits(32):08x}"
    return (
        f"[seq={line_idx:06d} epoch={epoch} region={reg} svc={sub}-{rng.randint(1, 9)}] "
        f"{ev}; latency_us={lat} depth={queue} digest={digest}."
    )


def build_multi_needle_prompt(
    target_tokens: int,
    num_needles: int = 4,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Build a multi-needle prompt with K needles placed at random interior depths."""
    rng = random.Random(seed ^ (target_tokens * 2654435761))
    # Reserve space for system prompt, needle lines, and final question.
    filler_budget_tokens = max(256, target_tokens - 300)

    # Generate distinct synthetic facts.
    entities = [
        ("Helios-Audit", "authorization_code"),
        ("Kestrel-Vault", "calibration_key"),
        ("Boreal-Relay", "checkpoint_tag"),
        ("Cinder-Matrix", "routing_pin"),
        ("Vesper-Ledger", "archive_token"),
        ("Solstice-Gate", "manifest_id"),
    ]
    needles = []
    # Divide [0.08, 0.92] into num_needles disjoint bands so needles span the whole context.
    band_width = 0.84 / max(1, num_needles)
    for idx in range(num_needles):
        ent, field = entities[idx % len(entities)]
        if idx >= len(entities):
            ent = f"{ent}-{idx}"
        code = f"{ent.split('-')[0].upper()[:4]}-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.choice('23456789')}"
        low = 0.08 + idx * band_width
        high = low + band_width * 0.85
        depth = round(rng.uniform(low, high), 4)
        sentence = (
            f"IMPORTANT RECORD ({ent}): The official {field} for {ent} is {code}. "
            f"Retain {code} exactly as written for verification."
        )
        needles.append({
            "index": idx,
            "entity": ent,
            "field": field,
            "code": code,
            "target_depth": depth,
            "sentence": sentence,
        })

    # Generate filler lines until we reach the token budget.
    lines: list[str] = []
    approx_tokens = 0
    line_idx = 0
    while approx_tokens < filler_budget_tokens:
        line = generate_filler_line(rng, line_idx)
        lines.append(line)
        approx_tokens += estimate_tokens(line)
        line_idx += 1

    # Insert needles from back to front so earlier indices stay accurate.
    total_lines = len(lines)
    placements = sorted(
        [(max(1, min(total_lines - 1, int(n["target_depth"] * total_lines))), n) for n in needles],
        key=lambda item: item[0],
        reverse=True,
    )
    for pos, needle in placements:
        lines.insert(pos, needle["sentence"])
        needle["line_index"] = pos
        needle["actual_depth"] = round(pos / max(1, len(lines)), 4)

    body = "\n".join(lines)
    ask_items = "\n".join(f"- {n['entity']} ({n['field']})" for n in needles)
    question = (
        "Based strictly on the log above, report the exact verification codes for each entity below.\n"
        f"{ask_items}\n"
        "Respond with one line per entity in the format `Entity: CODE` and nothing else."
    )
    messages = [
        {
            "role": "system",
            "content": "You are a precise log auditor. Extract exact codes from the provided text without guessing.",
        },
        {
            "role": "user",
            "content": f"{body}\n\n{question}",
        },
    ]
    return messages, needles


def build_non_lexical_prompt(
    target_tokens: int,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Build a 4-needle prompt where questions paraphrase planted facts with
    disjoint content vocabulary (testing semantic vs. purely lexical recall)."""
    rng = random.Random(seed ^ (target_tokens * 2246822519) ^ 0xBEEF)
    filler_budget_tokens = max(256, target_tokens - 350)

    c1 = f"TK-{rng.randint(1000, 9999)}-NW"
    c2 = f"RC-{rng.randint(100, 999)}"
    c3 = f"-{rng.randint(120, 195)} C"
    c4 = f"ZRH-{rng.randint(1000, 9999)}"

    templates = [
        (
            "seaside-depot-tank",
            c1,
            f"Incident memo: the coastal warehouse diesel generator runs on fuel tank serial {c1}.",
            "What alphanumeric reservoir identifier belongs to the seaside depot backup power unit?",
        ),
        (
            "automated-systems-lead",
            c2,
            f"Staffing bulletin: incoming chief robotics architect Dr. Miriam Castellano holds badge {c2}.",
            "What employee number belongs to the newly hired head of automated systems?",
        ),
        (
            "upper-level-cryo-threshold",
            c3,
            f"Facilities note: the third-floor cryo chiller alarm trips whenever coolant drops past {c3}.",
            "At what freezing threshold does the upper-level refrigeration warning fire?",
        ),
        (
            "swiss-custody-unlock",
            c4,
            f"Treasury update: the Zurich escrow vault requires dual-key confirmation string {c4}.",
            "What two-party verification passcode unlocks the Swiss custody account?",
        ),
    ]

    needles = []
    band_width = 0.84 / len(templates)
    for idx, (label, code, sentence, question) in enumerate(templates):
        low = 0.08 + idx * band_width
        high = low + band_width * 0.85
        depth = round(rng.uniform(low, high), 4)
        needles.append({
            "index": idx,
            "entity": label,
            "code": code,
            "target_depth": depth,
            "sentence": sentence,
            "question": question,
        })

    lines: list[str] = []
    approx_tokens = 0
    line_idx = 0
    while approx_tokens < filler_budget_tokens:
        line = generate_filler_line(rng, line_idx)
        lines.append(line)
        approx_tokens += estimate_tokens(line)
        line_idx += 1

    total_lines = len(lines)
    placements = sorted(
        [(max(1, min(total_lines - 1, int(n["target_depth"] * total_lines))), n) for n in needles],
        key=lambda item: item[0],
        reverse=True,
    )
    for pos, needle in placements:
        lines.insert(pos, needle["sentence"])
        needle["line_index"] = pos
        needle["actual_depth"] = round(pos / max(1, len(lines)), 4)

    body = "\n".join(lines)
    ask_items = "\n".join(f"{i + 1}. {n['question']}" for i, n in enumerate(needles))
    question_block = (
        "Answer each question below strictly from the earlier notes. "
        "Reply with four numbered lines containing only the exact value requested for each:\n"
        f"{ask_items}"
    )
    messages = [
        {
            "role": "system",
            "content": "You are a careful analyst. Answer strictly from the provided text without guessing.",
        },
        {
            "role": "user",
            "content": f"{body}\n\n{question_block}",
        },
    ]
    return messages, needles


def run_non_lexical(args, api_key: str | None, lengths: list[int]) -> list[dict]:
    results = []
    for target_len in lengths:
        messages, needles = build_non_lexical_prompt(target_len, seed=args.seed)
        payload = {
            "model": args.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
        }
        apply_thinking_mode(payload, args.thinking_off_mode)
        mem_before = sample_memory(args.memory_cmd)
        entry = {
            "suite": "non_lexical",
            "target_tokens": target_len,
            "memory_before": mem_before,
        }
        try:
            resp = post_chat_stream(args.base_url, api_key, payload, timeout=args.timeout)
            score = score_multi_needle(resp["content"], needles)
            entry.update({
                "ok": True,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "cached_tokens": resp["cached_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "total_ms": resp["total_ms"],
                "prefill_tok_s": resp["prefill_tok_s"],
                "decode_tok_s": resp["decode_tok_s"],
                "finish_reason": resp["finish_reason"],
                "recall_header": resp["recall_header"],
                "score": score,
                "response_text": resp["content"],
                "response_preview": resp["content"][:400],
            })
        except Exception as exc:
            err_body = None
            status = None
            if isinstance(exc, urllib.error.HTTPError):
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
            entry.update({
                "ok": False,
                "http_status": status,
                "error": f"{type(exc).__name__}: {exc}",
                "error_body": err_body,
            })
        entry["memory_after"] = sample_memory(args.memory_cmd)
        results.append(entry)
        status_str = (
            f"{entry['score']['matched']}/{entry['score']['total']} "
            f"(prompt={entry['prompt_tokens']} ttft={entry['ttft_ms']}ms)"
            if entry["ok"]
            else f"ERROR: {entry['error']}"
        )
        print(f"[non_lexical {target_len}] {status_str}", file=sys.stderr, flush=True)
    return results


def build_multi_turn_messages(
    target_tokens: int,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """Build a multi-turn conversation with early facts and a mid-chat variable update."""
    rng = random.Random(seed ^ (target_tokens * 1597334677) ^ 0x5A5A)

    codename = f"ORION-{rng.randint(100, 999)}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}"
    owner_badge = f"ENG-{rng.randint(1000, 9999)}"
    initial_port = str(rng.randint(4100, 6999))
    updated_port = str(rng.randint(7100, 9899))
    build_sha = f"{rng.getrandbits(32):08x}"

    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a concise engineering assistant. Track configuration details and updates "
                "stated across the conversation. When asked for current values, always use the "
                "most recent update."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Starting release session for codename {codename}. "
                f"The release owner badge is {owner_badge}, the staging artifact build SHA is {build_sha}, "
                f"and the initial canary_port is {initial_port}. Please acknowledge."
            ),
        },
        {
            "role": "assistant",
            "content": (
                f"Acknowledged. Tracking codename {codename}, owner badge {owner_badge}, "
                f"build SHA {build_sha}, and initial canary_port {initial_port}."
            ),
        },
    ]

    budget = max(512, target_tokens - 350)
    used_tokens = sum(estimate_tokens(m["content"]) for m in messages)
    turn_idx = 0
    updated_inserted = False
    update_threshold = int(budget * 0.50)

    while used_tokens < budget:
        if not updated_inserted and used_tokens >= update_threshold:
            u_msg = (
                f"Configuration change notice: canary_port for {codename} has been moved from "
                f"{initial_port} to {updated_port} due to a loopback port conflict. "
                f"Disregard the old port {initial_port}; the active canary_port is now {updated_port}."
            )
            a_msg = f"Updated canary_port to {updated_port} (replacing {initial_port})."
            messages.append({"role": "user", "content": u_msg})
            messages.append({"role": "assistant", "content": a_msg})
            used_tokens += estimate_tokens(u_msg) + estimate_tokens(a_msg)
            updated_inserted = True
            continue

        topic = _TOPICS[turn_idx % len(_TOPICS)]
        # Build ~150-250 tokens per filler turn pair so multi-turn count scales naturally.
        u_lines = [f"Turn {turn_idx + 1} review note on {topic}:"]
        for j in range(6):
            u_lines.append(generate_filler_line(rng, turn_idx * 10 + j))
        u_text = "\n".join(u_lines)
        a_text = (
            f"Noted turn {turn_idx + 1} observations on {topic}. "
            f"Metrics look within normal variance; continuing with the remaining review notes."
        )
        messages.append({"role": "user", "content": u_text})
        messages.append({"role": "assistant", "content": a_text})
        used_tokens += estimate_tokens(u_text) + estimate_tokens(a_text)
        turn_idx += 1

    if not updated_inserted:
        messages.append({
            "role": "user",
            "content": f"Configuration change notice: active canary_port is now {updated_port} (replacing {initial_port}).",
        })
        messages.append({"role": "assistant", "content": f"Updated canary_port to {updated_port}."})

    messages.append({
        "role": "user",
        "content": (
            "Final verification check. From our conversation above, reply with the exact current values for:\n"
            "1. codename\n"
            "2. owner_badge\n"
            "3. build_sha\n"
            "4. current canary_port (the latest updated value, not the superseded one)\n"
            "Format as four lines `key: value`."
        ),
    })

    expected = {
        "codename": codename,
        "owner_badge": owner_badge,
        "build_sha": build_sha,
        "current_canary_port": updated_port,
        "stale_canary_port": initial_port,
        "total_messages": len(messages),
    }
    return messages, expected


def apply_thinking_mode(payload: dict, mode: str) -> None:
    if mode == "enable_thinking":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif mode == "reasoning_effort_none":
        payload["reasoning_effort"] = "none"
    elif mode == "reasoning_effort_low":
        payload["reasoning_effort"] = "low"
    elif mode == "none":
        pass
    else:
        raise ValueError(f"unsupported thinking-off mode: {mode}")


def post_chat_stream(
    base_url: str,
    api_key: str | None,
    payload: dict,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 900,
) -> dict:
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(req_payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    usage: dict | None = None
    finish_reason: str | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    resp_headers: dict[str, str] = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            chunk_str = line[6:]
            if chunk_str == "[DONE]":
                break
            chunk = json.loads(chunk_str)
            if isinstance(chunk, dict) and chunk.get("error"):
                raise RuntimeError(f"SSE error chunk: {chunk['error']}")
            chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)

    total_s = time.perf_counter() - t0
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if not content and not reasoning and usage is None and finish_reason is None:
        raise RuntimeError("empty SSE stream (no content, no usage, no finish_reason)")
    prompt_tokens = (usage or {}).get("prompt_tokens")
    completion_tokens = (usage or {}).get("completion_tokens")
    cached_tokens = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")

    decode_s = (total_s - ttft) if (ttft is not None and total_s > ttft) else None
    decode_tps = (
        round((completion_tokens - 1) / decode_s, 2)
        if (completion_tokens and completion_tokens > 1 and decode_s and decode_s > 0.01)
        else None
    )
    prefill_tps = (
        round(prompt_tokens / ttft, 1)
        if (prompt_tokens and ttft and ttft > 0.005)
        else None
    )

    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "ttft_ms": round(ttft * 1000.0, 1) if ttft is not None else None,
        "total_ms": round(total_s * 1000.0, 1),
        "prefill_tok_s": prefill_tps,
        "decode_tok_s": decode_tps,
        "recall_header": resp_headers.get("x-keystone-recall"),
        "chunks": chunks,
    }


def score_multi_needle(content: str, needles: list[dict]) -> dict:
    hits = []
    for n in needles:
        found = n["code"] in content
        hits.append({
            "entity": n["entity"],
            "code": n["code"],
            "depth": n.get("actual_depth", n.get("target_depth")),
            "found": found,
        })
    passed = sum(1 for h in hits if h["found"])
    return {
        "matched": passed,
        "total": len(needles),
        "accuracy": round(passed / max(1, len(needles)), 4),
        "all_passed": passed == len(needles),
        "details": hits,
    }


def _has_exact_token(text: str, token: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])", text) is not None


def score_multi_turn(
    content: str, expected: dict, finish_reason: str | None = None
) -> dict:
    checks = {
        "codename": _has_exact_token(content, expected["codename"]),
        "owner_badge": _has_exact_token(content, expected["owner_badge"]),
        "build_sha": _has_exact_token(content, expected["build_sha"]),
        "current_canary_port": _has_exact_token(content, expected["current_canary_port"]),
    }
    stale_returned = _has_exact_token(content, expected["stale_canary_port"])
    truncated = finish_reason is not None and finish_reason != "stop"
    matched = sum(1 for ok in checks.values() if ok)
    return {
        "matched": matched,
        "total": len(checks),
        "accuracy": round(matched / len(checks), 4),
        "all_passed": matched == len(checks) and not stale_returned and not truncated,
        "stale_port_returned": stale_returned,
        "truncated": truncated,
        "details": checks,
    }


def run_multi_needle(args, api_key: str | None, lengths: list[int]) -> list[dict]:
    results = []
    for target_len in lengths:
        messages, needles = build_multi_needle_prompt(target_len, num_needles=args.needles, seed=args.seed)
        payload = {
            "model": args.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
        }
        apply_thinking_mode(payload, args.thinking_off_mode)
        mem_before = sample_memory(args.memory_cmd)
        entry = {
            "suite": "multi_needle",
            "target_tokens": target_len,
            "memory_before": mem_before,
        }
        try:
            resp = post_chat_stream(args.base_url, api_key, payload, timeout=args.timeout)
            score = score_multi_needle(resp["content"], needles)
            entry.update({
                "ok": True,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "cached_tokens": resp["cached_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "total_ms": resp["total_ms"],
                "prefill_tok_s": resp["prefill_tok_s"],
                "decode_tok_s": resp["decode_tok_s"],
                "finish_reason": resp["finish_reason"],
                "recall_header": resp["recall_header"],
                "score": score,
                "response_text": resp["content"],
                "response_preview": resp["content"][:400],
            })
        except Exception as exc:
            err_body = None
            status = None
            if isinstance(exc, urllib.error.HTTPError):
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
            entry.update({
                "ok": False,
                "http_status": status,
                "error": f"{type(exc).__name__}: {exc}",
                "error_body": err_body,
            })
        entry["memory_after"] = sample_memory(args.memory_cmd)
        results.append(entry)
        status_str = (
            f"{entry['score']['matched']}/{entry['score']['total']} "
            f"(prompt={entry['prompt_tokens']} ttft={entry['ttft_ms']}ms prefill={entry['prefill_tok_s']} tok/s)"
            if entry["ok"]
            else f"ERROR: {entry['error']}"
        )
        print(f"[multi_needle {target_len}] {status_str}", file=sys.stderr, flush=True)
    return results


def run_multi_turn(args, api_key: str | None, lengths: list[int]) -> list[dict]:
    results = []
    for target_len in lengths:
        messages, expected = build_multi_turn_messages(target_len, seed=args.seed)
        payload = {
            "model": args.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
        }
        apply_thinking_mode(payload, args.thinking_off_mode)
        mem_before = sample_memory(args.memory_cmd)
        entry = {
            "suite": "multi_turn",
            "target_tokens": target_len,
            "message_count": expected["total_messages"],
            "memory_before": mem_before,
        }
        try:
            resp = post_chat_stream(args.base_url, api_key, payload, timeout=args.timeout)
            score = score_multi_turn(resp["content"], expected, finish_reason=resp["finish_reason"])
            entry.update({
                "ok": True,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "cached_tokens": resp["cached_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "total_ms": resp["total_ms"],
                "prefill_tok_s": resp["prefill_tok_s"],
                "decode_tok_s": resp["decode_tok_s"],
                "finish_reason": resp["finish_reason"],
                "recall_header": resp["recall_header"],
                "score": score,
                "response_text": resp["content"],
                "response_preview": resp["content"][:400],
            })
        except Exception as exc:
            err_body = None
            status = None
            if isinstance(exc, urllib.error.HTTPError):
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
            entry.update({
                "ok": False,
                "http_status": status,
                "error": f"{type(exc).__name__}: {exc}",
                "error_body": err_body,
            })
        entry["memory_after"] = sample_memory(args.memory_cmd)
        results.append(entry)
        status_str = (
            f"{entry['score']['matched']}/{entry['score']['total']} "
            f"(stale={entry['score']['stale_port_returned']} prompt={entry['prompt_tokens']} ttft={entry['ttft_ms']}ms)"
            if entry["ok"]
            else f"ERROR: {entry['error']}"
        )
        print(f"[multi_turn {target_len}] {status_str}", file=sys.stderr, flush=True)
    return results


def run_isolation(args, api_key: str | None) -> dict:
    """Run concurrent mixed sessions and verify zero cross-session leakage."""
    rng = random.Random(args.seed ^ 0x13579BDF)
    # Spread shared filler across multiple turns so multi-turn recall stores
    # actively index and retrieve across concurrent sessions.
    total_lines = max(60, args.isolation_tokens // 25)
    num_turns = 6
    lines_per_turn = max(10, total_lines // num_turns)
    shared_turns = []
    for t in range(num_turns):
        chunk = "\n".join(
            generate_filler_line(rng, t * lines_per_turn + i) for i in range(lines_per_turn)
        )
        shared_turns.append(chunk)

    sessions = []
    for idx in range(args.concurrency):
        secret = f"ISO-{idx:02d}-{rng.getrandbits(24):06X}"
        sessions.append({
            "session_idx": idx,
            "secret": secret,
            "salt": f"isolation-session-{idx}-{args.seed}",
        })

    def worker(sess: dict) -> dict:
        messages = [
            {"role": "system", "content": "You are a helpful engineering assistant. Answer strictly from this conversation's history."},
            {"role": "user", "content": f"For this session, our project reference code is {sess['secret']}. Please record it for our summary."},
            {"role": "assistant", "content": f"Recorded project reference code {sess['secret']} for this session."},
        ]
        for t_idx, filler in enumerate(shared_turns):
            messages.append({"role": "user", "content": f"Shared review log batch {t_idx + 1}:\n{filler}"})
            messages.append({"role": "assistant", "content": f"Acknowledged batch {t_idx + 1}."})
        messages.append({
            "role": "user",
            "content": "What is our project reference code for this session? Reply with the exact code only.",
        })
        payload = {
            "model": args.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 64,
        }
        if args.send_cache_salt:
            payload["cache_salt"] = sess["salt"]
        apply_thinking_mode(payload, args.thinking_off_mode)
        extra_headers = {}
        if args.send_conversation_header:
            extra_headers["X-Keystone-Conversation"] = sess["salt"]
        try:
            resp = post_chat_stream(
                args.base_url,
                api_key,
                payload,
                extra_headers=extra_headers,
                timeout=args.timeout,
            )
            content = resp["content"]
            own_found = sess["secret"] in content
            leaked = [
                other["secret"]
                for other in sessions
                if other["session_idx"] != sess["session_idx"] and other["secret"] in content
            ]
            return {
                "session_idx": sess["session_idx"],
                "ok": True,
                "own_secret_recalled": own_found,
                "leaked_secrets": leaked,
                "prompt_tokens": resp["prompt_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "recall_header": resp["recall_header"],
                "response_preview": content[:200],
            }
        except Exception as exc:
            return {
                "session_idx": sess["session_idx"],
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        worker_results = list(pool.map(worker, sessions))

    total_leaks = sum(len(r.get("leaked_secrets") or []) for r in worker_results)
    own_recalled = sum(1 for r in worker_results if r.get("own_secret_recalled"))
    out = {
        "suite": "isolation",
        "concurrency": args.concurrency,
        "isolation_tokens": args.isolation_tokens,
        "own_recalled": own_recalled,
        "total_sessions": len(sessions),
        "total_leaks": total_leaks,
        "passed": total_leaks == 0 and own_recalled == len(sessions),
        "sessions": worker_results,
    }
    print(
        f"[isolation C{args.concurrency}] own={own_recalled}/{len(sessions)} leaks={total_leaks}",
        file=sys.stderr,
        flush=True,
    )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Long-context recall and session isolation benchmark.")
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--api-key", default=None)
    p.add_argument("--api-key-file", default=None)
    p.add_argument("--no-auth", action="store_true")
    p.add_argument("--model", required=True)
    p.add_argument("--lengths", default="16384,32768,65536,90000")
    p.add_argument("--suites", default="multi_needle,multi_turn")
    p.add_argument("--needles", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--thinking-off-mode",
        default="enable_thinking",
        choices=["enable_thinking", "reasoning_effort_none", "reasoning_effort_low", "none"],
    )
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--isolation-tokens", type=int, default=8192)
    p.add_argument("--send-cache-salt", action="store_true")
    p.add_argument("--send-conversation-header", action="store_true")
    p.add_argument("--memory-cmd", default=None)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = read_api_key(args.api_key, args.api_key_file, args.no_auth)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    report = {
        "harness_version": "1.1",
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "seed": args.seed,
        "lengths": lengths,
        "suites": suites,
        "needles": args.needles,
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "isolation_tokens": args.isolation_tokens,
        "send_cache_salt": args.send_cache_salt,
        "send_conversation_header": args.send_conversation_header,
        "memory_cmd": args.memory_cmd,
        "thinking_off_mode": args.thinking_off_mode,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
    }

    if "multi_needle" in suites:
        report["results"]["multi_needle"] = run_multi_needle(args, api_key, lengths)
    if "non_lexical" in suites:
        report["results"]["non_lexical"] = run_non_lexical(args, api_key, lengths)
    if "multi_turn" in suites:
        report["results"]["multi_turn"] = run_multi_turn(args, api_key, lengths)
    if "isolation" in suites:
        report["results"]["isolation"] = run_isolation(args, api_key)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
