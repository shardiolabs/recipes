#!/usr/bin/env python3
"""Verify Standard Recipe Contract checks against a live Keystone chat endpoint.

Core contract checks (results["checks"]):
  1. thinking_on: reasoning_content separation & clean content
  2. thinking_off: toggle key (enable_thinking / reasoning_effort) & no tag leakage
  3. tool_call: finish_reason=tool_calls + valid JSON arguments
  4. json_schema: response_format json_schema adherence
  5. prefix_cache: multi-turn cached prompt token hit rate & cached TTFT
  6. long_context_retrieval: needle-in-a-haystack at target prompt tokens

Additional speculative/robustness probes (results["probes"]):
  - stop_clipping: stop sequence inside a generated block clips cleanly without leaking
    trailing tokens (both non-streaming and streaming) and respects tight max_tokens
  - prestream_error_survival: invalid/unsupported streaming request fails cleanly before
    streaming (4xx) and a subsequent valid request succeeds uncorrupted

Optional coding-agent tool probes (--tool-probes, recorded in results["probes"]):
  - tool_string_json_preservation: JSON text inside a type="string" parameter stays a string
  - tool_stream_parallel: streaming SSE parallel tool calls reconstruct cleanly with distinct IDs
  - tool_zero_arg: 0-argument tool call is parsed rather than swallowed into reasoning
  - tool_multiturn_roundtrip: assistant tool_calls (string arguments) + tool result yields final answer
  - tool_choice_none: tools declared with tool_choice="none" returns plain text without HTTP 500
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def read_api_key(api_key=None, api_key_file=None):
    """Resolve API key from --api-key, --api-key-file, or KEYSTONE_API_KEY."""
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
    raise SystemExit("provide --api-key, --api-key-file, or KEYSTONE_API_KEY")


def format_error(exc):
    """Extract structured HTTP status and response body from request exceptions."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            raw = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            raw = ""
        finally:
            try:
                exc.close()
            except Exception:
                pass
        body_snippet = raw[:800]
        parsed_msg = None
        try:
            obj = json.loads(raw)
            err = obj.get("error", obj) if isinstance(obj, dict) else None
            if isinstance(err, dict):
                parsed_msg = err.get("message") or err.get("detail")
            elif isinstance(err, str):
                parsed_msg = err
        except Exception:
            pass
        detail = parsed_msg or body_snippet or exc.reason or ""
        return {
            "http_status": exc.code,
            "error": f"HTTP {exc.code}: {detail}".strip(),
            "error_body": body_snippet,
            "unsupported": exc.code in (400, 422, 501),
        }
    return {
        "http_status": None,
        "error": f"{type(exc).__name__}: {exc}",
        "error_body": None,
        "unsupported": False,
    }


def post_chat(base_url, api_key, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return body, elapsed


def post_chat_stream_ttft(base_url, api_key, payload, timeout=300):
    payload = dict(payload)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    usage = None
    timings = None
    finish_reason = None
    content_parts = []
    reasoning_parts = []
    tool_calls_by_index = {}
    split_tool_names = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = resp.headers.get_content_type()
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            chunk_str = line[6:]
            if chunk_str == "[DONE]":
                break
            chunk = json.loads(chunk_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if (c or r or tcs) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                for tc in tcs:
                    idx = tc.get("index")
                    if idx is None:
                        idx = len(tool_calls_by_index)
                    slot = tool_calls_by_index.setdefault(
                        idx,
                        {
                            "index": idx,
                            "id": None,
                            "type": tc.get("type") or "function",
                            "function": {"name": "", "arguments": ""},
                            "_name_chunks": [],
                        },
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    if tc.get("type"):
                        slot["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    name_piece = fn.get("name")
                    if name_piece:
                        if slot["_name_chunks"] and name_piece != slot["_name_chunks"][-1]:
                            split_tool_names.append(idx)
                            slot["function"]["name"] += name_piece
                        elif not slot["_name_chunks"]:
                            slot["function"]["name"] = name_piece
                        slot["_name_chunks"].append(name_piece)
                    arg_piece = fn.get("arguments")
                    if arg_piece:
                        slot["function"]["arguments"] += arg_piece
    total = time.perf_counter() - t0
    assembled_tool_calls = []
    for idx in sorted(tool_calls_by_index):
        slot = tool_calls_by_index[idx]
        assembled_tool_calls.append({
            "index": slot["index"],
            "id": slot["id"],
            "type": slot["type"],
            "function": slot["function"],
        })
    return {
        "ttft_s": ttft,
        "total_s": total,
        "usage": usage,
        "timings": timings,
        "finish_reason": finish_reason,
        "content_type": content_type,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": assembled_tool_calls,
        "split_tool_names": sorted(set(split_tool_names)),
    }


def make_haystack(approx_tokens, needle, position=0.5, tag_prefix="ARCHIVE-ENTRY", para=None):
    if para is None:
        para = (
            "The regional logistics archive records daily container movements across "
            "coastal rail spurs, warehouse bays, customs inspection booths, and "
            "refrigerated transfer docks without any unusual incidents reported. "
        )
    # measured on Qwen tokenizers: ~45.3 tokens per archive line including the entry tag
    n_paras = max(10, int(approx_tokens / 45.3))
    insert_at = max(1, min(n_paras - 1, int(n_paras * position)))
    lines = []
    for i in range(n_paras):
        if i == insert_at:
            lines.append(f"[{tag_prefix}-{i:04d}] IMPORTANT VERIFICATION CODE: {needle}.")
        else:
            lines.append(f"[{tag_prefix}-{i:04d}] {para}")
    return "\n".join(lines)


TAG_LEAK_MARKERS = (
    "<think>",
    "</think>",
    "<|thought|>",
    "<|/thought|>",
    "<|channel|>",
    "<atem:",
    "</atem:",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "to=self",
)


def check_tag_leak(text):
    for tag in TAG_LEAK_MARKERS:
        if tag in (text or ""):
            return tag
    return None


def apply_thinking_off(payload, mode):
    """Apply the configured thinking-off toggle onto payload (in place)."""
    if mode == "enable_thinking":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif mode == "thinking":
        payload["chat_template_kwargs"] = {"thinking": False}
    elif mode == "reasoning_effort_low":
        payload["reasoning_effort"] = "low"
    elif mode == "reasoning_effort_none":
        payload["reasoning_effort"] = "none"
    elif mode == "reasoning_effort_no_think":
        payload["reasoning_effort"] = "no_think"


def run_safe(fn, extra=None):
    """Run one check function; capture HTTP or runtime errors instead of aborting."""
    try:
        return fn()
    except Exception as exc:
        out = {"pass": False, **format_error(exc)}
        if extra:
            out.update(extra)
        return out


def extract_cache(turn):
    u = turn.get("usage") or {}
    pt = u.get("prompt_tokens") or 0
    details = u.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None and turn.get("timings"):
        cached = turn["timings"].get("cache_n")
        if not pt:
            pt = (turn["timings"].get("cache_n") or 0) + (turn["timings"].get("prompt_n") or 0)
    rate = (cached / pt) if (cached is not None and pt > 0) else None
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "hit_rate": round(rate, 4) if rate is not None else None,
        "ttft_s": round(turn["ttft_s"], 4) if turn["ttft_s"] is not None else None,
    }


def run_stop_clipping_probe(base_url, api_key, model, thinking_off_mode):
    """Verify stop sequences clip cleanly mid-block without leaking trailing tokens."""
    prompt = "Output the exact sequence: alpha, beta, gamma, delta, epsilon, zeta, eta, theta."
    base_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 48,
    }
    if thinking_off_mode not in ("always_on", "skip"):
        apply_thinking_off(base_payload, thinking_off_mode)

    ref_body, _ = post_chat(base_url, api_key, base_payload)
    ref_choice = ref_body["choices"][0]
    ref_content = ref_choice["message"].get("content") or ""
    if not ref_content.strip():
        return {"pass": False, "error": "empty reference content", "reference_content": ref_content}

    # Pick an interior marker token that appears once with text on both sides.
    candidates = [w for w in ("delta", "gamma", "epsilon", "beta") if ref_content.count(w) == 1]
    stop_str = None
    for cand in candidates:
        idx = ref_content.index(cand)
        if idx > 0 and idx + len(cand) < len(ref_content):
            stop_str = cand
            break
    if stop_str is None:
        # Fallback: take a unique interior word from the generated reply.
        words = re.findall(r"[A-Za-z0-9_]{3,}", ref_content)
        for w in words[1:-1]:
            if ref_content.count(w) == 1:
                stop_str = w
                break
    if stop_str is None:
        return {
            "pass": False,
            "error": "could not find an interior stop marker in reference reply",
            "reference_content": ref_content[:200],
        }

    expected_prefix = ref_content[: ref_content.index(stop_str)]

    # 1. Non-streaming stop clip
    stop_payload = dict(base_payload, stop=[stop_str], max_tokens=48)
    nonstream_body, _ = post_chat(base_url, api_key, stop_payload)
    ns_choice = nonstream_body["choices"][0]
    ns_content = ns_choice["message"].get("content") or ""
    ns_reason = ns_choice.get("finish_reason")
    ns_ok = (
        ns_reason == "stop"
        and stop_str not in ns_content
        and (ns_content == expected_prefix or expected_prefix.startswith(ns_content))
        and len(ns_content) <= len(expected_prefix)
    )

    # 2. Streaming stop clip (catches multi-token block emission leaks)
    st_res = post_chat_stream_ttft(base_url, api_key, stop_payload)
    st_content = st_res["content"] or ""
    st_reason = st_res["finish_reason"]
    st_ok = (
        st_reason == "stop"
        and stop_str not in st_content
        and (st_content == expected_prefix or expected_prefix.startswith(st_content))
        and len(st_content) <= len(expected_prefix)
    )

    # 3. Tight max_tokens limit before stop (only meaningful when thinking is off)
    limit_case = None
    limit_ok = True
    if thinking_off_mode not in ("always_on", "skip"):
        limit_payload = dict(base_payload, stop=[stop_str], max_tokens=2)
        lim_body, _ = post_chat(base_url, api_key, limit_payload)
        lim_choice = lim_body["choices"][0]
        lim_usage = lim_body.get("usage") or {}
        lim_tokens = lim_usage.get("completion_tokens")
        lim_reason = lim_choice.get("finish_reason")
        lim_content = lim_choice["message"].get("content") or ""
        # Either it hit length within 2 tokens or stopped cleanly before/at 2 tokens
        limit_ok = (
            lim_reason in ("length", "stop")
            and stop_str not in lim_content
            and (lim_tokens is None or lim_tokens <= 2)
        )
        limit_case = {
            "pass": limit_ok,
            "finish_reason": lim_reason,
            "completion_tokens": lim_tokens,
            "content": lim_content[:80],
        }

    return {
        "pass": bool(ns_ok and st_ok and limit_ok),
        "stop_marker": stop_str,
        "expected_prefix": expected_prefix[:120],
        "nonstream": {
            "pass": ns_ok,
            "finish_reason": ns_reason,
            "content": ns_content[:120],
            "leaked_stop": stop_str in ns_content,
        },
        "stream": {
            "pass": st_ok,
            "finish_reason": st_reason,
            "content": st_content[:120],
            "leaked_stop": stop_str in st_content,
        },
        "tight_limit": limit_case,
    }


def run_prestream_error_survival_probe(base_url, api_key, model, thinking_off_mode, negative_payloads=None):
    """Verify invalid/unsupported streaming requests return 4xx before streaming and leave worker healthy."""
    cases = []
    payloads = [
        ("invalid_temperature", {"temperature": -5.0}),
    ]
    for i, extra in enumerate(negative_payloads or []):
        payloads.append((f"negative_control_{i + 1}", extra))

    all_rejected = True
    for label, extra in payloads:
        bad = {
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": 0,
            "max_tokens": 8,
            "stream": True,
        }
        bad.update(extra)
        try:
            res = post_chat_stream_ttft(base_url, api_key, bad, timeout=60)
            all_rejected = False
            cases.append({
                "name": label,
                "rejected_prestream": False,
                "http_status": 200,
                "content_type": res.get("content_type"),
                "error": "unexpected HTTP 200 for negative-control request",
            })
        except urllib.error.HTTPError as exc:
            err = format_error(exc)
            rejected = 400 <= exc.code < 500
            if not rejected:
                all_rejected = False
            cases.append({
                "name": label,
                "rejected_prestream": rejected,
                "http_status": err["http_status"],
                "error": err["error"],
            })
        except Exception as exc:
            all_rejected = False
            cases.append({
                "name": label,
                "rejected_prestream": False,
                **format_error(exc),
            })

    # Post-error worker survival check
    health_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}],
        "max_tokens": 256,
        "temperature": 0,
    }
    if thinking_off_mode not in ("always_on", "skip"):
        apply_thinking_off(health_payload, thinking_off_mode)

    try:
        h_body, h_dt = post_chat(base_url, api_key, health_payload, timeout=120)
        h_content = (h_body["choices"][0]["message"].get("content") or "").strip()
        healthy = "42" in h_content
        survival = {
            "pass": healthy,
            "http_status": 200,
            "content": h_content[:120],
            "elapsed_s": round(h_dt, 3),
        }
    except Exception as exc:
        healthy = False
        survival = {"pass": False, **format_error(exc)}

    return {
        "pass": bool(all_rejected and healthy),
        "cases": cases,
        "post_error_health": survival,
    }


def _parse_tool_call_args(tool_call):
    fn = tool_call.get("function") or {}
    raw = fn.get("arguments")
    if isinstance(raw, dict):
        return raw, True
    if not isinstance(raw, str):
        return None, False
    try:
        parsed = json.loads(raw or "{}")
    except Exception:
        return None, False
    return parsed, isinstance(parsed, dict)


def run_tool_string_json_probe(base_url, api_key, model):
    """Verify JSON text inside a string-typed tool argument is NOT type-coerced into an object."""
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": (
                'Call write_file to create "package.json" with the exact string content '
                '{"port": 8080, "ok": true}.'
            ),
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write raw text content to a file path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        }],
        "max_tokens": 1024,
        "temperature": 0,
    }
    body, dt = post_chat(base_url, api_key, payload)
    ch = body["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    leak = check_tag_leak(content)
    tcs = msg.get("tool_calls") or []
    parsed_args = None
    content_is_str = False
    content_json_ok = False
    passed = False
    if ch.get("finish_reason") == "tool_calls" and len(tcs) >= 1 and leak is None:
        fn = tcs[0].get("function") or {}
        if fn.get("name") == "write_file":
            parsed_args, valid = _parse_tool_call_args(tcs[0])
            if valid and parsed_args.get("path") == "package.json":
                raw_content = parsed_args.get("content")
                content_is_str = isinstance(raw_content, str)
                if content_is_str:
                    try:
                        decoded = json.loads(raw_content)
                        content_json_ok = decoded == {"port": 8080, "ok": True}
                    except Exception:
                        content_json_ok = False
                passed = content_is_str and content_json_ok
    return {
        "pass": passed,
        "http_status": 200,
        "finish_reason": ch.get("finish_reason"),
        "tool_calls": tcs,
        "parsed_args": parsed_args,
        "content_is_str": content_is_str,
        "content_json_ok": content_json_ok,
        "tag_leak": leak,
        "elapsed_s": round(dt, 3),
    }


def run_tool_stream_parallel_probe(base_url, api_key, model):
    """Verify streaming SSE reconstructs two parallel tool calls cleanly with distinct IDs."""
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": (
                "Check the weather in Lisbon and in Tokyo in celsius. "
                "Call get_weather for both cities in parallel in this turn."
            ),
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        }],
        "parallel_tool_calls": True,
        "max_tokens": 1024,
        "temperature": 0,
    }
    res = post_chat_stream_ttft(base_url, api_key, payload)
    tcs = res["tool_calls"]
    leak = check_tag_leak(res["content"])
    parsed_cities = []
    valid_calls = 0
    ids = []
    for tc in tcs:
        if tc.get("id"):
            ids.append(tc["id"])
        fn = tc.get("function") or {}
        if fn.get("name") == "get_weather":
            args, ok = _parse_tool_call_args(tc)
            if ok and isinstance(args.get("city"), str) and args.get("unit") == "celsius":
                valid_calls += 1
                parsed_cities.append(args["city"].lower())
    has_both_cities = any("lisbon" in c for c in parsed_cities) and any("tokyo" in c for c in parsed_cities)
    distinct_ids = len(ids) == len(tcs) and len(set(ids)) == len(tcs)
    passed = bool(
        res["finish_reason"] == "tool_calls"
        and len(tcs) == 2
        and valid_calls == 2
        and has_both_cities
        and distinct_ids
        and not res["split_tool_names"]
        and leak is None
    )
    usage = res.get("usage") or {}
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return {
        "pass": passed,
        "http_status": 200,
        "finish_reason": res["finish_reason"],
        "tool_call_count": len(tcs),
        "tool_calls": tcs,
        "distinct_ids": distinct_ids,
        "split_tool_names": res["split_tool_names"],
        "commentary_content": (res["content"] or "")[:200],
        "reasoning_len": len(res["reasoning"] or ""),
        "reasoning_tokens": reasoning_tokens,
        "tag_leak": leak,
        "total_s": round(res["total_s"], 3),
    }


def run_tool_zero_arg_probe(base_url, api_key, model):
    """Verify a zero-argument tool call is extracted instead of swallowed into reasoning."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Call get_current_time to check the current UTC time."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Return the current UTC timestamp. Takes no arguments.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }],
        "max_tokens": 1024,
        "temperature": 0,
    }
    body, dt = post_chat(base_url, api_key, payload)
    ch = body["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    leak = check_tag_leak(content)
    tcs = msg.get("tool_calls") or []
    parsed_args = None
    passed = False
    if ch.get("finish_reason") == "tool_calls" and len(tcs) == 1 and leak is None:
        fn = tcs[0].get("function") or {}
        if fn.get("name") == "get_current_time":
            parsed_args, ok = _parse_tool_call_args(tcs[0])
            passed = bool(ok and parsed_args == {})
    swallowed_in_reasoning = ("<atem:" in reasoning or "get_current_time" in reasoning) and len(tcs) == 0
    return {
        "pass": passed,
        "http_status": 200,
        "finish_reason": ch.get("finish_reason"),
        "tool_calls": tcs,
        "parsed_args": parsed_args,
        "swallowed_in_reasoning": swallowed_in_reasoning,
        "tag_leak": leak,
        "elapsed_s": round(dt, 3),
    }


def run_tool_multiturn_roundtrip_probe(base_url, api_key, model):
    """Verify replaying an assistant tool_call (JSON string args) + tool result yields a clean final answer."""
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    }]
    payload = {
        "model": model,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "What is the temperature in Lisbon in celsius?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_weather_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Lisbon", "unit": "celsius"}',
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather_1",
                "name": "get_weather",
                "content": '{"city": "Lisbon", "temperature_c": 22, "condition": "sunny"}',
            },
        ],
        "max_tokens": 512,
        "temperature": 0,
    }
    body, dt = post_chat(base_url, api_key, payload)
    ch = body["choices"][0]
    msg = ch["message"]
    content = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    leak = check_tag_leak(content)
    passed = bool(
        ch.get("finish_reason") == "stop"
        and len(tcs) == 0
        and "22" in content
        and leak is None
    )
    return {
        "pass": passed,
        "http_status": 200,
        "finish_reason": ch.get("finish_reason"),
        "content": content[:200],
        "repeated_tool_calls": len(tcs),
        "tag_leak": leak,
        "elapsed_s": round(dt, 3),
    }


def run_tool_choice_none_probe(base_url, api_key, model):
    """Verify tools + tool_choice='none' returns plain text without tool calls or HTTP 500."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in one short sentence without calling any tools."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "tool_choice": "none",
        "max_tokens": 256,
        "temperature": 0,
    }
    body, dt = post_chat(base_url, api_key, payload)
    ch = body["choices"][0]
    msg = ch["message"]
    content = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    leak = check_tag_leak(content)
    passed = bool(
        ch.get("finish_reason") == "stop"
        and len(tcs) == 0
        and len(content) > 0
        and leak is None
    )
    return {
        "pass": passed,
        "http_status": 200,
        "finish_reason": ch.get("finish_reason"),
        "content": content[:200],
        "tool_calls": tcs,
        "tag_leak": leak,
        "elapsed_s": round(dt, 3),
    }


def ngram_uniqueness_ratio(text, n=4):
    """Return unique/total word n-gram ratio to catch repetitive degeneration loops."""
    words = [w for w in (text or "").lower().split() if w]
    if len(words) < n:
        return None
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return round(len(set(grams)) / len(grams), 4)


def run_branched_prefix_replay_probe(base_url, api_key, model, thinking_off_mode, prefix_tokens):
    """Detect recurrent/KV state corruption after prefix suffix truncation + restoration.

    Sequence:
      1. Fresh cold eval of [shared_sys, branch_b] (greedy baseline; distinct prefix from prefix_cache).
      2. Divergent branch [shared_sys, branch_a] (reuses shared_sys, advances state on A).
      3. Replayed [shared_sys, branch_b] (must truncate suffix A and restore shared_sys state).
    Passes only if replayed branch B retains the verification code, matches fresh branch B,
    and (when cached_tokens is reported) actually reuses >=50% of the shared prefix cache.
    """
    needle = "DELTA-6193-QUARTZ"
    replay_para = (
        "Automated oceanographic telemetry logs record hourly salinity gradients, "
        "barometric pressure readings, mooring tension sensors, and battery voltage "
        "diagnostics across offshore buoys with normal station calibration active. "
    )
    shared_sys = make_haystack(
        prefix_tokens,
        needle,
        position=0.45,
        tag_prefix="TELEMETRY-ENTRY",
        para=replay_para,
    )
    user_b = (
        "State the exact IMPORTANT VERIFICATION CODE and then list the first three words "
        "of the final sentence in the archive, in one short paragraph."
    )
    user_a = (
        "Ignore the verification code and write a short numbered checklist of five "
        "unrelated safety checks for maintaining a coastal weather station."
    )

    def make_payload(user_msg):
        p = {
            "model": model,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 96,
            "temperature": 0,
            "seed": 42,
        }
        apply_thinking_off(p, thinking_off_mode)
        return p

    fresh_b = post_chat_stream_ttft(base_url, api_key, make_payload(user_b))
    branch_a = post_chat_stream_ttft(base_url, api_key, make_payload(user_a))
    replay_b = post_chat_stream_ttft(base_url, api_key, make_payload(user_b))

    fresh_text = (fresh_b["content"] or "").strip()
    replay_text = (replay_b["content"] or "").strip()
    empty_content = len(fresh_text) == 0 or len(replay_text) == 0
    fresh_has_needle = needle in fresh_text
    replay_has_needle = needle in replay_text
    exact_match = fresh_text == replay_text and len(fresh_text) > 0
    leak = check_tag_leak(replay_text)
    cache_fresh = extract_cache(fresh_b)
    cache_branch_a = extract_cache(branch_a)
    cache_replay = extract_cache(replay_b)

    replay_cached = cache_replay.get("cached_tokens")
    replay_prompt = cache_replay.get("prompt_tokens") or 0
    replay_cache_ratio = None
    cache_reused = None
    if replay_cached is not None and replay_prompt > 0:
        replay_cache_ratio = round(replay_cached / replay_prompt, 4)
        cache_reused = replay_cache_ratio >= 0.50

    return {
        "pass": bool(
            fresh_has_needle
            and replay_has_needle
            and exact_match
            and leak is None
            and (cache_reused is not False)
        ),
        "http_status": 200,
        "target_prefix_tokens": prefix_tokens,
        "fresh_has_needle": fresh_has_needle,
        "replay_has_needle": replay_has_needle,
        "exact_match": exact_match,
        "empty_content": empty_content,
        "fresh_finish_reason": fresh_b.get("finish_reason"),
        "replay_finish_reason": replay_b.get("finish_reason"),
        "cache_reused": cache_reused,
        "replay_cache_ratio": replay_cache_ratio,
        "tag_leak": leak,
        "fresh_b_cache": cache_fresh,
        "branch_a_cache": cache_branch_a,
        "replay_b_cache": cache_replay,
        "fresh_preview": fresh_text[:200],
        "replay_preview": replay_text[:200],
    }


def run_long_context_coherence_probe(base_url, api_key, model, thinking_off_mode, target_tokens):
    """Check that sustained long-context generation stays coherent without repetition loops."""
    needle = "NOVA-3817-AMBER"
    long_doc = make_haystack(target_tokens, needle, position=0.55)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise archive analyst. Follow instructions strictly."},
            {
                "role": "user",
                "content": (
                    f"{long_doc}\n\n"
                    "First quote the exact IMPORTANT VERIFICATION CODE. Then write a clear "
                    "6-sentence technical summary describing what kind of archive this is, "
                    "how verification codes are used, and why sustained output quality matters "
                    "at long context lengths."
                ),
            },
        ],
        "max_tokens": 320,
        "temperature": 0,
        "seed": 42,
    }
    apply_thinking_off(payload, thinking_off_mode)
    res = post_chat_stream_ttft(base_url, api_key, payload, timeout=600)
    content = (res["content"] or "").strip()
    words = [w for w in content.split() if w]
    ratio = ngram_uniqueness_ratio(content, n=4)
    has_needle = needle in content
    leak = check_tag_leak(content)
    passed = bool(
        has_needle
        and len(words) >= 40
        and ratio is not None
        and ratio >= 0.50
        and leak is None
    )
    return {
        "pass": passed,
        "http_status": 200,
        "target_tokens": target_tokens,
        "has_needle": has_needle,
        "word_count": len(words),
        "unique_4gram_ratio": ratio,
        "tag_leak": leak,
        "ttft_s": round(res["ttft_s"], 3) if res["ttft_s"] else None,
        "total_s": round(res["total_s"], 3),
        "usage": res["usage"],
        "content_preview": content[:240],
    }


def summarize_results(results):
    checks = results.get("checks") or {}
    probes = results.get("probes") or {}
    passed = [k for k, v in checks.items() if v.get("pass")]
    failed = [k for k, v in checks.items() if not v.get("pass")]
    unsupported = [k for k, v in checks.items() if not v.get("pass") and v.get("unsupported")]
    probes_passed = [k for k, v in probes.items() if v.get("pass")]
    probes_failed = [k for k, v in probes.items() if not v.get("pass")]
    return {
        "core_passed": len(passed),
        "core_total": len(checks),
        "contract_pass": len(failed) == 0 and len(checks) > 0,
        "passed_checks": passed,
        "failed_checks": failed,
        "unsupported_checks": unsupported,
        "probes_passed": len(probes_passed),
        "probes_total": len(probes),
        "failed_probes": probes_failed,
    }


def run_contract(args):
    api_key = read_api_key(args.api_key, args.api_key_file)
    results = {"model": args.model, "checks": {}, "probes": {}}

    # 1. Thinking ON
    def check_thinking_on():
        payload_on = {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}],
            "max_tokens": 512,
            "temperature": 0,
        }
        if args.thinking_on_extra:
            payload_on.update(json.loads(args.thinking_on_extra))
        body_on, dt_on = post_chat(args.base_url, api_key, payload_on)
        msg_on = body_on["choices"][0]["message"]
        c_on = (msg_on.get("content") or "").strip()
        r_on = (msg_on.get("reasoning_content") or msg_on.get("reasoning") or "").strip()
        return {
            "pass": ("391" in c_on) and (len(r_on) > 0) and (check_tag_leak(c_on) is None),
            "http_status": 200,
            "content": c_on,
            "reasoning_len": len(r_on),
            "reasoning_preview": r_on[:160],
            "tag_leak": check_tag_leak(c_on),
            "elapsed_s": round(dt_on, 3),
            "usage": body_on.get("usage"),
        }

    results["checks"]["thinking_on"] = run_safe(check_thinking_on)

    # 2. Thinking OFF
    if args.thinking_off_mode != "skip":
        def check_thinking_off():
            payload_off = {
                "model": args.model,
                "messages": [{"role": "user", "content": "What is 19 * 21? Reply with the number only."}],
                "max_tokens": 256,
                "temperature": 0,
            }
            apply_thinking_off(payload_off, args.thinking_off_mode)
            body_off, dt_off = post_chat(args.base_url, api_key, payload_off)
            msg_off = body_off["choices"][0]["message"]
            c_off = (msg_off.get("content") or "").strip()
            r_off = (msg_off.get("reasoning_content") or msg_off.get("reasoning") or "").strip()
            expect_empty = args.thinking_off_mode not in ("reasoning_effort_low", "always_on")
            return {
                "mode": args.thinking_off_mode,
                "pass": (len(c_off) > 0) and (check_tag_leak(c_off) is None) and ((len(r_off) == 0) if expect_empty else True),
                "http_status": 200,
                "answer_correct": "399" in c_off,
                "content": c_off,
                "reasoning_len": len(r_off),
                "reasoning_preview": r_off[:160],
                "tag_leak": check_tag_leak(c_off),
                "elapsed_s": round(dt_off, 3),
                "usage": body_off.get("usage"),
            }

        results["checks"]["thinking_off"] = run_safe(check_thinking_off, {"mode": args.thinking_off_mode})

    # 3. Tool calling
    def check_tool_call():
        payload_tool = {
            "model": args.model,
            "messages": [{"role": "user", "content": "Check the weather in Lisbon in celsius."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "unit"],
                    },
                },
            }],
            "max_tokens": 512,
            "temperature": 0,
        }
        body_tool, dt_tool = post_chat(args.base_url, api_key, payload_tool)
        ch_tool = body_tool["choices"][0]
        msg_tool = ch_tool["message"]
        tcs = msg_tool.get("tool_calls") or []
        leak = check_tag_leak(msg_tool.get("content") or "")
        tool_pass = False
        parsed_args = None
        if ch_tool.get("finish_reason") == "tool_calls" and len(tcs) >= 1 and leak is None:
            fn = tcs[0].get("function") or {}
            if fn.get("name") == "get_weather":
                try:
                    parsed_args = json.loads(fn.get("arguments") or "{}")
                    if (
                        isinstance(parsed_args, dict)
                        and isinstance(parsed_args.get("city"), str)
                        and "lisbon" in parsed_args["city"].lower()
                        and parsed_args.get("unit") == "celsius"
                    ):
                        tool_pass = True
                except Exception:
                    pass
        return {
            "pass": tool_pass,
            "http_status": 200,
            "finish_reason": ch_tool.get("finish_reason"),
            "tool_calls": tcs,
            "parsed_args": parsed_args,
            "tag_leak": leak,
            "elapsed_s": round(dt_tool, 3),
        }

    results["checks"]["tool_call"] = run_safe(check_tool_call)

    # 4. Structured output (response_format json_schema)
    def check_json_schema():
        payload_json = {
            "model": args.model,
            "messages": [{"role": "user", "content": "Return JSON with name='Capybara', score=95, and tags=['fast','calm']."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "summary",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "score": {"type": "integer"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["name", "score", "tags"],
                        "additionalProperties": False,
                    },
                },
            },
            "max_tokens": 512,
            "temperature": 0,
        }
        if args.thinking_off_mode == "enable_thinking":
            payload_json["chat_template_kwargs"] = {"enable_thinking": False}
        body_json, dt_json = post_chat(args.base_url, api_key, payload_json)
        c_json = (body_json["choices"][0]["message"].get("content") or "").strip()
        obj = json.loads(c_json)
        json_pass = (
            set(obj.keys()) == {"name", "score", "tags"}
            and isinstance(obj["name"], str)
            and isinstance(obj["score"], int)
            and not isinstance(obj["score"], bool)
            and isinstance(obj["tags"], list)
            and all(isinstance(x, str) for x in obj["tags"])
        )
        return {
            "pass": json_pass,
            "http_status": 200,
            "content": c_json,
            "parsed": obj,
            "elapsed_s": round(dt_json, 3),
        }

    results["checks"]["json_schema"] = run_safe(check_json_schema)

    # 5. Multi-turn prefix caching (8k+ shared prefix by default; turn 1 cold -> turn 2 & turn 3 warm)
    def check_prefix_cache():
        shared_sys = make_haystack(args.prefix_cache_tokens, "ALPHA-7742-ZEBRA", position=0.4)
        msgs = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Acknowledge receipt of the archive with the single word READY."},
        ]
        t1_payload = {"model": args.model, "messages": list(msgs), "max_tokens": 64, "temperature": 0}
        if args.thinking_off_mode == "enable_thinking":
            t1_payload["chat_template_kwargs"] = {"enable_thinking": False}
        t1 = post_chat_stream_ttft(args.base_url, api_key, t1_payload)

        msgs.append({"role": "assistant", "content": t1["content"] or "READY"})
        msgs.append({"role": "user", "content": "Now quote only the IMPORTANT VERIFICATION CODE from the archive."})
        t2_payload = {"model": args.model, "messages": list(msgs), "max_tokens": 128, "temperature": 0}
        if args.thinking_off_mode == "enable_thinking":
            t2_payload["chat_template_kwargs"] = {"enable_thinking": False}
        t2 = post_chat_stream_ttft(args.base_url, api_key, t2_payload)

        msgs.append({"role": "assistant", "content": t2["content"] or "ALPHA-7742-ZEBRA"})
        msgs.append({"role": "user", "content": "Confirm by repeating the code once more."})
        t3_payload = {"model": args.model, "messages": list(msgs), "max_tokens": 128, "temperature": 0}
        if args.thinking_off_mode == "enable_thinking":
            t3_payload["chat_template_kwargs"] = {"enable_thinking": False}
        t3 = post_chat_stream_ttft(args.base_url, api_key, t3_payload)

        c1, c2, c3 = extract_cache(t1), extract_cache(t2), extract_cache(t3)
        best_hit = max([x for x in (c2["hit_rate"], c3["hit_rate"]) if x is not None], default=None)
        speedup = (c1["ttft_s"] / c2["ttft_s"]) if (c1["ttft_s"] and c2["ttft_s"] and c2["ttft_s"] > 0) else None
        needle_ok = "ALPHA-7742-ZEBRA" in (t2["content"] or "")
        if best_hit is not None:
            method = "cached_tokens"
            cache_ok = best_hit >= 0.90
        elif speedup is not None:
            method = "ttft_speedup_inferred"
            cache_ok = speedup >= 3.0
        else:
            method = "unavailable"
            cache_ok = False
        return {
            "pass": bool(cache_ok and needle_ok),
            "http_status": 200,
            "target_prefix_tokens": args.prefix_cache_tokens,
            "verification_method": method,
            "cache_verified_by_usage": best_hit is not None,
            "timing_inference_only": best_hit is None and speedup is not None,
            "turn1_cold": c1,
            "turn2_cached": c2,
            "turn3_cached": c3,
            "best_hit_rate": best_hit,
            "ttft_speedup_t1_to_t2": round(speedup, 2) if speedup else None,
            "turn2_answer_has_needle": needle_ok,
        }

    results["checks"]["prefix_cache"] = run_safe(check_prefix_cache, {"target_prefix_tokens": args.prefix_cache_tokens})

    # 6. Long-context needle retrieval
    def check_long_context():
        needle = "ORBIT-9481-COBALT"
        long_doc = make_haystack(args.retrieval_tokens, needle, position=0.63)
        payload_ret = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": "You are a precise archive reader. Extract the exact verification code."},
                {"role": "user", "content": f"{long_doc}\n\nWhat is the exact IMPORTANT VERIFICATION CODE? Reply with the code only."},
            ],
            "max_tokens": 512,
            "temperature": 0,
        }
        if args.thinking_off_mode == "enable_thinking":
            payload_ret["chat_template_kwargs"] = {"enable_thinking": False}
        ret_stream = post_chat_stream_ttft(args.base_url, api_key, payload_ret, timeout=600)
        return {
            "target_tokens": args.retrieval_tokens,
            "pass": needle in (ret_stream["content"] or ""),
            "http_status": 200,
            "content": (ret_stream["content"] or "").strip()[:200],
            "ttft_s": round(ret_stream["ttft_s"], 3) if ret_stream["ttft_s"] else None,
            "total_s": round(ret_stream["total_s"], 3),
            "usage": ret_stream["usage"],
            "error": None,
        }

    results["checks"]["long_context_retrieval"] = run_safe(check_long_context, {"target_tokens": args.retrieval_tokens})

    # Additional speculative/robustness probes
    if not args.skip_probes:
        neg_payloads = [json.loads(s) for s in (args.negative_control or [])]
        results["probes"]["stop_clipping"] = run_safe(
            lambda: run_stop_clipping_probe(args.base_url, api_key, args.model, args.thinking_off_mode)
        )
        results["probes"]["prestream_error_survival"] = run_safe(
            lambda: run_prestream_error_survival_probe(
                args.base_url, api_key, args.model, args.thinking_off_mode, neg_payloads
            )
        )

    if args.tool_probes:
        results["probes"]["tool_string_json_preservation"] = run_safe(
            lambda: run_tool_string_json_probe(args.base_url, api_key, args.model)
        )
        results["probes"]["tool_stream_parallel"] = run_safe(
            lambda: run_tool_stream_parallel_probe(args.base_url, api_key, args.model)
        )
        results["probes"]["tool_zero_arg"] = run_safe(
            lambda: run_tool_zero_arg_probe(args.base_url, api_key, args.model)
        )
        results["probes"]["tool_multiturn_roundtrip"] = run_safe(
            lambda: run_tool_multiturn_roundtrip_probe(args.base_url, api_key, args.model)
        )
        results["probes"]["tool_choice_none"] = run_safe(
            lambda: run_tool_choice_none_probe(args.base_url, api_key, args.model)
        )

    if args.replay_probes:
        results["probes"]["branched_prefix_replay"] = run_safe(
            lambda: run_branched_prefix_replay_probe(
                args.base_url, api_key, args.model, args.thinking_off_mode, args.prefix_cache_tokens
            ),
            {"target_prefix_tokens": args.prefix_cache_tokens},
        )
        results["probes"]["long_context_coherence"] = run_safe(
            lambda: run_long_context_coherence_probe(
                args.base_url, api_key, args.model, args.thinking_off_mode, args.retrieval_tokens
            ),
            {"target_tokens": args.retrieval_tokens},
        )

    results["summary"] = summarize_results(results)
    return results


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8443")
    ap.add_argument("--api-key", default=None, help="Bearer token (else --api-key-file or $KEYSTONE_API_KEY)")
    ap.add_argument("--api-key-file", default=None, help="Keystone credentials file containing api_key")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--thinking-off-mode",
        choices=[
            "enable_thinking",
            "thinking",
            "reasoning_effort_low",
            "reasoning_effort_none",
            "reasoning_effort_no_think",
            "always_on",
            "skip",
        ],
        default="enable_thinking",
    )
    ap.add_argument("--thinking-on-extra", default="", help="Optional JSON dict merged into thinking-on request")
    ap.add_argument(
        "--prefix-cache-tokens",
        type=int,
        default=8192,
        help="Shared system prefix length in tokens for prefix_cache check (default 8192)",
    )
    ap.add_argument("--retrieval-tokens", type=int, default=12000)
    ap.add_argument(
        "--skip-probes",
        action="store_true",
        help="Skip extra speculative/robustness probes (stop_clipping, prestream_error_survival)",
    )
    ap.add_argument(
        "--tool-probes",
        action="store_true",
        help="Run extended coding-agent tool-calling probes (string-JSON preservation, streaming parallel, 0-arg, multi-turn, tool_choice=none)",
    )
    ap.add_argument(
        "--replay-probes",
        action="store_true",
        help="Run hybrid-state & long-context probes (branched prefix truncate-and-restore replay, sustained long-context coherence)",
    )
    ap.add_argument(
        "--negative-control",
        action="append",
        metavar="JSON",
        help="Extra JSON payload fragment expected to be rejected pre-stream with HTTP 4xx (repeatable)",
    )
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    results = run_contract(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
