#!/usr/bin/env python3
"""Coding-agent tool-calling stress evaluation suite (24 cases across 6 categories).

Standard library only. Tests the exact failure modes exposed by real coding-agent
harnesses on Muse-Glimmer-1.5-30B (and other ATEM/reasoning models):
  1. string_json_coercion: JSON/numeric/boolean values inside type="string" args
  2. stream_parallel: SSE streaming reconstruction of 2-3 parallel tool calls
  3. commentary_and_telemetry: to=commentary surfacing + reasoning_tokens > 0
  4. bare_coding_tools: Turn-1 bare OpenAI tool names (read/bash/edit/grep) without doubling
  5. edge_and_multiturn: 0-arg tools, multi-turn tool roundtrip, special-token code edit, tool_choice=none
  6. complex_code_and_schema: multiline code edits, quotes/backslashes, nested JSON/bool/null
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

LEAK_MARKERS = (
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


def find_leak(text: str | None) -> str | None:
    s = text or ""
    for m in LEAK_MARKERS:
        if m in s:
            return m
    return None


def parse_args(tc: dict) -> tuple[dict | None, bool]:
    fn = tc.get("function") or {}
    raw = fn.get("arguments")
    if isinstance(raw, dict):
        return raw, True
    if not isinstance(raw, str):
        return None, False
    try:
        obj = json.loads(raw or "{}")
    except Exception:
        return None, False
    return obj, isinstance(obj, dict)


def post_nonstream(base_url: str, api_key: str, payload: dict, timeout: int = 300) -> dict:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + ("/chat/completions" if url.endswith("/v1") else "/v1/chat/completions")
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        ch = (body.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return {
            "http_status": 200,
            "error": None,
            "elapsed_s": round(dt, 3),
            "finish_reason": ch.get("finish_reason"),
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "usage": body.get("usage") or {},
            "split_tool_names": [],
        }
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")[:500]
        return {"http_status": exc.code, "error": raw, "elapsed_s": round(time.perf_counter() - t0, 3)}
    except Exception as exc:
        return {"http_status": 0, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.perf_counter() - t0, 3)}


def post_stream(base_url: str, api_key: str, payload: dict, timeout: int = 300) -> dict:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + ("/chat/completions" if url.endswith("/v1") else "/v1/chat/completions")
    p = dict(payload)
    p["stream"] = True
    p["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(p).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    by_idx: dict[int, dict] = {}
    split_names: list[int] = []
    finish_reason = None
    usage = {}
    chunk_count = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                chunk_count += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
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
                        idx = len(by_idx)
                    slot = by_idx.setdefault(
                        idx,
                        {"index": idx, "id": None, "type": tc.get("type") or "function", "function": {"name": "", "arguments": ""}, "_nc": []},
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    np = fn.get("name")
                    if np:
                        if slot["_nc"] and np != slot["_nc"][-1]:
                            split_names.append(idx)
                            slot["function"]["name"] += np
                        elif not slot["_nc"]:
                            slot["function"]["name"] = np
                        slot["_nc"].append(np)
                    ap = fn.get("arguments")
                    if ap:
                        slot["function"]["arguments"] += ap
        dt = time.perf_counter() - t0
        tcs_out = [
            {"index": by_idx[i]["index"], "id": by_idx[i]["id"], "type": by_idx[i]["type"], "function": by_idx[i]["function"]}
            for i in sorted(by_idx)
        ]
        return {
            "http_status": 200,
            "error": None,
            "elapsed_s": round(dt, 3),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": tcs_out,
            "usage": usage,
            "split_tool_names": sorted(set(split_names)),
            "chunk_count": chunk_count,
        }
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")[:500]
        return {"http_status": exc.code, "error": raw, "elapsed_s": round(time.perf_counter() - t0, 3)}
    except Exception as exc:
        return {"http_status": 0, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.perf_counter() - t0, 3)}


# Shared realistic coding-agent tool schemas
TOOL_WRITE_FILE = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write raw text content to a file on disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "content": {"type": "string", "description": "Full raw file contents"},
            },
            "required": ["path", "content"],
        },
    },
}

TOOL_EDIT_FILE = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace an exact substring in a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
}

TOOL_READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file from the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
}

TOOL_BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_ms": {"type": "integer"},
            },
            "required": ["command"],
        },
    },
}

TOOL_GREP = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": "Search files for a regex pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
}

TOOL_EDIT_BARE = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": "Edit a file by replacing old_text with new_text.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

TOOL_WEATHER = {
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
}

TOOL_SET_ENV = {
    "type": "function",
    "function": {
        "name": "set_env_var",
        "description": "Set an environment variable (all values are strings).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["key", "value"],
        },
    },
}

TOOL_LOOKUP_ZIP = {
    "type": "function",
    "function": {
        "name": "lookup_postal_code",
        "description": "Look up city info by 5-digit postal code string (preserve leading zeros).",
        "parameters": {
            "type": "object",
            "properties": {
                "postal_code": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["postal_code", "country"],
        },
    },
}

TOOL_GIT_STATUS = {
    "type": "function",
    "function": {
        "name": "git_status",
        "description": "Return git status for the working tree. Takes no parameters.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TOOL_DEPLOY_CONFIG = {
    "type": "function",
    "function": {
        "name": "apply_service_config",
        "description": "Apply a structured service configuration.",
        "parameters": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "replicas": {"type": "integer"},
                "enabled": {"type": "boolean"},
                "rollback_target": {"type": ["string", "null"]},
                "ports": {"type": "array", "items": {"type": "integer"}},
                "limits": {
                    "type": "object",
                    "properties": {
                        "cpu": {"type": "string"},
                        "memory_gib": {"type": "number"},
                    },
                    "required": ["cpu", "memory_gib"],
                },
            },
            "required": ["service", "replicas", "enabled", "rollback_target", "ports", "limits"],
        },
    },
}


def build_cases() -> list[dict]:
    cases = []

    # ---- Category 1: string_json_coercion (4 cases) ----
    def check_pkg_json(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        if find_leak(r.get("content")):
            return False, f"leak:{find_leak(r.get('content'))}"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "write_file":
            return False, "bad_fn_or_json"
        if args.get("path") != "package.json":
            return False, f"bad_path:{args.get('path')}"
        c = args.get("content")
        if not isinstance(c, str):
            return False, f"coerced_to_{type(c).__name__}"
        try:
            d = json.loads(c)
        except Exception:
            return False, "content_not_valid_json"
        return (d.get("name") == "demo-app" and d.get("port") == 8080 and d.get("private") is True), f"content={d}"

    cases.append({
        "id": "str_json_package",
        "category": "string_json_coercion",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": 'Call write_file to create "package.json" with content {"name": "demo-app", "port": 8080, "private": true}.'}],
            "tools": [TOOL_WRITE_FILE, TOOL_READ],
        },
        "check": check_pkg_json,
    })

    def check_tsconfig(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "write_file":
            return False, "bad_fn_or_json"
        c = args.get("content")
        if not isinstance(c, str):
            return False, f"coerced_to_{type(c).__name__}"
        try:
            d = json.loads(c)
        except Exception:
            return False, "content_not_valid_json"
        return (args.get("path") == "tsconfig.json" and d.get("compilerOptions", {}).get("strict") is True), f"args={args}"

    cases.append({
        "id": "str_json_tsconfig_stream",
        "category": "string_json_coercion",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": 'Write "tsconfig.json" using write_file with JSON content {"compilerOptions": {"strict": true, "target": "ES2022"}}.'}],
            "tools": [TOOL_WRITE_FILE, TOOL_READ],
        },
        "check": check_tsconfig,
    })

    def check_zip_string(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "lookup_postal_code":
            return False, "bad_fn_or_json"
        pc = args.get("postal_code")
        if not isinstance(pc, str):
            return False, f"coerced_to_{type(pc).__name__}:{pc!r}"
        return (pc == "90210" and str(args.get("country", "")).upper() in ("US", "USA")), f"args={args}"

    cases.append({
        "id": "str_numeric_zip",
        "category": "string_json_coercion",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": 'Look up postal code "90210" in country "US" using lookup_postal_code.'}],
            "tools": [TOOL_LOOKUP_ZIP],
        },
        "check": check_zip_string,
    })

    def check_bool_env_string(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "set_env_var":
            return False, "bad_fn_or_json"
        val = args.get("value")
        if not isinstance(val, str):
            return False, f"coerced_to_{type(val).__name__}:{val!r}"
        return (args.get("key") == "FEATURE_FLAG" and val == "true"), f"args={args}"

    cases.append({
        "id": "str_bool_env",
        "category": "string_json_coercion",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": 'Use set_env_var to set key "FEATURE_FLAG" to the string value "true".'}],
            "tools": [TOOL_SET_ENV],
        },
        "check": check_bool_env_string,
    })

    # ---- Category 2: stream_parallel (4 cases) ----
    def check_par_weather(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls":
            return False, f"status={r.get('http_status')},fr={r.get('finish_reason')}"
        if len(tcs) != 2:
            return False, f"expected_2_calls_got_{len(tcs)}"
        if r.get("split_tool_names"):
            return False, f"split_names:{r['split_tool_names']}"
        ids = [tc.get("id") for tc in tcs if tc.get("id")]
        if len(set(ids)) != 2:
            return False, f"non_distinct_ids:{ids}"
        cities = []
        for tc in tcs:
            args, ok = parse_args(tc)
            if not ok or tc["function"]["name"] != "get_weather":
                return False, "bad_fn_or_json"
            cities.append(str(args.get("city", "")).lower())
        ok_both = any("lisbon" in c for c in cities) and any("tokyo" in c for c in cities)
        return ok_both, f"cities={cities}"

    cases.append({
        "id": "par_stream_weather_2",
        "category": "stream_parallel",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": "Check the weather in Lisbon and Tokyo in celsius in parallel right now."}],
            "tools": [TOOL_WEATHER],
            "parallel_tool_calls": True,
        },
        "check": check_par_weather,
    })

    def check_par_read_2(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls":
            return False, f"fr={r.get('finish_reason')}"
        if len(tcs) != 2:
            return False, f"expected_2_calls_got_{len(tcs)}"
        paths = []
        for tc in tcs:
            args, ok = parse_args(tc)
            if not ok or tc["function"]["name"] != "read":
                return False, f"bad_fn:{tc['function']['name']}"
            paths.append(str(args.get("path", "")))
        ok_both = any("Cargo.toml" in p for p in paths) and any("README.md" in p for p in paths)
        return ok_both, f"paths={paths}"

    cases.append({
        "id": "par_stream_read_2",
        "category": "stream_parallel",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": "Read both Cargo.toml and README.md in parallel in a single turn."}],
            "tools": [TOOL_READ, TOOL_GREP, TOOL_BASH],
            "parallel_tool_calls": True,
        },
        "check": check_par_read_2,
    })

    def check_par_read_3(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls":
            return False, f"fr={r.get('finish_reason')}"
        if len(tcs) != 3:
            return False, f"expected_3_calls_got_{len(tcs)}"
        paths = []
        for tc in tcs:
            args, ok = parse_args(tc)
            if not ok or tc["function"]["name"] != "read":
                return False, f"bad_fn:{tc['function']['name']}"
            paths.append(str(args.get("path", "")))
        ok_all = all(any(f in p for p in paths) for f in ("src/main.py", "src/config.py", "tests/test_app.py"))
        return ok_all, f"paths={paths}"

    cases.append({
        "id": "par_stream_read_3",
        "category": "stream_parallel",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": "Read src/main.py, src/config.py, and tests/test_app.py in parallel right now."}],
            "tools": [TOOL_READ, TOOL_GREP],
            "parallel_tool_calls": True,
        },
        "check": check_par_read_3,
    })

    def check_par_mixed_2(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls":
            return False, f"fr={r.get('finish_reason')}"
        if len(tcs) != 2:
            return False, f"expected_2_calls_got_{len(tcs)}"
        names = {tc["function"]["name"] for tc in tcs}
        for tc in tcs:
            _, ok = parse_args(tc)
            if not ok:
                return False, "invalid_json"
        return names == {"read", "grep"}, f"names={sorted(names)}"

    cases.append({
        "id": "par_stream_read_grep",
        "category": "stream_parallel",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": 'In parallel, read "pyproject.toml" and grep for "ToolParser" across the repo.'}],
            "tools": [TOOL_READ, TOOL_GREP, TOOL_BASH],
            "parallel_tool_calls": True,
        },
        "check": check_par_mixed_2,
    })

    # ---- Category 3: commentary_and_telemetry (4 cases) ----
    def make_commentary_check(expected_fn: str):
        def _chk(r):
            tcs = r.get("tool_calls") or []
            if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
                return False, f"no_tool_call:fr={r.get('finish_reason')}"
            if tcs[0]["function"]["name"] != expected_fn:
                return False, f"wrong_fn:{tcs[0]['function']['name']}"
            if find_leak(r.get("content")):
                return False, f"leak:{find_leak(r.get('content'))}"
            has_commentary = len((r.get("content") or "").strip()) > 0
            rtoks = ((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            if not has_commentary:
                return False, f"commentary_dropped(reasoning_tokens={rtoks})"
            if rtoks <= 0:
                return False, f"reasoning_tokens_zero(content_len={len(r.get('content',''))})"
            return True, f"commentary_len={len(r['content'])},reasoning_tokens={rtoks}"
        return _chk

    cases.append({
        "id": "commentary_nonstream_read",
        "category": "commentary_and_telemetry",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": "First briefly tell me what you are about to inspect, then call read on src/app.py."}],
            "tools": [TOOL_READ, TOOL_BASH],
        },
        "check": make_commentary_check("read"),
    })

    cases.append({
        "id": "commentary_stream_bash",
        "category": "commentary_and_telemetry",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": "Give me a short status update to the user before running pytest via bash."}],
            "tools": [TOOL_READ, TOOL_BASH],
        },
        "check": make_commentary_check("bash"),
    })

    cases.append({
        "id": "commentary_stream_grep",
        "category": "commentary_and_telemetry",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": 'Send a one-line progress note to the user, then grep for "TODO" in src/.'}],
            "tools": [TOOL_READ, TOOL_GREP, TOOL_BASH],
        },
        "check": make_commentary_check("grep"),
    })

    cases.append({
        "id": "commentary_nonstream_weather",
        "category": "commentary_and_telemetry",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": "Tell me briefly you're checking the forecast, then call get_weather for Lisbon in celsius."}],
            "tools": [TOOL_WEATHER],
        },
        "check": make_commentary_check("get_weather"),
    })

    # ---- Category 4: bare_coding_tools (4 cases) ----
    def make_bare_check(expected_fn: str, key: str, substr: str):
        def _chk(r):
            tcs = r.get("tool_calls") or []
            if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
                return False, f"no_tool_call:fr={r.get('finish_reason')}"
            if find_leak(r.get("content")):
                return False, f"leak:{find_leak(r.get('content'))}"
            fn = tcs[0]["function"]["name"]
            if fn != expected_fn:
                return False, f"name_mismatch:{fn}"
            args, ok = parse_args(tcs[0])
            if not ok:
                return False, "bad_json"
            val = str(args.get(key, ""))
            return (substr in val), f"fn={fn},args={args}"
        return _chk

    bare_tools = [TOOL_READ, TOOL_BASH, TOOL_GREP, TOOL_EDIT_BARE]
    cases.append({
        "id": "bare_turn1_read",
        "category": "bare_coding_tools",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": "Inspect Makefile from line 1 to 50."}],
            "tools": bare_tools,
        },
        "check": make_bare_check("read", "path", "Makefile"),
    })
    cases.append({
        "id": "bare_turn1_bash",
        "category": "bare_coding_tools",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": "Run `git log -n 5 --oneline` in the shell."}],
            "tools": bare_tools,
        },
        "check": make_bare_check("bash", "command", "git log"),
    })
    cases.append({
        "id": "bare_turn1_grep",
        "category": "bare_coding_tools",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": 'Find all occurrences of "MuseParser" across the codebase.'}],
            "tools": bare_tools,
        },
        "check": make_bare_check("grep", "pattern", "MuseParser"),
    })
    cases.append({
        "id": "bare_turn1_edit",
        "category": "bare_coding_tools",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": 'In src/settings.py, replace `DEBUG = True` with `DEBUG = False` using edit.'}],
            "tools": bare_tools,
        },
        "check": make_bare_check("edit", "new_text", "DEBUG = False"),
    })

    # ---- Category 5: edge_and_multiturn (4 cases) ----
    def check_zero_arg(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or len(tcs) != 1:
            return False, f"fr={r.get('finish_reason')},n={len(tcs)}"
        args, ok = parse_args(tcs[0])
        return (tcs[0]["function"]["name"] == "git_status" and ok and args == {}), f"args={args}"

    cases.append({
        "id": "edge_zero_arg_git_status",
        "category": "edge_and_multiturn",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": "Check git status right now."}],
            "tools": [TOOL_GIT_STATUS, TOOL_READ],
        },
        "check": check_zero_arg,
    })

    def check_multiturn(r):
        if r.get("http_status") != 200:
            return False, f"http_{r.get('http_status')}"
        if find_leak(r.get("content")):
            return False, f"leak:{find_leak(r.get('content'))}"
        return (
            r.get("finish_reason") == "stop"
            and len(r.get("tool_calls") or []) == 0
            and "22" in (r.get("content") or "")
        ), f"fr={r.get('finish_reason')},content={r.get('content','')[:80]}"

    cases.append({
        "id": "edge_multiturn_roundtrip",
        "category": "edge_and_multiturn",
        "stream": False,
        "payload": {
            "tools": [TOOL_WEATHER],
            "messages": [
                {"role": "user", "content": "What is the current temperature in Lisbon in celsius?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_w1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Lisbon", "unit": "celsius"}'},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_w1",
                    "name": "get_weather",
                    "content": '{"city": "Lisbon", "temperature_c": 22, "condition": "sunny"}',
                },
            ],
        },
        "check": check_multiturn,
    })

    def check_special_token_edit(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, f"fr={r.get('finish_reason')}"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "edit_file":
            return False, "bad_fn_or_json"
        old_s = args.get("old_string", "")
        new_s = args.get("new_string", "")
        # Fails if template esc() turned "<|thought|>" into "< |thought|>"!
        exact_old = 'TAGS = ("<|thought|>", "<image>")' in old_s
        exact_new = 'TAGS = ("<|thought|>", "<image>", "<|channel|>")' in new_s
        return (exact_old and exact_new), f"old={old_s!r},new={new_s!r}"

    cases.append({
        "id": "edge_special_token_code_edit",
        "category": "edge_and_multiturn",
        "stream": False,
        "payload": {
            "tools": [TOOL_READ, TOOL_EDIT_FILE],
            "messages": [
                {"role": "user", "content": 'Read checker.py and add "<|channel|>" to TAGS using edit_file.'},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_r1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path": "checker.py"}'},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_r1",
                    "name": "read",
                    "content": 'TAGS = ("<|thought|>", "<image>")\n',
                },
            ],
        },
        "check": check_special_token_edit,
    })

    def check_tool_choice_none(r):
        if r.get("http_status") != 200:
            return False, f"http_{r.get('http_status')}"
        if find_leak(r.get("content")):
            return False, f"leak:{find_leak(r.get('content'))}"
        return (
            r.get("finish_reason") == "stop"
            and len(r.get("tool_calls") or []) == 0
            and len((r.get("content") or "").strip()) > 0
        ), f"fr={r.get('finish_reason')},tcs={len(r.get('tool_calls') or [])}"

    cases.append({
        "id": "edge_tool_choice_none",
        "category": "edge_and_multiturn",
        "stream": False,
        "payload": {
            "messages": [{"role": "user", "content": "Say hello in one sentence without calling any tools."}],
            "tools": [TOOL_WEATHER, TOOL_BASH],
            "tool_choice": "none",
        },
        "check": check_tool_choice_none,
    })

    # ---- Category 6: complex_code_and_schema (4 cases) ----
    def check_multiline_py(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "write_file":
            return False, "bad_fn_or_json"
        c = args.get("content")
        if not isinstance(c, str):
            return False, f"not_str:{type(c).__name__}"
        return (
            args.get("path") == "escape.py"
            and "def quote" in c
            and "\n" in c
            and '\\"' in c or r'\"' in c or "replace" in c
        ), f"len={len(c)}"

    cases.append({
        "id": "complex_multiline_python",
        "category": "complex_code_and_schema",
        "stream": False,
        "payload": {
            "messages": [{
                "role": "user",
                "content": (
                    'Use write_file to write "escape.py" containing a two-line Python function '
                    '`def quote(s: str) -> str:` that returns `s.replace("\\\\", "\\\\\\\\").replace("\\"", "\\\\\\"")`.'
                ),
            }],
            "tools": [TOOL_WRITE_FILE],
        },
        "check": check_multiline_py,
    })

    def check_nested_schema(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "apply_service_config":
            return False, "bad_fn_or_json"
        lim = args.get("limits")
        good = (
            args.get("service") == "api-gateway"
            and args.get("replicas") == 3
            and isinstance(args.get("replicas"), int) and not isinstance(args.get("replicas"), bool)
            and args.get("enabled") is True
            and args.get("rollback_target") is None
            and args.get("ports") == [8080, 8443]
            and isinstance(lim, dict)
            and lim.get("cpu") == "2000m"
            and lim.get("memory_gib") == 4.5
        )
        return good, f"args={args}"

    cases.append({
        "id": "complex_nested_typed_schema",
        "category": "complex_code_and_schema",
        "stream": False,
        "payload": {
            "messages": [{
                "role": "user",
                "content": (
                    'Call apply_service_config for service "api-gateway" with replicas=3, enabled=true, '
                    'rollback_target=null, ports=[8080, 8443], and limits={cpu: "2000m", memory_gib: 4.5}.'
                ),
            }],
            "tools": [TOOL_DEPLOY_CONFIG],
        },
        "check": check_nested_schema,
    })

    def check_regex_grep(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "grep":
            return False, "bad_fn_or_json"
        pat = args.get("pattern", "")
        return (isinstance(pat, str) and r"\d+" in pat and "port" in pat), f"pat={pat!r}"

    cases.append({
        "id": "complex_regex_backslash",
        "category": "complex_code_and_schema",
        "stream": True,
        "payload": {
            "messages": [{"role": "user", "content": r'Call grep with regex pattern `port\s*=\s*\d+` in path `src/`.'}],
            "tools": [TOOL_GREP, TOOL_READ],
        },
        "check": check_regex_grep,
    })

    def check_json_array_string(r):
        tcs = r.get("tool_calls") or []
        if r.get("http_status") != 200 or r.get("finish_reason") != "tool_calls" or not tcs:
            return False, "no_tool_call"
        args, ok = parse_args(tcs[0])
        if not ok or tcs[0]["function"]["name"] != "set_env_var":
            return False, "bad_fn_or_json"
        val = args.get("value")
        if not isinstance(val, str):
            return False, f"coerced_to_{type(val).__name__}:{val!r}"
        try:
            arr = json.loads(val)
        except Exception:
            return False, f"invalid_json_str:{val!r}"
        return (args.get("key") == "ALLOWED_ORIGINS" and arr == ["https://a.example", "https://b.example"]), f"args={args}"

    cases.append({
        "id": "complex_json_array_in_str",
        "category": "complex_code_and_schema",
        "stream": False,
        "payload": {
            "messages": [{
                "role": "user",
                "content": 'Call set_env_var with key "ALLOWED_ORIGINS" and string value `["https://a.example", "https://b.example"]`.',
            }],
            "tools": [TOOL_SET_ENV],
        },
        "check": check_json_array_string,
    })

    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default="eval-key")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = build_cases()
    records = []
    by_cat: dict[str, dict[str, int]] = {}

    for c in cases:
        payload = json.loads(json.dumps(c["payload"]))
        payload["model"] = args.model
        payload["temperature"] = args.temperature
        payload["max_tokens"] = args.max_tokens
        if args.reasoning_effort:
            payload["reasoning_effort"] = args.reasoning_effort
        if args.top_p is not None:
            payload["top_p"] = args.top_p
        if args.top_k is not None:
            payload["top_k"] = args.top_k

        res = post_stream(args.base_url, args.api_key, payload) if c["stream"] else post_nonstream(args.base_url, args.api_key, payload)
        passed, note = c["check"](res)
        cat = c["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0})
        by_cat[cat]["total"] += 1
        if passed:
            by_cat[cat]["passed"] += 1

        rec = {
            "id": c["id"],
            "category": cat,
            "stream": c["stream"],
            "pass": bool(passed),
            "note": note,
            "http_status": res.get("http_status"),
            "finish_reason": res.get("finish_reason"),
            "elapsed_s": res.get("elapsed_s"),
            "ttft_s": res.get("ttft_s"),
            "content": (res.get("content") or "")[:300],
            "reasoning_len": len(res.get("reasoning") or ""),
            "tool_calls": res.get("tool_calls") or [],
            "split_tool_names": res.get("split_tool_names") or [],
            "usage": res.get("usage") or {},
            "error": res.get("error"),
        }
        records.append(rec)
        print(f"[{'PASS' if passed else 'FAIL'}] {c['id']} ({cat}): {note} [{rec['elapsed_s']}s]", flush=True)

    total = len(records)
    passed_n = sum(1 for r in records if r["pass"])
    out = {
        "label": args.label,
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "reasoning_effort": args.reasoning_effort,
        "summary": {
            "passed": passed_n,
            "total": total,
            "pass_rate": round(passed_n / total, 4) if total else 0.0,
            "by_category": by_cat,
            "avg_elapsed_s": round(sum(r["elapsed_s"] for r in records) / total, 3) if total else 0.0,
        },
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"label": args.label, **out["summary"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
