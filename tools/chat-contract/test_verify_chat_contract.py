"""Unit tests for tools/chat-contract/verify_chat_contract.py."""

import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import verify_chat_contract as vc  # noqa: E402


class MockEndpoint:
    def __init__(self, *, reject_json_schema=False, reject_tools=False,
                 omit_cached_tokens=False, cache_ttft_speedup=False,
                 corrupt_cache_needle=False, leak_stop=False,
                 reject_extra_key=None, coerce_string_json=False,
                 drop_parallel_second=False, split_stream_tool_name=False,
                 swallow_zero_arg=False, fail_tool_choice_none=False,
                 leak_atem_in_tool=False, diverge_branched_replay=False,
                 degenerate_long_coherence=False, replay_zero_cache=False,
                 empty_replay_content=False):
        self.reject_json_schema = reject_json_schema
        self.reject_tools = reject_tools
        self.omit_cached_tokens = omit_cached_tokens
        self.cache_ttft_speedup = cache_ttft_speedup
        self.corrupt_cache_needle = corrupt_cache_needle
        self.leak_stop = leak_stop
        self.reject_extra_key = reject_extra_key
        self.coerce_string_json = coerce_string_json
        self.drop_parallel_second = drop_parallel_second
        self.split_stream_tool_name = split_stream_tool_name
        self.swallow_zero_arg = swallow_zero_arg
        self.fail_tool_choice_none = fail_tool_choice_none
        self.leak_atem_in_tool = leak_atem_in_tool
        self.diverge_branched_replay = diverge_branched_replay
        self.degenerate_long_coherence = degenerate_long_coherence
        self.replay_zero_cache = replay_zero_cache
        self.empty_replay_content = empty_replay_content
        self.prefix_turns = 0
        self.branch_b_calls = 0
        self.replay_sys_texts = []
        self._server = None
        self._thread = None

    def __enter__(self):
        cfg = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def send_json(self, status, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def send_sse(self, chunks):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.headers.get("Authorization") != "Bearer test-key":
                    return self.send_json(401, {"error": {"message": "unauthorized"}})

                if body.get("temperature", 0) < 0:
                    return self.send_json(400, {"error": {"message": "temperature must be non-negative"}})
                if cfg.reject_extra_key and cfg.reject_extra_key in body:
                    return self.send_json(400, {"error": {"message": f"SoloSpec does not support {cfg.reject_extra_key}"}})

                if body.get("response_format") and cfg.reject_json_schema:
                    return self.send_json(400, {"error": {"message": "SoloSpec does not support json_schema"}})
                if body.get("tools") and cfg.reject_tools:
                    return self.send_json(400, {"error": {"message": "SoloSpec does not support structural_tag"}})

                msgs = body.get("messages") or []
                user_text = msgs[-1].get("content", "")
                sys_text = msgs[0].get("content", "") if msgs and msgs[0].get("role") == "system" else ""
                think_off = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking") is False)
                stream = bool(body.get("stream"))

                # Tool calls (core + extended coding-agent tool probes)
                if body.get("tools"):
                    tool_names = [t["function"]["name"] for t in body["tools"]]
                    if body.get("tool_choice") == "none":
                        if cfg.fail_tool_choice_none:
                            return self.send_json(500, {"error": {"message": "unparsed peg-native output"}})
                        return self.send_json(200, {
                            "choices": [{"finish_reason": "stop", "message": {"content": "Hello there!"}}],
                        })
                    if any(m.get("role") == "tool" for m in msgs):
                        return self.send_json(200, {
                            "choices": [{"finish_reason": "stop", "message": {"content": "It is 22 degrees celsius in Lisbon."}}],
                        })
                    if "write_file" in tool_names:
                        content_val = {"port": 8080, "ok": True} if cfg.coerce_string_json else '{"port": 8080, "ok": true}'
                        return self.send_json(200, {
                            "choices": [{
                                "finish_reason": "tool_calls",
                                "message": {
                                    "content": None,
                                    "tool_calls": [{
                                        "id": "call_wf_1",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps({"path": "package.json", "content": content_val}),
                                        },
                                    }],
                                },
                            }],
                        })
                    if "get_current_time" in tool_names:
                        if cfg.swallow_zero_arg:
                            return self.send_json(200, {
                                "choices": [{
                                    "finish_reason": "stop",
                                    "message": {
                                        "reasoning_content": 'Need time. to=get_current_time<|message|><atem:function_calls><atem:invoke name="get_current_time"></atem:invoke></atem:function_calls>',
                                        "content": "",
                                        "tool_calls": [],
                                    },
                                }],
                            })
                        return self.send_json(200, {
                            "choices": [{
                                "finish_reason": "tool_calls",
                                "message": {
                                    "content": None,
                                    "tool_calls": [{
                                        "id": "call_time_1",
                                        "type": "function",
                                        "function": {"name": "get_current_time", "arguments": "{}"},
                                    }],
                                },
                            }],
                        })
                    if stream and body.get("parallel_tool_calls"):
                        chunks = [
                            {"choices": [{"delta": {"reasoning_content": "Checking both cities."}}]},
                            {"choices": [{"delta": {"content": "Checking Lisbon and Tokyo."}}]},
                        ]
                        if cfg.split_stream_tool_name:
                            chunks.extend([
                                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_p1", "type": "function", "function": {"name": "get_", "arguments": ""}}]}}]},
                                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "weather", "arguments": '{"city":"Lisbon","unit":"celsius"}'}}]}}]},
                            ])
                        else:
                            chunks.append({
                                "choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_p1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Lisbon","unit":"celsius"}'}}]}}],
                            })
                        if not cfg.drop_parallel_second:
                            chunks.append({
                                "choices": [{"delta": {"tool_calls": [{"index": 1, "id": "call_p2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo","unit":"celsius"}'}}]}}],
                            })
                        chunks.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 12}}})
                        return self.send_sse(chunks)
                    return self.send_json(200, {
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "<atem:function_calls>" if cfg.leak_atem_in_tool else None,
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": json.dumps({"city": "Lisbon", "unit": "celsius"}),
                                    },
                                }],
                            },
                        }],
                    })

                # JSON schema
                if body.get("response_format"):
                    return self.send_json(200, {
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {"content": json.dumps({"name": "Capybara", "score": 95, "tags": ["fast", "calm"]})},
                        }],
                    })

                # Stop clipping sequence
                if "alpha, beta, gamma, delta" in user_text:
                    full = "alpha, beta, gamma, delta, epsilon, zeta, eta, theta."
                    stops = body.get("stop") or []
                    if body.get("max_tokens", 48) <= 2:
                        return self.send_json(200, {
                            "choices": [{"finish_reason": "length", "message": {"content": "alpha,"}}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 2},
                        })
                    if stops:
                        s = stops[0]
                        clipped = full if cfg.leak_stop else full[: full.index(s)]
                        if stream:
                            return self.send_sse([
                                {"choices": [{"delta": {"content": clipped}, "finish_reason": "stop"}]},
                            ])
                        return self.send_json(200, {
                            "choices": [{"finish_reason": "stop", "message": {"content": clipped}}],
                        })
                    return self.send_json(200, {
                        "choices": [{"finish_reason": "stop", "message": {"content": full}}],
                    })

                # Prefix cache streaming turns
                if stream and "ALPHA-7742-ZEBRA" in sys_text:
                    cfg.prefix_turns += 1
                    turn = cfg.prefix_turns
                    if cfg.cache_ttft_speedup:
                        time.sleep(0.09 if turn == 1 else 0.01)
                    if turn == 1:
                        ans = "READY"
                    elif turn == 2:
                        ans = "WRONG-CODE" if cfg.corrupt_cache_needle else "ALPHA-7742-ZEBRA"
                    else:
                        ans = "ALPHA-7742-ZEBRA"
                    pt = 1000
                    usage = {"prompt_tokens": pt, "completion_tokens": 4}
                    if not cfg.omit_cached_tokens:
                        usage["prompt_tokens_details"] = {"cached_tokens": 0 if turn == 1 else 960}
                    return self.send_sse([
                        {"choices": [{"delta": {"content": ans}, "finish_reason": "stop"}]},
                        {"choices": [], "usage": usage},
                    ])

                # Branched prefix replay probe
                if stream and "DELTA-6193-QUARTZ" in sys_text:
                    cfg.replay_sys_texts.append(sys_text)
                    if "coastal weather station" in user_text:
                        return self.send_sse([
                            {"choices": [{"delta": {"content": "1. Check anemometer. 2. Check barometer."}, "finish_reason": "stop"}]},
                            {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 960}}},
                        ])
                    cfg.branch_b_calls += 1
                    if cfg.empty_replay_content:
                        return self.send_sse([
                            {"choices": [{"delta": {"reasoning_content": "thinking budget exhausted"}, "finish_reason": "length"}]},
                            {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 96, "prompt_tokens_details": {"cached_tokens": 0 if cfg.branch_b_calls == 1 else 960}}},
                        ])
                    if cfg.branch_b_calls == 1:
                        ans = "The verification code is DELTA-6193-QUARTZ. First three words: Telemetry log entry."
                        cached = 0
                    else:
                        ans = (
                            "The verification code is DELTA-6193-CORRUPT. Divergent recurrent state!"
                            if cfg.diverge_branched_replay
                            else "The verification code is DELTA-6193-QUARTZ. First three words: Telemetry log entry."
                        )
                        cached = 0 if cfg.replay_zero_cache else 960
                    return self.send_sse([
                        {"choices": [{"delta": {"content": ans}, "finish_reason": "stop"}]},
                        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": cached}}},
                    ])

                # Long-context coherence probe
                if stream and "NOVA-3817-AMBER" in user_text:
                    if cfg.degenerate_long_coherence:
                        ans = "NOVA-3817-AMBER " + ("the archive entry repeats again " * 15)
                    else:
                        ans = (
                            "Verification code: NOVA-3817-AMBER. This structured telemetry archive records "
                            "sequential measurements across independent stations to validate retention over long "
                            "prompts. Embedded verification tokens act as deterministic anchors confirming accurate "
                            "attention lookup rather than superficial paraphrasing. Sustained generation beyond a "
                            "single token reveals kv-cache degradation, recurrent drift, and repetitive loops that "
                            "short needle checks miss. Evaluating lexical diversity alongside exact retrieval gives "
                            "operators confidence before deploying hybrid-attention models on real coding sessions. "
                            "Consistent multi-sentence coherence ensures downstream agents remain trustworthy."
                        )
                    return self.send_sse([
                        {"choices": [{"delta": {"content": ans}, "finish_reason": "stop"}]},
                        {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 95}},
                    ])

                # Long-context retrieval
                if stream and "ORBIT-9481-COBALT" in user_text:
                    return self.send_sse([
                        {"choices": [{"delta": {"content": "ORBIT-9481-COBALT"}, "finish_reason": "stop"}]},
                        {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 5}},
                    ])

                # Math / health checks
                if "17 * 23" in user_text:
                    return self.send_json(200, {
                        "choices": [{"finish_reason": "stop", "message": {
                            "reasoning_content": "17 * 20 = 340, 17 * 3 = 51, total 391.",
                            "content": "391",
                        }}],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 20},
                    })
                if "19 * 21" in user_text:
                    return self.send_json(200, {
                        "choices": [{"finish_reason": "stop", "message": {
                            "reasoning_content": "" if think_off else "thinking",
                            "content": "399",
                        }}],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 4},
                    })
                if "17 + 25" in user_text:
                    return self.send_json(200, {
                        "choices": [{"finish_reason": "stop", "message": {"content": "42"}}],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 2},
                    })
                return self.send_json(200, {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


class VerifyChatContractTest(unittest.TestCase):
    def test_all_checks_and_probes_pass(self):
        with MockEndpoint(reject_extra_key="min_p") as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "contract.json"
            cred = Path(tmp) / "credentials"
            cred.write_text("api_key: test-key\n")
            rc = vc.main([
                "--base-url", ep.base_url,
                "--api-key-file", str(cred),
                "--model", "demo",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--negative-control", '{"min_p": 0.5}',
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            self.assertEqual(data["summary"]["core_passed"], 6)
            self.assertEqual(data["summary"]["core_total"], 6)
            self.assertTrue(data["summary"]["contract_pass"])
            self.assertEqual(data["summary"]["probes_passed"], 2)
            self.assertEqual(data["checks"]["prefix_cache"]["verification_method"], "cached_tokens")
            self.assertTrue(data["checks"]["prefix_cache"]["cache_verified_by_usage"])
            self.assertTrue(data["probes"]["stop_clipping"]["pass"])
            self.assertTrue(data["probes"]["prestream_error_survival"]["pass"])
            self.assertEqual(len(data["probes"]["prestream_error_survival"]["cases"]), 2)

    def test_restricted_engine_writes_full_matrix_without_crashing(self):
        with MockEndpoint(reject_json_schema=True, reject_tools=True, omit_cached_tokens=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "restricted.json"
            rc = vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "solospec-demo",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            data = json.loads(out.read_text())
            self.assertFalse(data["summary"]["contract_pass"])
            self.assertEqual(data["checks"]["tool_call"]["http_status"], 400)
            self.assertIn("structural_tag", data["checks"]["tool_call"]["error_body"])
            self.assertTrue(data["checks"]["tool_call"]["unsupported"])
            self.assertEqual(data["checks"]["json_schema"]["http_status"], 400)
            self.assertIn("json_schema", data["checks"]["json_schema"]["error"])
            self.assertTrue(data["checks"]["json_schema"]["unsupported"])
            self.assertEqual(set(data["summary"]["unsupported_checks"]), {"tool_call", "json_schema"})
            # Other checks still ran and passed
            self.assertTrue(data["checks"]["thinking_on"]["pass"])
            self.assertTrue(data["checks"]["thinking_off"]["pass"])
            self.assertTrue(data["checks"]["long_context_retrieval"]["pass"])

    def test_prefix_cache_timing_inference_requires_needle(self):
        with MockEndpoint(omit_cached_tokens=True, cache_ttft_speedup=True, corrupt_cache_needle=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cache.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "demo",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            pc = data["checks"]["prefix_cache"]
            self.assertEqual(pc["verification_method"], "ttft_speedup_inferred")
            self.assertTrue(pc["timing_inference_only"])
            self.assertFalse(pc["turn2_answer_has_needle"])
            self.assertFalse(pc["pass"])

    def test_stop_clipping_detects_leaked_stop_token(self):
        with MockEndpoint(leak_stop=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "leak.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "demo",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            sc = data["probes"]["stop_clipping"]
            self.assertFalse(sc["pass"])
            self.assertTrue(sc["nonstream"]["leaked_stop"])
            self.assertTrue(sc["stream"]["leaked_stop"])

    def test_tool_probes_pass(self):
        with MockEndpoint() as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tool-probes.json"
            rc = vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "muse-demo",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--tool-probes",
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            self.assertEqual(data["summary"]["probes_total"], 5)
            self.assertEqual(data["summary"]["probes_passed"], 5)
            self.assertTrue(data["probes"]["tool_string_json_preservation"]["content_is_str"])
            self.assertTrue(data["probes"]["tool_string_json_preservation"]["content_json_ok"])
            sp = data["probes"]["tool_stream_parallel"]
            self.assertEqual(sp["tool_call_count"], 2)
            self.assertTrue(sp["distinct_ids"])
            self.assertEqual(sp["reasoning_tokens"], 12)
            self.assertEqual(sp["commentary_content"], "Checking Lisbon and Tokyo.")
            self.assertTrue(data["probes"]["tool_zero_arg"]["pass"])
            self.assertTrue(data["probes"]["tool_multiturn_roundtrip"]["pass"])
            self.assertTrue(data["probes"]["tool_choice_none"]["pass"])

    def test_tool_probes_catch_muse_parser_regressions(self):
        with MockEndpoint(
            coerce_string_json=True,
            drop_parallel_second=True,
            split_stream_tool_name=True,
            swallow_zero_arg=True,
            fail_tool_choice_none=True,
            leak_atem_in_tool=True,
        ) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tool-regressions.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "muse-buggy",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--tool-probes",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            # Core tool_call catches leaked <atem: markup
            self.assertFalse(data["checks"]["tool_call"]["pass"])
            self.assertEqual(data["checks"]["tool_call"]["tag_leak"], "<atem:")
            # String JSON coercion caught
            sj = data["probes"]["tool_string_json_preservation"]
            self.assertFalse(sj["pass"])
            self.assertFalse(sj["content_is_str"])
            # Parallel drop + split tool name caught
            sp = data["probes"]["tool_stream_parallel"]
            self.assertFalse(sp["pass"])
            self.assertEqual(sp["tool_call_count"], 1)
            self.assertEqual(sp["split_tool_names"], [0])
            # Swallowed 0-arg call caught
            za = data["probes"]["tool_zero_arg"]
            self.assertFalse(za["pass"])
            self.assertTrue(za["swallowed_in_reasoning"])
            # tool_choice=none HTTP 500 caught
            tcn = data["probes"]["tool_choice_none"]
            self.assertFalse(tcn["pass"])
            self.assertEqual(tcn["http_status"], 500)

    def test_replay_probes_pass_and_catch_regressions(self):
        # 1. Happy path: distinct cold prefix, cache reused on replay, coherent long context
        with MockEndpoint() as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "replay-ok.json"
            rc = vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "hybrid-ok",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--replay-probes",
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            self.assertEqual(data["summary"]["probes_total"], 2)
            self.assertEqual(data["summary"]["probes_passed"], 2)
            br = data["probes"]["branched_prefix_replay"]
            self.assertTrue(br["exact_match"])
            self.assertTrue(br["cache_reused"])
            self.assertGreaterEqual(br["replay_cache_ratio"], 0.9)
            self.assertFalse(br["empty_content"])
            self.assertEqual(br["fresh_b_cache"]["cached_tokens"], 0)
            self.assertTrue(ep.replay_sys_texts and "TELEMETRY-ENTRY-" in ep.replay_sys_texts[0])
            self.assertNotIn("ARCHIVE-ENTRY-", ep.replay_sys_texts[0])
            self.assertGreaterEqual(data["probes"]["long_context_coherence"]["unique_4gram_ratio"], 0.9)

        # 2. Branched replay divergence alone fails branched_prefix_replay without failing coherence
        with MockEndpoint(diverge_branched_replay=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "replay-diverge.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "hybrid-diverge",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--replay-probes",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            self.assertFalse(data["probes"]["branched_prefix_replay"]["pass"])
            self.assertFalse(data["probes"]["branched_prefix_replay"]["exact_match"])
            self.assertTrue(data["probes"]["long_context_coherence"]["pass"])

        # 3. Vacuous pass guard: replay with 0 cached_tokens must fail cache_reused
        with MockEndpoint(replay_zero_cache=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "replay-nocache.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "hybrid-nocache",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--replay-probes",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            br = data["probes"]["branched_prefix_replay"]
            self.assertFalse(br["pass"])
            self.assertTrue(br["exact_match"])
            self.assertFalse(br["cache_reused"])
            self.assertEqual(br["replay_cache_ratio"], 0.0)

        # 4. Empty content (e.g., reasoning budget exhaustion) surfaces empty_content & finish_reason
        with MockEndpoint(empty_replay_content=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "replay-empty.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "hybrid-empty",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--replay-probes",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            br = data["probes"]["branched_prefix_replay"]
            self.assertFalse(br["pass"])
            self.assertTrue(br["empty_content"])
            self.assertEqual(br["replay_finish_reason"], "length")

        # 5. Long-context degeneration alone fails long_context_coherence without failing replay
        with MockEndpoint(degenerate_long_coherence=True) as ep, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "replay-degen.json"
            vc.main([
                "--base-url", ep.base_url,
                "--api-key", "test-key",
                "--model", "hybrid-degen",
                "--prefix-cache-tokens", "600",
                "--retrieval-tokens", "600",
                "--skip-probes",
                "--replay-probes",
                "--out", str(out),
            ])
            data = json.loads(out.read_text())
            self.assertTrue(data["probes"]["branched_prefix_replay"]["pass"])
            self.assertFalse(data["probes"]["long_context_coherence"]["pass"])
            self.assertLess(data["probes"]["long_context_coherence"]["unique_4gram_ratio"], 0.5)


if __name__ == "__main__":
    unittest.main()
