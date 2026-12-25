#!/usr/bin/env python3
"""Unit tests for recall_bench.py (deterministic generation, SSE errors, and scoring)."""

import io
import unittest
from pathlib import Path
from unittest import mock
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb


class _FakeHTTPResponse:
    def __init__(self, lines: list[bytes], headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(b"".join(lines))
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._buf)


class TestRecallBench(unittest.TestCase):
    def test_multi_needle_depths_spread_and_deterministic(self):
        msgs1, n1 = rb.build_multi_needle_prompt(16384, num_needles=4, seed=42)
        msgs2, n2 = rb.build_multi_needle_prompt(16384, num_needles=4, seed=42)
        self.assertEqual(msgs1, msgs2)
        self.assertEqual(n1, n2)
        self.assertEqual(len(n1), 4)
        depths = [n["actual_depth"] for n in n1]
        for d in depths:
            self.assertGreater(d, 0.05)
            self.assertLess(d, 0.95)
        self.assertLess(depths[0], depths[1])
        self.assertLess(depths[1], depths[2])
        self.assertLess(depths[2], depths[3])
        prompt = msgs1[1]["content"]
        for n in n1:
            self.assertIn(n["code"], prompt)

    def test_multi_needle_scoring(self):
        _, needles = rb.build_multi_needle_prompt(4096, num_needles=4, seed=7)
        good_reply = "\n".join(f"{n['entity']}: {n['code']}" for n in needles)
        s = rb.score_multi_needle(good_reply, needles)
        self.assertTrue(s["all_passed"])
        self.assertEqual(s["matched"], 4)

        partial_reply = f"{needles[0]['entity']}: {needles[0]['code']}\nother: WRONG"
        s2 = rb.score_multi_needle(partial_reply, needles)
        self.assertFalse(s2["all_passed"])
        self.assertEqual(s2["matched"], 1)

    def test_multi_turn_includes_supersession_word_boundaries_and_truncation(self):
        msgs, exp = rb.build_multi_turn_messages(8192, seed=99)
        self.assertGreater(len(msgs), 10)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[-1]["role"], "user")
        joined = "\n".join(m["content"] for m in msgs)
        self.assertIn(exp["codename"], joined)
        self.assertIn(exp["current_canary_port"], joined)
        self.assertIn(exp["stale_canary_port"], joined)
        self.assertNotEqual(exp["current_canary_port"], exp["stale_canary_port"])

        good = (
            f"codename: {exp['codename']}\n"
            f"owner_badge: {exp['owner_badge']}\n"
            f"build_sha: {exp['build_sha']}\n"
            f"canary_port: {exp['current_canary_port']}"
        )
        s = rb.score_multi_turn(good, exp, finish_reason="stop")
        self.assertTrue(s["all_passed"])
        self.assertFalse(s["stale_port_returned"])
        self.assertFalse(s["truncated"])

        # Returning both old and new ports must still flag stale_port_returned.
        both = good + f"\n(previously {exp['stale_canary_port']})"
        s_both = rb.score_multi_turn(both, exp, finish_reason="stop")
        self.assertTrue(s_both["stale_port_returned"])
        self.assertFalse(s_both["all_passed"])

        # Truncated finish_reason="length" must not count as a clean pass.
        s_trunc = rb.score_multi_turn(good, exp, finish_reason="length")
        self.assertTrue(s_trunc["truncated"])
        self.assertFalse(s_trunc["all_passed"])

        # Word-boundary matching: port digits embedded inside ENG-NNNN must not match.
        fake_exp = {
            "codename": "ALPHA",
            "owner_badge": "ENG-7412",
            "build_sha": "deadbeef",
            "current_canary_port": "8931",
            "stale_canary_port": "7412",
        }
        boundary_reply = "codename: ALPHA\nowner_badge: ENG-7412\nbuild_sha: deadbeef\ncanary_port: 8931"
        s_bound = rb.score_multi_turn(boundary_reply, fake_exp, finish_reason="stop")
        self.assertTrue(s_bound["all_passed"])
        self.assertFalse(s_bound["stale_port_returned"])

    def test_post_chat_stream_rejects_empty_and_error_streams(self):
        empty_resp = _FakeHTTPResponse([b": keepalive\n", b"data: [DONE]\n"])
        with mock.patch("urllib.request.urlopen", return_value=empty_resp):
            with self.assertRaises(RuntimeError):
                rb.post_chat_stream("http://127.0.0.1:8080", None, {"model": "m", "messages": []})

        err_resp = _FakeHTTPResponse([b'data: {"error": {"message": "context exceeded"}}\n'])
        with mock.patch("urllib.request.urlopen", return_value=err_resp):
            with self.assertRaises(RuntimeError):
                rb.post_chat_stream("http://127.0.0.1:8080", None, {"model": "m", "messages": []})

    def test_non_lexical_prompt_has_disjoint_content_words(self):
        msgs, needles = rb.build_non_lexical_prompt(8192, seed=42)
        self.assertEqual(len(needles), 4)
        stopwords = {"the", "for", "and", "what", "does", "runs", "with", "that", "from", "into"}
        for n in needles:
            s_words = {
                w.strip(".,:?()-").lower()
                for w in n["sentence"].split()
                if len(w.strip(".,:?()-")) >= 4
            } - stopwords
            q_words = {
                w.strip(".,:?()-").lower()
                for w in n["question"].split()
                if len(w.strip(".,:?()-")) >= 4
            } - stopwords
            # Strictly zero content-word overlap (>= 4 chars).
            self.assertEqual(
                s_words & q_words,
                set(),
                f"unexpected lexical overlap for {n['entity']}: {s_words & q_words}",
            )
            self.assertIn(n["code"], msgs[1]["content"])


if __name__ == "__main__":
    unittest.main()
