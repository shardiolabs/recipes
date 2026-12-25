#!/usr/bin/env python3
"""Unit tests for recall_bench.py (deterministic generation and scoring)."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb


class TestRecallBench(unittest.TestCase):
    def test_multi_needle_depths_spread_and_deterministic(self):
        msgs1, n1 = rb.build_multi_needle_prompt(16384, num_needles=4, seed=42)
        msgs2, n2 = rb.build_multi_needle_prompt(16384, num_needles=4, seed=42)
        self.assertEqual(msgs1, msgs2)
        self.assertEqual(n1, n2)
        self.assertEqual(len(n1), 4)
        depths = [n["actual_depth"] for n in n1]
        # Needles must be strictly interior and spread across four bands.
        for d in depths:
            self.assertGreater(d, 0.05)
            self.assertLess(d, 0.95)
        self.assertLess(depths[0], depths[1])
        self.assertLess(depths[1], depths[2])
        self.assertLess(depths[2], depths[3])
        # Every needle code appears in the user prompt.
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

    def test_multi_turn_includes_supersession_and_scoring(self):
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
        s = rb.score_multi_turn(good, exp)
        self.assertTrue(s["all_passed"])
        self.assertFalse(s["stale_port_returned"])

        stale = (
            f"codename: {exp['codename']}\n"
            f"owner_badge: {exp['owner_badge']}\n"
            f"build_sha: {exp['build_sha']}\n"
            f"canary_port: {exp['stale_canary_port']}"
        )
        s_stale = rb.score_multi_turn(stale, exp)
        self.assertFalse(s_stale["all_passed"])
        self.assertTrue(s_stale["stale_port_returned"])


if __name__ == "__main__":
    unittest.main()
