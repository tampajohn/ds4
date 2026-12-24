"""Replay the public timing fixture without weights or Apple hardware."""

import copy
import json
import unittest
from pathlib import Path

from flow_report import check as check_group
from live_report import RUNS, replay


class LiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(Path(__file__).with_name("live.json").read_text())
        cls.index = {(r["c"], r["arm"]): r for r in cls.rows}

    def test_sweep(self):
        expected = {(2 * w, a) for w, arms in RUNS.items() for a in arms}
        self.assertEqual(len(self.rows), len(expected))
        self.assertEqual(set(self.index), expected)
        for (c, arm), r in self.index.items():
            with self.subTest(c=c, arm=arm):
                self.assertNotIn("outputs", r)
                self.assertEqual(r["passed_by_wave"], [c] * 3)
                self.assertEqual(r["opened"], 3 * c)
                self.assertEqual(r["passed"], 3 * c)
                self.assertEqual(r["different_lines"], 0)
                self.assertEqual(r["keep"], c // 2 - 2)
                self.assertEqual(r["context"], 8192)
                self.assertAlmostEqual(r["tasks_min"], 180 * c / r["seconds"])
                if arm.endswith("Group"):
                    check_group(
                        dict(
                            r, arm="plainFlow" if arm == "plainGroup" else "aneDynamic"
                        )
                    )
                    continue
                for name, value in replay(r).items():
                    self.assertEqual(r[name], value)
                self.assertGreater(r["early"], 0)
                self.assertTrue(
                    0
                    < r["p50_return"]
                    <= r["p95_return"]
                    <= r["max_return"]
                    < r["seconds"]
                )
                self.assertTrue(0 < r["max_gap"] < r["seconds"])
                self.assertTrue(
                    0 <= r["accepted"] <= r["proposed"] <= r["tokens"] - r["accepted"]
                )
                self.assertEqual(r["worker_s"] > 0, r["worker_turns"] > 0)
                self.assertEqual(r["seed_s"] > 0, r["worker_turns"] > 0)
                self.assertEqual(r["bytes"] > 0, r["reads"] > 0)
                total = sum(
                    r[k]
                    for k in ("admission", "decode", "idle", "spill", "wait", "load")
                )
                self.assertAlmostEqual(total, r["seconds"], delta=0.1)

    def test_variable_width(self):
        worker = self.index[32, "aneLive"]
        self.assertGreater(worker["remapped"], 0)
        self.assertGreater(worker["accepted"], 0)
        self.assertGreater(worker["sizes"][0], 0)
        self.assertTrue(any(r.get("packs", [0])[0] for r in self.rows))
        self.assertGreater(self.index[32, "aneLiveRoute"]["mixed"], 0)

    def test_reject_bad_trace(self):
        for field in ("reads", "remapped", "tokens", "calls"):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                r = dict(self.index[32, "aneLive"])
                r[field] += 1
                replay(r)
        for col in (2, 5, 7, 8, 9):
            with self.subTest(col=col), self.assertRaises(AssertionError):
                r = copy.deepcopy(self.index[32, "aneLiveRoute"])
                r["turns"][0][col] += 1
                replay(r)
