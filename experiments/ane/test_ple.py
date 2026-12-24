"""Recheck measured scheduling events without requiring the model or Core AI."""

import copy
import json
import unittest
from pathlib import Path

from ple_report import RUNS, validate


class PLETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(Path(__file__).with_name("ple.json").read_text())
        cls.index = {(r["c"], r["arm"]): r for r in cls.rows}

    def test_all_arms(self):
        self.assertEqual(
            set(self.index), {(w * 2, m) for w, modes in RUNS.items() for m in modes}
        )
        self.assertEqual(len(self.index), len(self.rows))
        for (c, mode), r in self.index.items():
            with self.subTest(c=c, mode=mode):
                self.assertNotIn("outputs", r)
                for key, value in validate(r).items():
                    self.assertEqual(value, r[key])
                self.assertEqual(r["opened"], 3 * c)
                self.assertEqual(r["passed_by_wave"], [c] * 3)
                self.assertEqual(r["passed"], 3 * c)
                self.assertAlmostEqual(r["tasks_min"], 60 * r["passed"] / r["seconds"])
                self.assertTrue(
                    0 <= r["changed_lines"] <= r["changed_outputs"] <= 3 * c
                )
                self.assertTrue(0 <= r["changed_top1"] <= 6 * c)
                self.assertTrue(0 <= r["median_l2"] <= r["max_l2"])
                if mode.startswith("gpu") or mode == "serial":
                    self.assertEqual(r["concurrent_s"], 0)
                    self.assertEqual(r["reserved"], 0)
                else:
                    self.assertGreater(r["concurrent_s"], 0)
                    self.assertGreater(r["reserved"], 0)
                if r["ple_rows"]:
                    self.assertGreater(r["core_s"], 0)
                    self.assertGreater(r["copy_s"], 0)
                    self.assertGreater(r["wait_s"], 0)

    def test_reject_incomplete_coverage(self):
        for key in ("ple_rows", "reads", "tokens"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                r = dict(self.index[32, "pair"])
                r[key] += 1
                validate(r)
        for col in (0, 1, 2, 3, 4, 5, 6):
            with self.subTest(col=col), self.assertRaises(AssertionError):
                r = copy.deepcopy(self.index[32, "pair"])
                r["events"][0][col] += 100
                validate(r)

    def test_paired_order(self):
        r = json.loads(Path(__file__).with_name("ple-match.json").read_text())
        self.assertEqual(r["ple_rows"], 11 * 8 * 128)
        self.assertEqual(len(r["pairs"]), 22)
        for i, t in enumerate(r["pairs"]):
            self.assertEqual(t["block"], i // 2)
            self.assertEqual(t["worker"], (i // 2 + i % 2) % 2)
            self.assertEqual(t["changed"], 0)
            self.assertTrue(0 <= t["overlap"] <= t["decode"] < t["seconds"])
            self.assertEqual(t["overlap"] > 0, bool(t["worker"]))
            self.assertEqual(t["copy"] > 0, bool(t["worker"]))
