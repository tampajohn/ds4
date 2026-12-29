"""Offline adaptive loop policy checks."""

import json
import unittest
from pathlib import Path

from varloop.budget import Budget, depths, route, threshold
from varloop.budget_report import GUARD, QUEUED, audit, summarize


class BudgetTests(unittest.TestCase):
    def test_pressure(self):
        self.assertEqual(threshold(0.8), 0.985)
        self.assertAlmostEqual(threshold(1.375), 0.9725)
        self.assertEqual(threshold(2), 0.96)
        for bad in [0, -1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                threshold(bad)
            with self.assertRaises(ValueError):
                Budget(None, bad)

    def test_no_quota(self):
        self.assertEqual(depths([0.985] * 32, 0.985), [2] * 32)
        self.assertEqual(depths([0.95] * 32, 0.96), [3] * 32)
        self.assertEqual(depths([0.97, float("nan"), 2], 0.96), [2, 3, 3])
        self.assertEqual(depths([0.97], 0.985), [3])

    def test_records(self):
        path = Path(__file__).parent / "varloop/results/adaptive/live.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        table = audit(rows)
        r = table[False, 0, "adaptive"]
        self.assertEqual(summarize([r], [r])[1:3], (0, 0))
        r["passes"][0] = 5 - r["passes"][0]
        with self.assertRaises(AssertionError):
            audit(rows)

    def test_guard(self):
        rows = [[0.049, 0, 0.995], [0.05, 0, 0.995], [0.01, 0, 0.98]]
        self.assertEqual(route(rows, 0.985, True), [2, 3, 3])
        self.assertEqual(route(rows, 0.985, False), [2, 2, 3])
        self.assertEqual(threshold(1, strict=True), 0.995)
        self.assertEqual(threshold(2, strict=True), 0.985)

    def test_followups(self):
        path = Path(__file__).parent / "varloop/results/adaptive"
        hashes = set()
        for name, modes in [("queued", QUEUED), ("guard", GUARD)]:
            rows = list(
                map(json.loads, (path / (name + ".jsonl")).read_text().splitlines())
            )
            table = audit(rows, modes)
            current = {r["task_hash"] for r in rows}
            self.assertTrue(hashes.isdisjoint(current))
            hashes.update(current)
            table[True, 32, "adaptive"]["cutoff"] = 0
            with self.assertRaises(AssertionError):
                audit(rows, modes)
