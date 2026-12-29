"""Offline tests for the transition predictor's batch scheduler."""

import io
import itertools
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.pair_policy import FRAGMENT, MIN_GROUP, PRICE, schedule
from varloop.pair_report import show


class PairTests(unittest.TestCase):
    root = Path(__file__).parent / "varloop" / "results"

    def test_small_batch(self):
        g = [0.9] * 4 + [-0.8] * 3
        self.assertEqual(schedule(g, "free"), [3] * 4 + [2] * 3)
        self.assertEqual(schedule(g, "packed"), [3] * 7)
        self.assertEqual(schedule([PRICE] * 16, "packed"), [2] * 16)

    def test_penalty(self):
        self.assertEqual(schedule([0.09] * 8 + [0] * 8, "packed"), [2] * 16)
        self.assertEqual(schedule([0.9, -0.9] * 8, "packed"), [3, 2] * 8)

    def test_optimal(self):
        g = [0.75, -0.45, 0.01, 0.6] * 4

        def utility(choices):
            return sum(x - PRICE for x, p in zip(g, choices) if p == 3) - FRAGMENT * (
                len(set(choices)) > 1
            )

        scores = [
            utility(c)
            for c in itertools.product([2, 3], repeat=len(g))
            if len(set(c)) == 1 or min(c.count(2), c.count(3)) >= MIN_GROUP
        ]
        self.assertAlmostEqual(utility(schedule(g, "packed")), max(scores))

    def test_record(self):
        fit = json.loads((self.root / "pair_fit.json").read_text())
        self.assertEqual(fit["changed"], 0)
        self.assertLess(fit["max_delta"], 0.05)
        with redirect_stdout(io.StringIO()) as buf:
            show(self.root)
        self.assertIn(buf.getvalue(), (self.root / "pair.md").read_text())
