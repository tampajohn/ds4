"""Checks that recorded policies and throughput are replayable without the Mac."""

import io
import itertools
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.trajectory_policy import choose, gain
from varloop.trajectory_report import equal_work, initial, mixed, paired


class TrajectoryTests(unittest.TestCase):
    root = Path(__file__).parent / "varloop" / "results"

    def test_cost(self):
        logits = [
            [0, 1, 2],
            [1, 2, 3],
            [4, 1, 0],
            [0, 1, 1],
            [0, 1, 0],
            [0, 1, 0],
            [1, 1, 1],
            [2, 0, 0],
        ]

        def score(p):
            return sum(gain(x) - 0.065 for x, v in zip(logits, p) if v == 3) - 0.25 * (
                len(set(p)) > 1
            )

        best = max(
            score(p)
            for p in itertools.product((2, 3), repeat=8)
            if p.count(3) not in (1, 7)
        )
        self.assertAlmostEqual(score(choose(logits)), best)
        self.assertEqual(choose([[0, 0, 0]] * 32), [2] * 32)

    def test_pairs(self):
        self.assertEqual(paired([True, False, True], [False, True, False]), (2, 1))
        with self.assertRaises(ValueError):
            paired([False], [])

    def test_baseline(self):
        with redirect_stdout(io.StringIO()) as b:
            initial(self.root)
        self.assertIn(b.getvalue(), (self.root / "trajectory.md").read_text())

    def test_mixed(self):
        with redirect_stdout(io.StringIO()) as b:
            mixed(self.root)
        self.assertIn(b.getvalue(), (self.root / "trajectory.md").read_text())

    def test_export(self):
        fit = json.loads((self.root / "trajectory_fit.json").read_text())
        for key in ("coach", "control"):
            self.assertEqual(fit[key]["changed"], 0)
        self.assertLess(fit["coach"]["forecast_mse"], fit["coach"]["mean_delta_mse"])

    def test_confirm(self):
        with redirect_stdout(io.StringIO()) as b:
            mixed(self.root, True)
        self.assertIn(b.getvalue(), (self.root / "trajectory.md").read_text())

    def test_matched(self):
        with redirect_stdout(io.StringIO()) as b:
            equal_work(self.root)
        self.assertIn(b.getvalue(), (self.root / "trajectory.md").read_text())
