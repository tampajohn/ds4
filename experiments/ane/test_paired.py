"""Replay archived trials without model assets."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.pair_table import audit, dominates, load, table


class PairTest(unittest.TestCase):
    root = Path(__file__).parent / "rust" / "paired-results"

    def test_order_reversal(self):
        runs = load(self.root, "paired", 32)
        self.assertEqual([dominates(r["whole"], r["gpu"]) for r in runs], [True, False])
        with redirect_stdout(io.StringIO()) as buf:
            table(self.root, "paired", [32])
        self.assertIn(buf.getvalue(), (self.root / "README.md").read_text())

    def test_require_all_metrics(self):
        ref = load(self.root, "paired", 32)[0]["gpu"]
        good = dict(ref, tok_s=100, tasks_min=500, p95_return=1, mean_gap=0.01)
        self.assertTrue(dominates(good, ref))
        for k in ("tok_s", "tasks_min", "p95_return", "mean_gap"):
            self.assertFalse(dominates({**good, k: ref[k]}, ref))
        self.assertFalse(dominates(dict(good, passed=95), ref))

    def test_reject_missing_rows(self):
        r = load(self.root, "paired", 32)[0]["whole"]
        with self.assertRaises(AssertionError):
            audit(dict(r, tail_rows=0))

    def test_merged_trials(self):
        root = self.root.parent / "merged-results"
        with redirect_stdout(io.StringIO()) as buf:
            table(root, "merged", [8, 16, 32])
        self.assertIn(buf.getvalue(), (root / "README.md").read_text())
        for run in load(root, "merged", 16):
            self.assertTrue(dominates(run["early"], run["gpu_merge"]))
            self.assertFalse(dominates(run["early"], run["gpu"]))
            with self.assertRaises(AssertionError):
                audit(dict(run["early"], early_rows=0))
