"""Replay cross-request scheduling traces without hardware or weights."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.depth_table import load, sweep, tables


class DepthTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "rust" / "depth-results"
        self.match, self.rows, self.comparison = load(self.root)

    def render(self):
        with redirect_stdout(io.StringIO()) as out:
            tables(self.match, self.rows, self.comparison)
        return out.getvalue()

    def test_report(self):
        self.assertIn(self.render(), (self.root / "README.md").read_text())

    def test_live_parity(self):
        for r in self.rows[1:]:
            self.assertTrue(r["same_scores_as_overlap"])
            self.assertTrue(r["same_outputs_as_overlap"])
            self.assertEqual(r["packs"], self.rows[-1]["packs"])

    def test_bad_depth(self):
        self.comparison["cycles"][1]["runs"][0]["pipeline"]["depth"] = 2
        with self.assertRaises(AssertionError):
            sweep(self.comparison)

    def test_state_mismatch(self):
        self.comparison["cycles"][2]["comparisons"][1]["state_equal"] = False
        with self.assertRaises(AssertionError):
            sweep(self.comparison)

    def test_overlap_counted_twice(self):
        p = self.rows[3]["pipeline"]
        p["read_overlap"] = p["core"][0]
        with self.assertRaises(AssertionError):
            self.render()

    def test_split_controls(self):
        for c in self.match["cycles"]:
            runs = sorted(c["runs"], key=lambda r: r["mode"])
            self.assertEqual(runs[2]["pipeline"]["read_overlap"], 0)
            self.assertGreater(runs[3]["pipeline"]["overlap"][1], 0)
            self.assertGreater(runs[3]["pipeline"]["read_overlap"], 0)
