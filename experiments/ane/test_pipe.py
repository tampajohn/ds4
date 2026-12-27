"""Audit double buffering without requiring Metal or the model."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.pipe_table import cycles, live_row, load, tables


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "rust" / "pipe-results"
        self.match, self.rows = load(self.root)

    def test_report(self):
        with redirect_stdout(io.StringIO()) as buf:
            tables(self.match, self.rows)
        self.assertIn(buf.getvalue(), (self.root / "README.md").read_text())

    def test_output_parity(self):
        for c in self.match["cycles"][1:]:
            for x in c["comparisons"][1:]:
                self.assertTrue(x["state_equal"])
                self.assertEqual((x["scores"], x["top"]), (0, 0))

    def test_live_equivalence(self):
        for r in self.rows[1:]:
            self.assertTrue(r["same_scores_as_overlap"])
            self.assertTrue(r["same_outputs_as_overlap"])

    def test_corrupt_state(self):
        self.match["cycles"][1]["comparisons"][2]["state_equal"] = False
        with self.assertRaises(AssertionError):
            cycles(self.match)

    def test_overrun(self):
        for arm in (2, 3):
            r = self.rows[arm]
            r["pipeline"]["overlap"][0] = r["pipeline"]["gpu"][1] + 1
            with self.assertRaises(AssertionError):
                live_row(r)

    def test_lost_pack(self):
        r = self.rows[3]
        r["pipeline"]["rows"] -= 128
        with self.assertRaises(AssertionError):
            live_row(r)

    def test_disjoint_controls(self):
        for c in cycles(self.match):
            self.assertEqual(c[2]["pipeline"]["overlap"], [0, 0])
            self.assertGreater(min(c[3]["pipeline"]["overlap"]), 0)


class WidePipelineTest(PipelineTest):
    def setUp(self):
        self.root = Path(__file__).parent / "rust" / "wide-results"
        self.match, self.rows = load(self.root)

    def test_full_width(self):
        self.assertEqual(self.match["c"], 32)
        for group in cycles(self.match):
            for r in group[2:]:
                self.assertEqual(r["pipeline"]["rows"], 2048)
        for r in self.rows[2:]:
            self.assertEqual(len(r["packs"]), 16)
            self.assertGreater(r["packs"][-1], 0)
            self.assertEqual(r["pipeline"]["packs"], sum(r["packs"][8:]))

    def test_reject_narrow_cycle(self):
        self.match["cycles"][1]["runs"][1]["pipeline"]["rows"] = 1024
        with self.assertRaises(AssertionError):
            cycles(self.match)

    def test_reject_wrong_rejoin(self):
        self.rows[3]["pipeline"]["depth"] = 2
        with self.assertRaises(AssertionError):
            live_row(self.rows[3])
