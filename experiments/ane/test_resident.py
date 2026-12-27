"""Offline audit of resident trial timing, cache work and order."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.resident_table import check, display


class ResidentTest(unittest.TestCase):
    root = Path(__file__).parent / "rust" / "resident-results"

    def records(self, seq, c=8):
        return json.loads(
            (self.root / f"resident-{seq}-{c}" / "summary.json").read_text()
        )

    def test_replay(self):
        for seq, counts in [
            ("bugah", [8]),
            ("bafhc", [8]),
            ("bhgghb", [8, 16, 32]),
            ("bsmmsb", [8, 16, 32]),
            ("bxwwxb", [8, 16, 32]),
        ]:
            with redirect_stdout(io.StringIO()) as captured:
                display(self.root, seq, counts)
            self.assertIn(captured.getvalue(), (self.root / "README.md").read_text())

    def test_fused_projection(self):
        trial = self.records("bugah")[2]
        self.assertEqual(trial["reference_index"], 1)
        self.assertTrue(trial["same_scores"] and trial["same_text"])

    def test_cache_coverage(self):
        records = self.records("bafhc")
        for i in (2, 4):
            self.assertTrue(records[i]["same_text"])
            self.assertLess(records[i]["projected"], records[i]["front_rows"])
        records[2]["projected"] -= 1
        with self.assertRaises(AssertionError):
            check(records, "bafhc", 8)

    def test_evict(self):
        records = self.records("bhgghb")
        records[1]["reads"] = 1
        with self.assertRaises(AssertionError):
            check(records, "bhgghb", 8)

    def test_full_admission(self):
        for c in (8, 16, 32):
            rows = self.records("bxwwxb", c)
            check(rows, "bxwwxb", c)
            for r in rows:
                self.assertEqual(r["passed"], 3 * c)
                self.assertEqual(r["changed_stripped"], 0)
                self.assertEqual(r["changed_top1"], 0)
                self.assertEqual(bool(r["packs"][c - 1]), bool(r["full_admission"]))
            self.assertTrue(rows[4]["same_scores"] and rows[4]["same_text"])
            rows[1]["full_admission"] = False
            with self.assertRaises(AssertionError):
                check(rows, "bxwwxb", c)
