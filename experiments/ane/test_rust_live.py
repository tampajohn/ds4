"""Validate native continuous-batching samples without a Mac or checkpoint."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.live_table import tables


class RustLiveTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "rust"
        self.rows = json.loads((self.root / "summary.json").read_text())
        self.match = json.loads((self.root / "matched.json").read_text())

    def render(self):
        with redirect_stdout(io.StringIO()) as buf:
            tables(self.rows, self.match)
        return buf.getvalue()

    def test_report(self):
        self.assertIn(self.render(), (self.root / "LIVE.md").read_text())

    def test_missing_work(self):
        next(r for r in self.rows if r["arm"] == "pair")["ple_rows"] -= 128
        with self.assertRaises(AssertionError):
            self.render()

    def test_duplicate_admission(self):
        self.rows[0]["packs"][0] += 1
        with self.assertRaises(AssertionError):
            self.render()

    def test_unpaired(self):
        self.match["pairs"][3]["worker"] = self.match["pairs"][2]["worker"]
        with self.assertRaises(AssertionError):
            self.render()
