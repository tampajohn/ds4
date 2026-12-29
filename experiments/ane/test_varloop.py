"""Replay variable-depth measurements without an MLX installation."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.report import audit_coverage, audit_live, load, show


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "varloop" / "results"
        self.data = json.loads((self.root / "oracle.json").read_text())

    def test_depths(self):
        audit_coverage(self.data)
        self.data["outcomes"][-1][0] = not self.data["outcomes"][-1][0]
        with self.assertRaises(AssertionError):
            audit_coverage(self.data)

    def test_route(self):
        rows = load(self.root / "live.jsonl")
        audit_live(rows, self.data)
        row = next(r for r in rows if r["mode"] == "individual")
        row["passes"][0] = 0
        with self.assertRaises(AssertionError):
            audit_live(rows, self.data)

    def test_resume(self):
        self.assertEqual(
            json.loads((self.root / "resume.json").read_text()), [[0, 0]] * 5
        )
        self.assertEqual(self.data["changed"], 0)

    def test_report(self):
        with redirect_stdout(io.StringIO()) as buf:
            show(self.root)
        self.assertIn(buf.getvalue(), (self.root / "README.md").read_text())
