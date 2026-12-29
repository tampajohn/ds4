"""Replay stock controls, specialist scores and equal-budget assignments."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.specialist_report import check, diagnose, load, show


class SpecialistTests(unittest.TestCase):
    root = Path(__file__).parent / "varloop" / "results" / "specialist"

    def test_fit(self):
        fit = json.loads((self.root / "fit.json").read_text())
        self.assertEqual(fit["changed"], 0)
        self.assertLess(fit["max_error"], 0.02)
        self.assertEqual(
            [
                fit[k]["train_positive"]
                for k in ("improvement", "regression", "convergence")
            ],
            [633, 122, 2693],
        )

    def test_reject_mismatched_tasks(self):
        table = load(self.root)
        check(table)
        table[32, "stock4"]["task_hash"] = "broken"
        with self.assertRaises(AssertionError):
            check(table)

    def test_arbitration(self):
        table = load(self.root)
        check(table)
        result = diagnose(table, None)
        self.assertEqual(
            result[0],
            sum(table[i, 2]["correct"] for i in range(0, 256, 32))
            + result[1]
            - result[3],
        )
        table[0, "specialist"]["gains"][0] += 0.1
        with self.assertRaises(AssertionError):
            check(table)

    def test_report(self):
        with redirect_stdout(io.StringIO()) as buf:
            show(self.root)
        self.assertIn(buf.getvalue(), (self.root / "README.md").read_text())
