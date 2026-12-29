"""Validate the six-bit trial against independently recorded tasks and scores."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.precision_report import audit, load, show


class PrecisionTests(unittest.TestCase):
    root = Path(__file__).parent / "varloop" / "results" / "precision"

    def test_records(self):
        table = load(self.root)
        audit(table)
        table[0, "specialist6"]["dense_bits"] = 4
        with self.assertRaises(AssertionError):
            audit(table)

    def test_matching(self):
        table = load(self.root)
        table[32, "stock6"]["task_hash"] = "different"
        with self.assertRaises(AssertionError):
            audit(table)

    def test_ranking(self):
        for m in ("specialist6", "transfer", "convergence"):
            table = load(self.root)
            table[0, m]["gains"][0] += 0.2
            with self.assertRaises(AssertionError):
                audit(table)

    def test_fit(self):
        fit = json.loads((self.root / "fit.json").read_text())
        self.assertLess(fit["max_error"], 0.02)
        self.assertEqual(
            fit["improvement"]["train_positive"] - fit["regression"]["train_positive"],
            fit["training_correct"][1] - fit["training_correct"][0],
        )

    def test_replay(self):
        with redirect_stdout(io.StringIO()) as buf:
            show(self.root)
        self.assertIn(buf.getvalue(), (self.root / "README.md").read_text())
