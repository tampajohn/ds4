import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.report import report


class RustComparison(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "rust"
        self.data = json.loads((self.root / "compare.json").read_text())

    def test_matches_report(self):
        with redirect_stdout(io.StringIO()) as buf:
            report(self.data)
        self.assertIn(buf.getvalue(), (self.root / "README.md").read_text())

    def test_incomplete(self):
        self.data["runs"].pop()
        with self.assertRaises(AssertionError):
            report(self.data)

    def test_error_regression(self):
        self.data["rust"]["R"][0] += 0.01
        with self.assertRaises(AssertionError):
            report(self.data)
