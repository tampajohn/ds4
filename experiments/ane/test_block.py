"""Replay block-zero measurements without weights, Core AI or Rust."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rust.block_table import check, load, matched, tables


class BlockTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "rust" / "block-results"
        self.rows, self.matches, self.probes = load(self.root)

    def test_table(self):
        with redirect_stdout(io.StringIO()) as output:
            tables(self.rows, self.matches, self.probes)
        self.assertIn(output.getvalue(), (self.root / "README.md").read_text())

    def test_partial_offload(self):
        r = next(x for x in self.rows if x["arm"] == "pair" and x["c"] == 32)
        for name in ("front_rows", "tail_rows", "shared_rows"):
            with self.subTest(field=name), self.assertRaises(AssertionError):
                check({**r, name: r[name] - 128})

    def test_front_control(self):
        r = next(x for x in self.rows if x["arm"] == "front")
        with self.assertRaises(AssertionError):
            check({**r, "tail_rows": 128, "shared_rows": 128})

    def test_missing_match(self):
        m = self.matches["front"]
        m["pairs"].pop()
        with self.assertRaises(AssertionError):
            matched(m)

    def test_probe_errors(self):
        # Comparisons use all nine arrays so an output layout error is visible.
        for probe in self.probes.values():
            self.assertEqual(
                set(probe["errors"]),
                {
                    "qkv",
                    "gate",
                    "alpha",
                    "beta",
                    "attn_inject",
                    "ffn_inject",
                    "residual",
                    "ffn_mix",
                    "shared",
                },
            )
