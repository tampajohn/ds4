"""Offline integrity checks for matched safety and continuous trials."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.stream_report import audit, read, report


class StreamTests(unittest.TestCase):
    folder = Path(__file__).parent / "varloop/results/stream"

    def test_controls(self):
        rows = read(self.folder / "units.jsonl")
        self.assertEqual(
            {(r["c"], r["busy"], r["unit"]) for r in rows},
            {
                (c, b, u)
                for c in (8, 16)
                for b in (False, True)
                for u in ("ane", "cpu", "gpu")
            },
        )
        for r in rows:
            self.assertEqual(r["c"] * r["calls"], 768)
            self.assertEqual(r["changed"], 0)
            self.assertLessEqual(r["median_ms"], r["p95_ms"])
        data = json.loads((self.folder / "latent.json").read_text())
        for seed in [113, 211, 307]:
            pair = [r for r in data["runs"] if r["seed"] == seed]
            self.assertEqual([r["weight"] for r in pair], [0, 1])
            self.assertLess(pair[1]["mse"], data["copy_mse"])

    def test_replay(self):
        with redirect_stdout(io.StringIO()):
            report(self.folder)

    def test_cache_accounting(self):
        rows = read(self.folder / "stream.jsonl")
        r = next(r for r in rows if r["events"])
        event = r["events"][0]
        r["events"].append(event)
        with self.assertRaises(AssertionError):
            audit(rows)
        r["events"].pop()
        r["occupancy"][0][1] += 1
        with self.assertRaises(AssertionError):
            audit(rows)
