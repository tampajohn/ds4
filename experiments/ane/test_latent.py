"""Verify the live correction and controls from recorded metadata."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from varloop.latent_report import audit, probe, read, summary


class LatentTests(unittest.TestCase):
    folder = Path(__file__).parent / "varloop/results/latent"

    def test_export(self):
        fit = json.loads((self.folder / "fit.json").read_text())
        self.assertLess(fit["latent"]["max_score_error"], 0.02)
        loss = fit["latent"]["mse_by_scale"]
        self.assertLess(loss["1"], loss["0"])
        checks = json.loads((self.folder / "check.json").read_text())
        self.assertEqual([r["depth"] for r in checks], [2, 2, 3, 3])
        for r in checks:
            self.assertEqual(r["max_logit_errors"], [0] * 4)

    def test_cache(self):
        rows = read(self.folder / "probe.jsonl")
        with redirect_stdout(io.StringIO()):
            probe(rows)
            rows[0]["replay"][0] = 1
            with self.assertRaises(AssertionError):
                probe(rows)

    def test_matched(self):
        rows = read(self.folder / "live.jsonl")
        t = audit(rows)
        for c in (8, 16):
            self.assertEqual(summary(t, c, "latent")[:3], [162, 0, 0])
        t[8, 0, "latent"]["passes"][0] = 1
        with self.assertRaises(AssertionError):
            audit(rows)

    def test_followup(self):
        rows = read(self.folder / "stress.jsonl")
        t = audit(rows, True)
        self.assertEqual(summary(t, 8, "random")[:3], [157, 1, 6])
        self.assertEqual(summary(t, 16, "lift", "latent")[1:3], [0, 0])
        t[8, 0, "random"]["passes"].reverse()
        if t[8, 0, "random"]["passes"] == t[8, 0, "random"]["passes"][::-1]:
            t[8, 0, "random"]["passes"][0] = 0
        with self.assertRaises(AssertionError):
            audit(rows, True)

    def test_midpoint(self):
        t = audit(read(self.folder / "midpoint.jsonl"), midpoint=True)
        for c in (8, 16):
            self.assertEqual(summary(t, c, "latent")[:3], [162, 0, 0])
            self.assertEqual(
                sum(t[c, i, "latent"]["passes"].count(2) for i in range(0, 192, c)), 72
            )
