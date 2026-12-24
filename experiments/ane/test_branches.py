"""Replay the public timing fixtures and check offload coverage."""

import json
import unittest
from pathlib import Path

from branch_report import LAYERS, check_live, check_matches
from branch_timeline import intersect
from pack_profile import layout


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


class TestBranches(unittest.TestCase):
    def test_profile(self):
        rows = read("pack_profile")
        self.assertEqual(len(rows), 14)
        for c in (8192, 32768):
            group = [r for r in rows if r["context"] == c]
            self.assertEqual([r["width"] for r in group], [8, 1, 4, 8, 8, 4, 1])
            for i, r in enumerate(group):
                ops = layout(r["width"])
                self.assertEqual(i, r["pass"])
                self.assertEqual(r["encoders"], len(ops))
                self.assertEqual(set(r["ns"]), {name for name, k in ops})
                self.assertTrue(all(n > 0 for n in r["ns"].values()))
                self.assertTrue(0 < r["ngram_s"] < r["seconds"])

    def test_matched_and_live(self):
        for branch, layers in LAYERS.items():
            data = read(branch + "-results")
            self.assertEqual(len(data["matches"]), 84)
            for ctx in (8192, 32768):
                rows = [r for r in data["matches"] if r["context"] == ctx]
                check_matches(rows, layers, ctx)
                for key in ("rows", "calls", "matched", "context"):
                    bad = [dict(r) for r in rows]
                    bad[0][key] += 1
                    with self.assertRaises(AssertionError):
                        check_matches(bad, layers, ctx)
            self.assertEqual(
                [(r["c"], r["arm"]) for r in data["live"]],
                [(c, m) for c in (8, 16, 32) for m in ("gpu", "gate")],
            )
            for r in data["live"]:
                self.assertNotIn("outputs", r)
                self.assertEqual(r["passed_by_wave"], [r["c"]] * 3)
                self.assertAlmostEqual(r["tasks_min"], r["passed"] * 60 / r["seconds"])
                for k, v in check_live(r, layers).items():
                    self.assertEqual(v, r[k])

    def test_overlap(self):
        self.assertEqual(intersect(10, 30, [(3, 7), (8, 19), (14, 21), (25, 35)]), 16)
        self.assertEqual(intersect(10, 30, [(4, 8), (33, 39)]), 0)
        trace = read("branch_timeline")
        for k, count in LAYERS.items():
            row = trace[k]
            self.assertEqual(row["encoder_count"] + row["removed"], len(layout(8)))
            self.assertEqual(row["removed"], 30 if k == "gdn" else 40 * (8 * 4 + 2))
            self.assertEqual(len(row["samples"]), count)
            self.assertGreater(sum(x["both_ns"] for x in row["samples"]), 0)
            for x in row["samples"]:
                self.assertTrue(0 <= x["both_ns"] <= min(x["worker_ns"], x["metal_ns"]))

    def test_probe(self):
        data = read("branch_probe")
        for k, count in LAYERS.items():
            row = data[k]
            self.assertEqual(len(row["layers"]), count)
            self.assertEqual(len(row["l2"]), count)
            self.assertTrue(0 < max(row["l2"]) < 0.1)
            a, b, c = row["ane_w"]
            self.assertGreater(b, max(a, c))
