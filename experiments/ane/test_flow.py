"""Replay validation against the checked-in hardware observations."""

import copy
import json
import unittest
from pathlib import Path

from flow_report import ARMS, BULK, check


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(Path(__file__).with_name("flow.json").read_text())

    def test_matrix(self):
        self.assertEqual(
            [(r["c"], r["arm"]) for r in self.rows],
            [(c, a) for c in (8, 16, 32) for a in ARMS] + [(32, a) for a in BULK],
        )
        for r in self.rows:
            check(r)
            self.assertEqual(r["different_lines"], 0)
            self.assertAlmostEqual(r["tasks_min"], 60 * r["passed"] / r["seconds"])
            self.assertAlmostEqual(r["tok_s"], r["tokens"] / r["seconds"])
            self.assertAlmostEqual(
                r["with_prefix"],
                60 * r["passed"] / (r["build"] + r["restore"] + r["seconds"]),
            )

    def test_negative_controls(self):
        row = next(r for r in self.rows if r["arm"] == "aneDynamic" and r["c"] == 32)
        for field in ("reads", "ahead", "tokens", "passed", "packs4", "seconds"):
            with self.subTest(field=field):
                bad = copy.deepcopy(row)
                bad[field] += 1
                with self.assertRaises(AssertionError):
                    check(bad)
        for group in [0, 1]:
            bad = copy.deepcopy(row)
            bad["lanes"][group]["mask"] ^= 2
            with self.assertRaises(AssertionError):
                check(bad)


if __name__ == "__main__":
    unittest.main()
