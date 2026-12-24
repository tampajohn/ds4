"""Regression checks over the anonymized hardware observations."""

import copy
import json
import unittest
from pathlib import Path

from schedule_report import check_pacing, check_prefix, check_returns


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).parent
        cls.results = json.loads((cls.root / "schedule.json").read_text())

    def test_continuations(self):
        check_prefix(self.results["stable"])
        controls = json.loads((self.root / "pack-controls.json").read_text())
        check_prefix(controls["stable_first"])
        check_prefix(controls["no_dense_split_k"])
        with self.assertRaises(AssertionError):
            check_prefix(controls["raw_split_moe"])

    def test_restoration(self):
        rows = copy.deepcopy(self.results["resident"])
        check_returns(rows)
        rows[-1]["matched"] -= 1
        with self.assertRaises(AssertionError):
            check_returns(rows)
        rows[-1]["matched"] += 1
        rows[-1]["hits"] = 2
        with self.assertRaises(AssertionError):
            check_returns(rows)

    def test_pacing(self):
        rows = copy.deepcopy(self.results["pacing"])
        check_pacing(rows)
        rows[2]["evicted_bytes"] = 1
        with self.assertRaises(AssertionError):
            check_pacing(rows)

    def test_placement(self):
        rows = self.results["repairs"]
        self.assertEqual(len(rows), 8)
        for r in rows:
            mask = r["worker_mask"]
            self.assertEqual(mask != 0, r["worker_s"] > 0)
            self.assertEqual(r["passed_by_wave"], [r["c"]] * 3)
            if r["arm"] == "aneRoute":
                self.assertFalse(mask & 1)
                for i, ms in enumerate(r["round_ms"][:-1]):
                    self.assertEqual(bool(mask & (2 << i)), ms >= 100)


if __name__ == "__main__":
    unittest.main()
