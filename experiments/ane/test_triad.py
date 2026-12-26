"""Offline checks of the two randomized projection sweeps."""

import json
import unittest
from pathlib import Path


class TriadTest(unittest.TestCase):
    def test_measurements(self):
        for name, modes in (
            ("triad", "idle G S A GS GA SA GSA B BS BA BSA P R GR"),
            ("queued", "idle Q S A QS QA SA QSA W WS WA WSA QR QP P SP QSP R"),
        ):
            data = json.loads(Path(__file__).with_name(name + ".json").read_text())
            self.assertEqual(int(min(data["tune"], key=data["tune"].get)), data["jobs"])
            for rep in range(3):
                subset = [r for r in data["runs"] if r["rep"] == rep]
                self.assertCountEqual([r["mode"] for r in subset], modes.split())
                for r in subset:
                    self.assertGreater(r["samples"], 12)
                    self.assertGreater(r["chip_power"], 0)
                    self.assertEqual(
                        set(r["perf"]), set(r["mode"]) if r["mode"] != "idle" else set()
                    )
                    for k, p in r["perf"].items():
                        self.assertGreater(p["n"], 0)
                        self.assertAlmostEqual(
                            p["elapsed"] + p["late"] - p["over"], 2.5
                        )
                        self.assertLess(abs(p["late"]), 0.05)
                        self.assertLess(p["over"], 0.1)
                        self.assertEqual(
                            p["n"] % (30 if k in "QW" else 4 if k == "B" else 1), 0
                        )
            e = data["errors"]
            self.assertEqual(set(e), set("GSAPR"))
            for a in e.values():
                self.assertEqual(len(a), 30)
                self.assertGreater(min(a), 0)
            self.assertLess(max(e["S"]), 1e-5)
            self.assertLess(max(e["G"]), 0.001)
            self.assertLess(max(e["R"]), 0.001)
            self.assertLess(max(e["R"]), min(e["P"]))
            self.assertLess(max(e["P"]), min(e["A"]))
