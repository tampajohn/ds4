"""Standard-library audit for the expanded training pool."""

import copy
import unittest

from varloop.pool_report import POLICIES, audit, exact


class PoolTests(unittest.TestCase):
    def test_paired_sign(self):
        self.assertEqual(exact(0, 0), 1)
        self.assertEqual(exact(1, 1), 1)
        self.assertEqual(exact(5, 0), 1 / 16)
        self.assertEqual(exact(4, 7), exact(7, 4))

    def test_decision(self):
        rows = []
        for mode in POLICIES:
            for offset in range(0, 256, 32):
                rows.append(
                    {
                        "offset": offset,
                        "source": "pyx" if offset < 128 else "mbpp",
                        "mode": mode,
                        "passes": [mode] * 32
                        if isinstance(mode, int)
                        else [2] * 16 + [3] * 16,
                        "outcomes": [False] * 32,
                        "correct": 0,
                        "tokens": 128,
                        "decode_s": 0.5,
                        "wall": 2.0,
                        "wait_s": 0.01,
                        "gains": list(range(32)),
                    }
                )
        audit(rows)
        for k, v in [
            ("offset", 0),
            ("source", "pyx"),
            ("correct", 17),
            ("gains", list(range(32))[::-1]),
            ("wall", 0),
        ]:
            bad = copy.deepcopy(rows)
            bad[-1][k] = v
            with self.assertRaises(AssertionError):
                audit(bad)
