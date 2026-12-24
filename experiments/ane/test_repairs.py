"""Run with python3 experiments/ane/test_repairs.py."""

import ast
import unittest

from repairs import number, problems, score


class RepairTests(unittest.TestCase):
    def test_reference(self):
        output = []
        for fn, spec, _ in problems():
            k = next(int(s) for s in spec.split() if s.isdecimal())
            expr = {
                "pages": f"-(-x//{k})",
                "last": f"x%{k}",
                "limit": f"x if x<{k} else {k}",
                "blocks": f"x-x%{k}",
                "bytes": f"4+x*{k}",
                "offset": f"max({k}-x,0)",
                "rotate": f"(1+x)%{k}",
                "align": f"-(-x//{k})*{k}",
            }[fn]
            output.append([1, (fn + '.py")').encode().hex(), expr.encode().hex()])
        row = {
            "c": 32,
            "waves": 3,
            "tokens": 32,
            "rounds": 1,
            "accepted": 0,
            "seconds": 2,
            "decode": 1,
        }
        self.assertEqual(score(dict(row, outputs=output))["passed_by_wave"], [32] * 3)
        output[0] = [0, "", ""]
        output[1][2] = b"x".hex()
        self.assertEqual(score(dict(row, outputs=output))["passed"], 94)

    def test_reject(self):
        for expr in (
            "run(x)",
            "x.__class__",
            "2**1000",
            "True",
            "[x]",
            "999999",
            "min(x, y=1)",
        ):
            with self.assertRaises(ValueError):
                number(ast.parse(expr, mode="eval").body, 0)


if __name__ == "__main__":
    unittest.main()
