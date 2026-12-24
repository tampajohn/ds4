"""Closed fixture tools and a bounded arithmetic expression interpreter."""

import ast
import json
import operator
import sys
from pathlib import Path


def problems():
    for k in (7, 13, 5, 11, 9, 4, 16, 23, 17, 6, 10, 3):
        for fn, spec, want in [
            (
                "pages",
                "number of pages needed for x records with {k} records per page, rounding up",
                lambda x, k=k: (x + k - 1) // k,
            ),
            (
                "last",
                "the zero-based slot of record x in a circular buffer of length {k}",
                lambda x, k=k: x % k,
            ),
            (
                "limit",
                "x clamped between zero and {k} inclusive",
                lambda x, k=k: min(x, k),
            ),
            (
                "blocks",
                "largest multiple of {k} less than or equal to x",
                lambda x, k=k: x // k * k,
            ),
            (
                "bytes",
                "storage in bytes for x records of {k} bytes each plus a 4-byte header",
                lambda x, k=k: x * k + 4,
            ),
            (
                "offset",
                "remaining capacity after x items, never negative, starting capacity {k}",
                lambda x, k=k: max(0, k - x),
            ),
            (
                "rotate",
                "next slot after index x, wrapping every {k} slots",
                lambda x, k=k: (x + 1) % k,
            ),
            (
                "align",
                "smallest multiple of {k} greater than or equal to x",
                lambda x, k=k: (x + k - 1) // k * k,
            ),
        ]:
            yield fn, spec.format(k=k), [want(x) for x in range(101)]


def fixtures(d, src):
    with (d / "jobs.txt").open("w") as f:
        for fn, spec, answers in problems():
            path = fn + ".py"
            print(path, file=f)
            print(
                f'File: {path}|Issue: incorrect return value. Fix {fn}(x).|Expected: {spec}.|First inspect the file by completing this call exactly:|open_file("',
                file=f,
            )
            print(
                f'# {path}|def {fn}(x):|    return x||# Tests failed. Expected {fn}(2) == {answers[2]} and {fn}(17) == {answers[17]}.|# Corrected implementation using one integer expression:|def {fn}(x):|    """Return {spec}. x is a nonnegative integer."""|    return',
                file=f,
            )
    # Stable public repository prefix, with no session data.
    (d / "repository.txt").write_bytes(src.read_bytes()[:500000])


ops = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def number(node, x):
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and abs(node.value) < 10000
    ):
        return node.value
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -number(node.operand, x)
    if (
        isinstance(node, ast.IfExp)
        and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
    ):
        cmp = {
            ast.Lt: operator.lt,
            ast.LtE: operator.le,
            ast.Gt: operator.gt,
            ast.GtE: operator.ge,
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
        }.get(type(node.test.ops[0]))
        if cmp is None:
            raise ValueError
        ok = cmp(number(node.test.left, x), number(node.test.comparators[0], x))
        return number(node.body if ok else node.orelse, x)
    if isinstance(node, ast.BinOp) and type(node.op) in ops:
        n = ops[type(node.op)](number(node.left, x), number(node.right, x))
        if abs(n) < 10**10:
            return n
    if (
        isinstance(node, ast.Call)
        and not node.keywords
        and isinstance(node.func, ast.Name)
        and node.func.id in ("min", "max")
        and 2 <= len(node.args) <= 4
    ):
        return (min if node.func.id == "min" else max)(number(a, x) for a in node.args)
    raise ValueError


def score(row):
    output = row.pop("outputs")
    assert (
        len(output) == row["c"] * row["waves"]
        and row["tokens"] == row["c"] * row["rounds"] + row["accepted"]
    )
    opened = passed = 0
    by_wave = [0] * row["waves"]
    index = -1
    for (found, request, answer), (fn, _, expected) in zip(output, problems()):
        index += 1
        assert bool(found) == bytes.fromhex(request).startswith((fn + '.py")').encode())
        opened += found
        if not found:
            continue
        try:
            text = bytes.fromhex(answer).decode().splitlines()[0].strip()
            if len(text) > 160:
                continue
            node = ast.parse(text, mode="eval").body
            if len(list(ast.walk(node))) <= 48 and all(
                number(node, x) == y for x, y in enumerate(expected)
            ):
                passed += 1
                by_wave[index // row["c"]] += 1
        except (ValueError, SyntaxError, ArithmeticError, IndexError, RecursionError):
            pass
    row.update(
        passed_by_wave=by_wave,
        opened=opened,
        passed=passed,
        tasks_min=60 * passed / row["seconds"],
        tok_s=row["tokens"] / row["seconds"],
        decode_tok_s=row["tokens"] / row["decode"],
    )
    return row


if __name__ == "__main__":
    if sys.argv[1] == "build":
        fixtures(Path(sys.argv[2]), Path("ds4.c"))
    else:
        for f in sys.argv[1:]:
            print(json.dumps(score(json.loads(Path(f).read_text()))))
