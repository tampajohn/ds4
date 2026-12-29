"""Audit live choices using only the Python standard library."""

import json
import sys
from pathlib import Path
from statistics import mean

if __package__:
    from .pair_policy import schedule
else:
    from pair_policy import schedule


def audit(rows):
    modes = [2, "free", "individual", "packed", 3]
    assert len(rows) == 30
    for i, row in enumerate(rows):
        n = row["n"]
        assert n == [8, 16, 32, 32, 16, 8][i // 5]
        m = row["mode"]
        assert m == (modes if i < 15 else modes[::-1])[i % 5]
        assert len(row["passes"]) == len(row["outcomes"]) == n
        assert len(set(row["passes"])) == row["groups"]
        assert sum(row["outcomes"]) == row["correct"]
        assert row["wall"] >= row["prefix_s"] + row["route_s"] + row["decode_s"] > 0
        if m in ("free", "packed"):
            assert len(row["gain"]) == n
            assert row["passes"] == schedule(row["gain"], m)
        elif isinstance(m, int):
            assert row["passes"] == [m] * n
        else:
            assert set(row["passes"]) <= set(range(1, 6))


def show(root):
    rows = [json.loads(s) for s in (root / "pair_live.jsonl").read_text().splitlines()]
    audit(rows)
    for mode in (2, 3, "free", "packed"):
        a, b = [r for r in rows if r["mode"] == mode and r["n"] == 32]
        assert a["passes"] == b["passes"] and a["outcomes"] == b["outcomes"]
    print(
        "| C | Policy | Groups | Mean loops | Correct per run | Mean wall s | Correct/min |"
    )
    print("|---:|:---|---:|---:|:---|---:|---:|")
    for n in (8, 16, 32):
        for m in (2, 3, "individual", "free", "packed"):
            a, b = [r for r in rows if r["n"] == n and r["mode"] == m]
            t = mean([a["wall"], b["wall"]])
            depth = mean(a["passes"] + b["passes"])
            rate = 30 * (a["correct"] + b["correct"]) / t
            print(
                f"| {n} | {m} | {mean([a['groups'], b['groups']]):g} | {depth:.2f} | {a['correct']}, {b['correct']} | {t:.2f} | {rate:.1f} |"
            )

    records = {r["mode"]: r for r in rows if r["n"] == 32}
    two, three = (records[d]["outcomes"] for d in [2, 3])
    gains = records["free"]["gain"]
    order = sorted(range(32), key=lambda i: -gains[i])
    fixes = [str(j) for j, i in enumerate(order, 1) if three[i] and not two[i]]
    losses = sum(a and not b for a, b in zip(two, three))
    print(
        f"\nAt C=32 the third loop fixed {len(fixes)} examples and spoiled {losses}. The fixes ranked {', '.join(fixes)} by predicted gain, highest first."
    )


if __name__ == "__main__":
    show(Path(sys.argv[1]))
