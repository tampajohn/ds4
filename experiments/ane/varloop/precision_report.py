"""Replay the matched six-bit comparison with the standard library."""

import json
import sys
from pathlib import Path

if __package__:
    from .pool_report import comparison, quota_distribution, replay, totals
else:
    from pool_report import comparison, quota_distribution, replay, totals

OFFSETS = range(0, 256, 32)
MODES = (
    "stock4",
    "specialist",
    "stock6",
    2,
    3,
    "shuffle",
    "transfer",
    "convergence",
    "specialist6",
)


def load(root):
    table = {}
    for bits in (4, 6):
        for s in (root / f"live{bits}.jsonl").read_text().splitlines():
            r = json.loads(s)
            key = r["offset"], r["mode"]
            assert r["dense_bits"] == bits and key not in table
            table[key] = r
    return table


def audit(table):
    assert set(table) == {(i, m) for i in OFFSETS for m in MODES}
    assert len({table[i, 2]["task_hash"] for i in OFFSETS}) == 8
    for (i, m), r in table.items():
        assert r["mode"] == m and r["offset"] == i
        assert r["task_hash"] == table[i, 2]["task_hash"]
        assert r["eos"] == 200006 and r["source"] == ("pyx" if i < 128 else "mbpp")
        assert r["dense_bits"] == (4 if m in ("stock4", "specialist") else 6)
        assert len(r["outcomes"]) == 32 and all(type(v) is bool for v in r["outcomes"])
        assert r["correct"] == sum(r["outcomes"]) and 32 <= r["tokens"] <= 2048
        assert 0 < r["decode_s"] <= r["wall"]
        if m in (2, 3, "stock4", "stock6"):
            assert r["passes"] == [2 if m == 2 else 3] * 32
            continue
        assert (
            len(r["passes"]) == 32
            and r["passes"].count(2) == r["passes"].count(3) == 16
        )
        if m == "shuffle":
            continue
        assert len(r["gains"]) == len(r["specialists"]) == 32
        for score, (a, b, c) in zip(r["gains"], r["specialists"], strict=True):
            assert all(0 <= v <= 1 for v in (a, b, c))
            assert (
                abs(score - (-c if m == "convergence" else (a - b) * (1 - c))) < 0.002
            )
        order = sorted(range(32), key=lambda j: -r["gains"][j])
        assert all(r["passes"][j] == 2 + (k < 16) for k, j in enumerate(order))
    for i in OFFSETS:
        assert (
            table[i, "specialist6"]["specialists"]
            == table[i, "convergence"]["specialists"]
        )


def show(root):
    t = load(root)
    audit(t)
    print("| Policy | PyX /128 | MBPP /128 | Total /256 | Mean batch s | Correct/min |")
    print("|:---|---:|---:|---:|---:|---:|")
    for m in MODES:
        runs = [t[i, m] for i in OFFSETS]
        total, sec, rate = totals(runs)
        pyx = totals(runs[:4])[0]
        print(f"| {m} | {pyx} | {total - pyx} | {total} | {sec / 8:.2f} | {rate:.1f} |")
    print()
    print("| Retrained specialists vs | Gained | Lost | Paired p |")
    print("|:---|---:|---:|---:|")
    for m in MODES[:-1]:
        w, l, p = comparison(t, "specialist6", m)
        print(f"| {m} | {w} | {l} | {p:.4g} |")
    print()
    dist = quota_distribution(t)
    avg = sum(k * v for k, v in dist.items()) / sum(dist.values())
    print(
        f"With the recorded six-bit fixed outputs, uniform allocation averages {avg:g}/256. The best hindsight allocation reaches {max(dist)}/256."
    )
    print()
    print(
        "| Ranking | Replay /256 | Fixes selected | Regressions selected | Random matches or beats |"
    )
    print("|:---|---:|---:|---:|---:|")
    for m in ("transfer", "convergence", "specialist6"):
        n = replay(t, m)
        changes = [
            (b - a, p)
            for i in OFFSETS
            for a, b, p in zip(
                t[i, 2]["outcomes"], t[i, 3]["outcomes"], t[i, m]["passes"], strict=True
            )
        ]
        frac = [
            f"{changes.count((x, 3))}/{sum(v == x for v, _ in changes)}"
            for x in (1, -1)
        ]
        prob = sum(v for k, v in dist.items() if k >= n) / sum(dist.values())
        print(f"| {m} | {n} | {frac[0]} | {frac[1]} | {prob:.2%} |")


if __name__ == "__main__":
    show(Path(sys.argv[1]))
