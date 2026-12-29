"""Offline audit of source balance, measured outcomes, and equal-budget policies."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

POLICIES = (2, 3, "shuffle", "sequence", "small", "scaled", "temporal")


def exact(wins, losses):
    n = wins + losses
    return min(
        1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    )


def audit(rows):
    assert len(rows) == 56
    table = {(r["offset"], r["mode"]): r for r in rows}
    assert len(table) == 56
    for start in range(0, 256, 32):
        for mode in POLICIES:
            r = table[start, mode]
            assert r["source"] == ("pyx" if start < 128 else "mbpp")
            assert len(r["passes"]) == len(r["outcomes"]) == 32
            assert r["correct"] == sum(r["outcomes"]) and all(
                type(x) is bool for x in r["outcomes"]
            )
            assert (
                0 < r["decode_s"] <= r["wall"]
                and 0 <= r["wait_s"] < r["wall"]
                and 32 <= r["tokens"] <= 2048
            )
            if isinstance(mode, int):
                assert r["passes"] == [mode] * 32
            else:
                assert r["passes"].count(2) == r["passes"].count(3) == 16
                if mode != "shuffle":
                    assert len(r["gains"]) == 32 and all(
                        math.isfinite(x) for x in r["gains"]
                    )
                    order = sorted(range(32), key=lambda i: -r["gains"][i])
                    assert all(
                        r["passes"][i] == 2 + (rank < 16)
                        for rank, i in enumerate(order)
                    )
    return table


def totals(rows):
    solved = sum(r["correct"] for r in rows)
    seconds = sum(r["wall"] for r in rows)
    return solved, seconds, 60 * solved / seconds


def comparison(table, m, other):
    x = [v for i in range(0, 256, 32) for v in table[i, m]["outcomes"]]
    y = [v for i in range(0, 256, 32) for v in table[i, other]["outcomes"]]
    win = sum(a and not b for a, b in zip(x, y, strict=True))
    loss = sum(b and not a for a, b in zip(x, y, strict=True))
    return win, loss, exact(win, loss)


def replay(table, mode):
    result = 0
    for i in range(0, 256, 32):
        choices = table[i, mode]["passes"]
        result += sum(table[i, p]["outcomes"][j] for j, p in enumerate(choices))
    return result


def quota_distribution(table):
    """Exact distribution under uniform, independent 16-of-32 selection."""
    dist = Counter({0: 1})
    for offset in range(0, 256, 32):
        a, b = (table[offset, m]["outcomes"] for m in (2, 3))
        gains = sum(y and not x for x, y in zip(a, b, strict=True))
        losses = sum(x and not y for x, y in zip(a, b, strict=True))
        ties = 32 - gains - losses
        batch = Counter()
        for w in range(min(gains, 16) + 1):
            for l in range(min(losses, 16 - w) + 1):
                k = 16 - w - l
                if k <= ties:
                    batch[sum(a) + w - l] += (
                        math.comb(gains, w) * math.comb(losses, l) * math.comb(ties, k)
                    )
        assert sum(batch.values()) == math.comb(32, 16)
        combined = Counter()
        for x, u in dist.items():
            for y, v in batch.items():
                combined[x + y] += u * v
        dist = combined
    return dist


def show(root):
    fit = json.loads((root / "fit.json").read_text())
    assert len(fit["training_labels"]) == 4096 and len(fit["validation_labels"]) == 256
    for key, n in [("small", 192), ("scaled", 4096), ("temporal", 4096)]:
        assert fit["models"][key]["n"] == n and fit["models"][key]["max_delta"] < 0.05
    rows = [json.loads(s) for s in (root / "live.jsonl").read_text().splitlines()]
    table = audit(rows)
    print(
        "| Policy | PyX /128 | MBPP /128 | Total /256 | Replay /256 | Mean batch s | Correct/min |"
    )
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for m in POLICIES:
        runs = [table[i, m] for i in range(0, 256, 32)]
        pyx = totals(runs[:4])[0]
        solved, seconds, rate = totals(runs)
        print(
            f"| {m} | {pyx} | {solved - pyx} | {solved} | {replay(table, m)} | {seconds / 8:.2f} | {rate:.1f} |"
        )
    print()
    print("| Pair | Gained | Lost | Paired p |")
    print("|:---|---:|---:|---:|")
    for m, other in [
        ("scaled", "small"),
        ("scaled", "sequence"),
        ("temporal", "scaled"),
        ("temporal", "shuffle"),
        ("scaled", "shuffle"),
        ("temporal", 3),
    ]:
        w, l, p = comparison(table, m, other)
        print(f"| {m} vs {other} | {w} | {l} | {p:.4f} |")
    print()
    print(
        f"Random ranking would solve {(replay(table, 2) + replay(table, 3)) / 2:g} on average when replaying the fixed outputs."
    )
    dist = quota_distribution(table)
    print(f"Best possible replay at the same quota is {max(dist)}/256.")
    for m in ("sequence", "small", "scaled", "temporal"):
        threshold = replay(table, m)
        chance = sum(v for x, v in dist.items() if x >= threshold) / sum(dist.values())
        print(
            f"* Random allocation matches or beats {m} on {100 * chance:.2f}% of possible replay allocations."
        )
    print()
    for mode in ("small", "scaled", "temporal"):
        v = fit["models"][mode]
        print(
            f"* {mode} selected epoch {v['epoch']}, validation cross-entropy {v['val_ce']:.4f}, maximum export difference {v['max_delta']:.5f} and {v['class_changes']} validation class changes."
        )


if __name__ == "__main__":
    show(Path(sys.argv[1]))
