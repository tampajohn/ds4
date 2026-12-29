"""Offline audit of matched batches, routing decisions and useful throughput."""

import json
import sys
from pathlib import Path
from statistics import median

if __package__:
    from .budget import route, threshold
else:
    from budget import route, threshold

MODES = ("stock6", 3, "specialist6", "adaptive")
QUEUED = ("stock6", 3, "adaptive")
GUARD = ("stock6", "adaptive")
OFFSETS = range(0, 256, 32)


def audit(rows, modes=MODES):
    table = {(r["loaded"], r["offset"], r["mode"]): r for r in rows}
    assert len(rows) == len(table) == 16 * len(modes)
    assert len({r["task_hash"] for r in rows}) == 8
    for busy in (False, True):
        for offset in OFFSETS:
            for m in modes:
                r = table[busy, offset, m]
                assert r["task_hash"] == table[False, offset, "stock6"]["task_hash"]
                assert r.get("queued", False) == (
                    modes in (QUEUED, GUARD) and m != "stock6"
                )
                assert r["dense_bits"] == 6 and r["eos"] == 200006
                assert 0 < r["decode_s"] <= r["wall"] and 32 <= r["tokens"] <= 2048
                assert len(r["outcomes"]) == 32 and sum(r["outcomes"]) == r["correct"]
                expected = [3] * 32
                if m == "specialist6":
                    assert len(r["gains"]) == 32
                    for i in sorted(range(32), key=lambda i: -r["gains"][i])[16:]:
                        expected[i] = 2
                if m == "adaptive":
                    assert r["idle_ms"] > 0
                    assert r["cutoff"] == threshold(
                        r["sample_ms"] / r["idle_ms"], strict=modes in (QUEUED, GUARD)
                    )
                    assert r.get("guard", False) == (modes == GUARD)
                    expected = route(r["specialists"], r["cutoff"], modes == GUARD)
                assert len(expected) == 32 and r["passes"] == expected
    return table


def summarize(rows, stock):
    pairs = [
        (x, y)
        for r, b in zip(rows, stock, strict=True)
        for x, y in zip(r["outcomes"], b["outcomes"], strict=True)
    ]
    correct = sum(r["correct"] for r in rows)
    wall = sum(r["wall"] for r in rows)
    rate = 60 * correct / wall
    reference = 60 * sum(b["correct"] for b in stock) / sum(b["wall"] for b in stock)
    return (
        correct,
        sum(x and not y for x, y in pairs),
        sum(y and not x for x, y in pairs),
        sum(r["passes"].count(2) for r in rows),
        round(wall, 2),
        round(rate, 2),
        round(100 * (rate / reference - 1), 2),
        sum(r["wall"] < b["wall"] for r, b in zip(rows, stock, strict=True)),
    )


def show(table, modes=MODES):
    for busy in (False, True):
        stock = [table[busy, i, "stock6"] for i in OFFSETS]
        for m in modes:
            rows = [table[busy, i, m] for i in OFFSETS]
            print(busy, m, *summarize(rows, stock))
            if m == "adaptive":
                omitted = [
                    summarize(rows[:i] + rows[i + 1 :], stock[:i] + stock[i + 1 :])[6]
                    for i in range(len(rows))
                ]
                print("Leave-one-batch-out range (%)", min(omitted), max(omitted))
                print(
                    "median slowdown",
                    round(median(r["sample_ms"] / r["idle_ms"] for r in rows), 3),
                    "cutoffs",
                    [round(r["cutoff"], 4) for r in rows],
                )


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        modes = (
            GUARD
            if Path(filename).name == "guard.jsonl"
            else QUEUED
            if Path(filename).name == "queued.jsonl"
            else MODES
        )
        show(
            audit(
                list(map(json.loads, Path(filename).read_text().splitlines())), modes
            ),
            modes,
        )
