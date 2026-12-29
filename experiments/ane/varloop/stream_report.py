"""Replay the paired continuous and static experiments without model weights."""

import json
import sys
from pathlib import Path
from statistics import mean

MODES = ("stock", "fixed", "token")
PILOT = ("stock", "ane", "dynamic", "gpu", "cpu")


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def audit(rows):
    table = {(r["offset"], r["mode"]): r for r in rows}
    assert len(rows) == len(table) == 48
    assert len({r["task_hash"] for r in rows}) == 16
    for offset in range(0, 1024, 64):
        for m in MODES:
            r = table[offset, m]
            assert r["c"] == (16 if offset // 64 % 2 else 8)
            assert r["task_hash"] == table[offset, "stock"]["task_hash"]
            assert len(r["scores"]) == len(r["outcomes"]) == len(r["lengths"]) == 64
            assert all(1 <= n <= 64 for n in r["lengths"])
            assert r["wall"] > 0 and r["correct"] == sum(r["outcomes"])
            assert all(0 <= p <= 1 for p in r["scores"])
            assert r["refills"] > 0
            if m == "stock":
                assert r["calls"] == 0 and not any(r["scores"])
            else:
                assert r["calls"] > 0
            if m != "token":
                assert not r["events"]
            deep = [
                n - 1 if p < 0.9 else 0
                for n, p in zip(r["lengths"], r["scores"], strict=True)
            ]
            seen = set()
            for i, j, p in r["events"]:
                assert i not in seen and 0.825 <= p <= 1 and r["scores"][i] < 0.9
                assert 2 <= j < r["lengths"][i]
                seen.add(i)
                deep[i] = j - 1
            assert all(0 <= d <= a <= r["c"] for a, d in r["occupancy"])
            assert sum(a for a, _ in r["occupancy"]) == sum(r["lengths"]) - 64
            assert sum(d for _, d in r["occupancy"]) == sum(deep)
            if m == "token":
                assert r["scores"] == table[offset, "fixed"]["scores"]
    return table


def show(rows, base):
    def rate(group):
        return 60 * sum(r["correct"] for r in group) / sum(r["wall"] for r in group)

    ordered = sorted(rows, key=lambda r: r["task_hash"])
    reference = sorted(base, key=lambda r: r["task_hash"])
    comparisons = []
    for r, b in zip(ordered, reference, strict=True):
        assert r["task_hash"] == b["task_hash"]
        comparisons.extend(zip(r["outcomes"], b["outcomes"], strict=True))
    print(
        rows[0]["mode"],
        sum(a for a, b in comparisons),
        sum(a and not b for a, b in comparisons),
        sum(b and not a for a, b in comparisons),
        round(sum(r["wall"] for r in rows), 2),
        round(rate(rows), 2),
        round((rate(rows) / rate(base) - 1) * 100, 2),
        sum(r["wall"] < b["wall"] for r, b in zip(ordered, reference, strict=True)),
        sum(len(r.get("events", [])) for r in rows),
        sum(sum(p >= 0.9 for p in r.get("scores", [])) for r in rows),
    )


def report(folder):
    pilot = read(folder / "pilot.jsonl")
    assert len(pilot) == 60
    for c in (8, 16):
        for busy in (False, True):
            print("pilot", c, busy)
            runs = {
                m: [
                    r
                    for r in pilot
                    if r["c"] == c and r["busy"] == busy and r["mode"] == m
                ]
                for m in PILOT
            }
            for rs in runs.values():
                assert len(rs) == 32 // c
                for r in rs:
                    assert sum(r["outcomes"]) == r["correct"]
                    if r["mode"] != "stock":
                        assert r["cutoff"] == (0.825 if r["ratio"] >= 1.75 else 0.9)
                        assert r["passes"] == [
                            2 if p >= r["cutoff"] else 3 for p in r["gains"]
                        ]
                show(rs, runs["stock"])
    latent = json.loads((folder / "latent.json").read_text())
    print("copy", latent["copy_mse"])
    for w in [0, 1]:
        print(
            "aux",
            w,
            [
                mean(r[k] for r in latent["runs"] if r["weight"] == w)
                for k in ("mse", "loss", "wins", "losses")
            ],
        )
    rows = read(folder / "stream.jsonl")
    audit(rows)
    for c in (8, 16, None):
        print("continuous", c)
        runs = {
            m: [r for r in rows if r["mode"] == m and (c is None or r["c"] == c)]
            for m in MODES
        }
        for rs in runs.values():
            show(rs, runs["stock"])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
