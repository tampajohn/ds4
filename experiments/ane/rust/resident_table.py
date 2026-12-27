"""Replay a sequence of resident trials without Core AI, MLX or the model."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_table import dominates, validate

NAMES = {
    "b": "gpu",
    "u": "gpu_merge",
    "g": "gpu_fused",
    "a": "front",
    "h": "early",
    "c": "cached",
    "f": "cached_front",
    "w": "gpu_full",
    "x": "cache_full",
    "s": "stagger",
    "m": "gpu_stagger",
}


def reference(sequence, mode):
    other = {"g": "u", "c": "h", "f": "a"}.get(mode, mode)
    return sequence.index(other if other in sequence else mode)


def check(records, sequence, c):
    assert len(records) == len(sequence)
    for i, (mode, r) in enumerate(zip(sequence, records, strict=True)):
        assert "outputs" not in r and r["resident"] and r["c"] == c
        assert r["arm"] == NAMES[mode]
        assert r["fused"] == (mode in "gahcfsmwx") and r["merged"] == (mode != "b")
        assert r["front_rows"] == r["ple_rows"]
        assert (
            r["shared_rows"]
            == r["tail_rows"]
            == r["early_rows"]
            == (6 * c * 128 if mode in "hc" else 0)
        )
        assert all(r[k] == v for k, v in validate(r).items())
        assert r["passed"] == sum(r["passed_by_wave"]) <= r["opened"] <= 3 * c
        assert r["tok_s"] == r["tokens"] / r["seconds"]
        assert r["tasks_min"] == 60 * r["passed"] / r["seconds"]
        assert r["mean_gap"] == sum(t[3] - t[2] for t in r["turns"]) / (
            r["tokens"] - len(r["turns"])
        )
        assert r["reference_index"] == reference(sequence, mode)
        assert bool(r.get("stagger")) == (mode in "sm")
        assert bool(r.get("full_admission")) == (mode in "wx")
        if mode in "cfsx":
            assert 0 < r["cache_misses"] <= r["projected"] <= r["front_rows"]
            assert r["projected"] % 128 == 0
        if r["reference_index"] == i:
            assert r["same_text"] and r["same_scores"]


def ticket_p95(r):
    waits = sorted(t[2] - t[0] for t in r["turns"][::2])
    return waits[math.ceil(0.95 * len(waits)) - 1]


def display(d, seq, counts):
    comparisons = []
    print(
        "| C | Trial | Arm | Tok/s | Correct/min | Tool p95 s | Ticket p95 s | Gap ms | Passed | Changed top 1 | Median relative L2 |"
    )
    print("|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in counts:
        rows = json.loads((d / f"resident-{seq}-{c}" / "summary.json").read_text())
        check(rows, seq, c)
        for i, r in enumerate(rows, 1):
            print(
                f"| {c} | {i} | {r['arm']} | {r['tok_s']:.2f} | {r['tasks_min']:.1f} | {r['p95_return']:.3f} | {ticket_p95(r):.3f} | {1000 * r['mean_gap']:.1f} | {r['passed']}/{3 * c} | {r['changed_top1']} | {r['median_l2']:.2%} |"
            )
        if len(seq) % 2 == 0 and seq == seq[::-1]:
            half = len(seq) // 2
            for ref in ("g", "b", "m", "w"):
                if ref not in seq:
                    continue
                for candidate in ("a", "h", "c", "f", "s", "x"):
                    if candidate not in seq:
                        continue
                    wins = sum(
                        dominates(
                            block[seq[:half].index(candidate)],
                            block[seq[:half].index(ref)],
                        )
                        for block in [rows[:half], rows[: half - 1 : -1]]
                    )
                    comparisons.append(
                        f"| {c} | {NAMES[candidate]} vs {NAMES[ref]} | {wins}/2 |"
                    )
    if comparisons:
        print("\n| C | Comparison | Wins on all four metrics |")
        print("|---:|:---|---:|")
        print(*comparisons, sep="\n")


if __name__ == "__main__":
    display(Path(sys.argv[1]), sys.argv[2], list(map(int, sys.argv[3:])))
