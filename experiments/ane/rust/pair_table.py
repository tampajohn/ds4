"""Check live trial coverage and compare each schedule against both GPU baselines."""

import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ple_report import validate

FIELDS = ("tok_s", "tasks_min", "p95_return", "mean_gap")


def audit(r):
    assert "outputs" not in r
    assert r["c"] in (8, 16, 32)
    for k, v in validate(r).items():
        assert r[k] == v
    assert bool(r.get("merged")) == (r["arm"] in ("gpu_merge", "early"))
    assert r.get("early_rows", 0) == (r["ple_rows"] if r["arm"] == "early" else 0)
    assert r["front_rows"] == r["tail_rows"] == r["shared_rows"] == r["ple_rows"]
    assert r["passed"] == sum(r["passed_by_wave"]) <= r["opened"] <= 3 * r["c"]
    assert r["tok_s"] == r["tokens"] / r["seconds"]
    assert r["tasks_min"] == 60 * r["passed"] / r["seconds"]
    assert r["mean_gap"] == sum(t[3] - t[2] for t in r["turns"]) / (
        r["tokens"] - len(r["turns"])
    )
    if r.get("merged"):
        assert sum(r["sizes"]) == r["ticks"]


def dominates(trial, ref):
    return (
        trial["passed"] >= ref["passed"]
        and all(trial[k] > ref[k] for k in FIELDS[:2])
        and all(trial[k] < ref[k] for k in FIELDS[2:])
    )


def load(root, name, c):
    runs = []
    arms = {"gpu", "whole"} if name == "paired" else {"gpu", "gpu_merge", "early"}
    for i in range(2):
        rows = json.loads((root / f"{name}-{c}-{i}" / "summary.json").read_text())
        assert len(rows) == len(arms) and {r["arm"] for r in rows} == arms
        for r in rows:
            assert r["c"] == c
            audit(r)
        runs.append({r["arm"]: r for r in rows})
    assert list(runs[0]) == list(reversed(runs[1]))
    return runs


def table(root, name, counts):
    print(
        "| C | Pass | Schedule | Tok/s | Correct/min | Tool p95 s | Mean gap ms | Passed | Decode s | Admission s |"
    )
    print("|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|")
    comparisons = []
    for c in counts:
        runs = load(root, name, c)
        for i, run in enumerate(runs, 1):
            for arm, r in run.items():
                print(
                    f"| {c} | {i} | {arm} | {r['tok_s']:.2f} | {r['tasks_min']:.1f} | {r['p95_return']:.3f} | {1000 * r['mean_gap']:.1f} | {r['passed']}/{3 * c} | {r['decode']:.2f} | {r['admission']:.2f} |"
                )
        trial = "whole" if name == "paired" else "early"
        for ref in sorted(set(runs[0]) - {trial}):
            wins = sum(dominates(run[trial], run[ref]) for run in runs)
            changes = [
                median(run[trial][k] / run[ref][k] - 1 for run in runs) for k in FIELDS
            ]
            comparisons.append(
                f"| {c} | {trial} vs {ref} | {wins}/{len(runs)} | "
                + " | ".join(f"{v:+.1%}" for v in changes)
                + " |"
            )
    print(
        "\n| C | Comparison | Wins on all metrics | Tok/s | Correct/min | Tool p95 | Mean gap |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|")
    print(*comparisons, sep="\n")


if __name__ == "__main__":
    table(Path(sys.argv[1]), sys.argv[2], list(map(int, sys.argv[3:])))
