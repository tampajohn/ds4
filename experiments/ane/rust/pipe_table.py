"""Validate snapshots, engine timing and live traces without model assets."""

import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ple_report import validate

ARMS = ("gpu", "whole", "split", "overlap")
LABELS = ("GPU", "Whole hybrid", "Split serial", "Split concurrent")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def verify(p, mode, packs, rows):
    if mode < 2:
        packs = rows = 0
    assert (p["packs"], p["rows"]) == (packs, rows)
    assert (
        len(p["gpu"]) == 4
        and len(p["core"]) == len(p["overlap"]) == len(p["wait"]) == 2
    )
    assert all(
        0 <= v <= p["seconds"] + 1e-8
        for k in ("gpu", "core", "overlap", "wait")
        for v in p[k]
    )
    assert (p["seconds"] > 0) == bool(packs)
    assert (
        sum(p["gpu"]) <= p["seconds"] + 1e-8 and sum(p["core"]) <= p["seconds"] + 1e-8
    )
    if packs:
        assert min(p["gpu"] + p["core"]) > 0
    if "depth" in p:
        assert p["depth"] in (0, 1, 2)
        assert 0 <= p["read_overlap"] <= p["gather"] + 1e-8 <= p["seconds"] + 2e-8
        assert p["read_overlap"] + p["overlap"][0] <= p["core"][0] + 1e-8
        if not p["depth"] or not packs:
            assert p["gather"] == 0
        if mode != 3:
            assert p["read_overlap"] == 0
    for j, v in enumerate(p["overlap"]):
        assert v <= min(p["gpu"][j + 1], p["core"][j]) + 1e-8
        if mode != 3:
            assert v == 0


def cycles(match):
    assert match["c"] in (16, 32) and len(match["cycles"]) == 9
    assert not match.get("sweep")
    width = match["c"] // 2
    for i, c in enumerate(match["cycles"]):
        assert tuple(x["mode"] for x in c["runs"]) == ORDERS[i % 4]
        for r in c["runs"]:
            assert 0 < r["admission"] + r["decode"] <= r["seconds"] + 1e-7
            if width == 16:
                assert r["pipeline"]["depth"] == 1
            verify(r["pipeline"], r["mode"], 1, width * 128)
        assert [x["mode"] for x in c["comparisons"]] == [0, 1, 2]
        for diff in c["comparisons"]:
            assert 0 <= diff["top"] <= diff["scores"] <= match["c"]
        assert c["comparisons"][2]["state_equal"] and not c["comparisons"][2]["scores"]
    return [sorted(c["runs"], key=lambda r: r["mode"]) for c in match["cycles"][1:]]


def live_row(r):
    assert r["c"] == 32 and "outputs" not in r
    for k, v in validate(r).items():
        assert r[k] == v
    arm = ARMS.index(r["arm"])
    assert r["front_rows"] == r["tail_rows"] == r["shared_rows"] == r["ple_rows"]
    assert r["mean_gap"] == sum(t[3] - t[2] for t in r["turns"]) / (
        r["tokens"] - len(r["turns"])
    )
    assert r["passed"] == sum(r["passed_by_wave"]) <= r["opened"] <= 96
    assert r["tok_s"] == r["tokens"] / r["seconds"]
    assert r["tasks_min"] == 60 * r["passed"] / r["seconds"]
    wide = len(r["packs"]) == 16
    if wide:
        assert r["pipeline"]["depth"] == 1
    first = 9 if wide else 2
    counts = r["packs"][first - 1 :]
    verify(
        r["pipeline"],
        arm,
        sum(counts),
        128 * sum(n * k for n, k in enumerate(counts, first)),
    )


def compare(ref, trial):
    changes = [y / x - 1 for x, y in zip(ref, trial, strict=True)]
    return f"{median(changes):+.2%} | {sum(x < 0 for x in changes)}/{len(changes)} | {min(changes):+.2%} to {max(changes):+.2%}"


def tables(match, rows):
    measured = cycles(match)
    times = [[c[i]["seconds"] for c in measured] for i in range(4)]
    split, overlap = ([c[i]["pipeline"] for c in measured] for i in (2, 3))
    print(
        f"| C={match['c']} interval | Control ms | Concurrent ms | Paired time change | Faster | Range |"
    )
    print("|:---|---:|---:|---:|---:|:---|")

    def row(name, a, b):
        print(
            f"| {name} | {1000 * median(a):.2f} | {1000 * median(b):.2f} | {compare(a, b)} |"
        )

    row(
        "Scan through experts vs split serial",
        [p["seconds"] for p in split],
        [p["seconds"] for p in overlap],
    )
    for i in (2, 1, 0):
        row("Cycle vs " + LABELS[i], times[i], times[3])
    print()
    print(
        f"| C={match['c']} overlap window | Metal ms | Core AI ms | Overlap ms | Core AI covered |"
    )
    print("|:---|---:|---:|---:|---:|")
    depth = overlap[0].get("depth", 0)
    second = "Tail B with experts A"
    if depth == 1:
        second += " and layer 1"
    elif depth:
        second += f" and layers 1–{depth}"
    for j, title in enumerate(("Tail A with scan B", second)):

        def avg(key, index):
            return 1000 * sum(p[key][index] for p in overlap) / len(overlap)

        core = avg("core", j)
        common = avg("overlap", j)
        print(
            f"| {title} | {avg('gpu', j + 1):.3f} | {core:.3f} | {common:.3f} | {common / core:.1%} |"
        )
    print()
    assert tuple(x["arm"] for x in rows) == ARMS
    print(
        "| C=32 schedule | Tokens/s | Correct/min | Repairs | Tool p95 (s) | Mean gap (ms) | Split packs | Overlap ms |"
    )
    print("|:---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in zip(LABELS, rows, strict=True):
        assert len(r["packs"]) == match["c"] // 2
        live_row(r)
        p = r["pipeline"]
        print(
            f"| {name} | {r['tok_s']:.2f} | {r['tasks_min']:.1f} | {r['passed']}/96 | {r['p95_return']:.3f} | {r['mean_gap'] * 1000:.1f} | {p['packs']} | {sum(p['overlap']) * 1000:.1f} |"
        )


def load(d):
    return json.loads((d / "match.json").read_text()), json.loads(
        (d / "summary.json").read_text()
    )


if __name__ == "__main__":
    tables(*load(Path(sys.argv[1])))
