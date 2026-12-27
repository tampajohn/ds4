"""Replay the extended Metal schedule and the independent rejoin sweep."""

import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipe_table as base


def sweep(match):
    assert match["c"] == 16 and match["sweep"] == 1 and len(match["cycles"]) == 9
    arms = [[] for _ in range(4)]
    for i, c in enumerate(match["cycles"]):
        assert tuple(r["mode"] for r in c["runs"]) == base.ORDERS[i % 4]
        assert [x["mode"] for x in c["comparisons"]] == [0, 1, 2]
        for x in c["comparisons"]:
            assert x["state_equal"] and not x["scores"] and not x["top"]
        for r in c["runs"]:
            k = r["mode"]
            p = r["pipeline"]
            assert p["depth"] == max(k - 1, 0)
            base.verify(p, 3 if k else 1, 1, 1024)
            assert 0 < r["admission"] + r["decode"] <= r["seconds"] + 1e-7
            if i:
                arms[k].append(r)
    return arms


def tables(match, rows, comparison):
    assert not match.get("sweep")
    assert all(r["pipeline"]["depth"] == 2 for r in rows)
    for c in match["cycles"]:
        assert all(r["pipeline"]["depth"] == 2 for r in c["runs"])
        for x in c["comparisons"][1:]:
            assert x["state_equal"] and not x["scores"] and not x["top"]
    base.tables(match, rows)
    print()
    print(
        "| Matched split schedule | Median wait (ms) | Mean Metal overlap (ms) | Mean lookup overlap (ms) | Core AI covered by either |"
    )
    print("|:---|---:|---:|---:|---:|")
    for mode in (2, 3):
        ps = [r[mode]["pipeline"] for r in base.cycles(match)]
        wait = median(sum(p["wait"]) for p in ps)
        metal = mean(sum(p["overlap"]) for p in ps)
        lookup = mean(p["read_overlap"] for p in ps)
        core = mean(sum(p["core"]) for p in ps)
        print(
            f"| {base.LABELS[mode]} | {wait * 1000:.2f} | {metal * 1000:.2f} | {lookup * 1000:.2f} | {(metal + lookup) / core:.1%} |"
        )
    print()
    print(
        "| Rejoin sweep | Median cycle ms | Tail B covered by Metal | Paired time vs unsplit | Faster | Range |"
    )
    print("|:---|---:|---:|---:|---:|:---|")
    arms = sweep(comparison)
    ref = [r["seconds"] for r in arms[0]]
    print(f"| Unsplit hybrid | {median(ref) * 1000:.2f} | — | — | — | — |")
    for i, arm in enumerate(arms[1:], 1):
        trial = [r["seconds"] for r in arm]
        ratio = sum(r["pipeline"]["overlap"][1] for r in arm) / sum(
            r["pipeline"]["core"][1] for r in arm
        )
        print(
            f"| Before layer {i} | {median(trial) * 1000:.2f} | {ratio:.1%} | {base.compare(ref, trial)} |"
        )


def load(d):
    return *base.load(d), json.loads((d / "match-depth.json").read_text())


if __name__ == "__main__":
    tables(*load(Path(sys.argv[1])))
