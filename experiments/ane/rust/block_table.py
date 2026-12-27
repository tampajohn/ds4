"""Verify coverage, timing and scheduling before reporting the block split."""

import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ple_report import validate

NAMES = {"gpu": "GPU", "front": "Front INT4", "pair": "Both INT4", "half": "Both FP16"}


def check(r):
    c, arm = r["c"], r["arm"]
    assert "outputs" not in r and arm in NAMES
    # The shared live harness uses the old PLE slots for stage accounting.
    # In this binary they count block-zero rows. PLE stays entirely on Metal.
    for key, value in validate(r).items():
        assert r[key] == value
    n = 0 if arm == "gpu" else c * 6 * 128
    t = n if arm in ("half", "pair") else 0
    assert r["front_rows"] == r["ple_rows"] == n
    assert r["tail_rows"] == r["shared_rows"] == t
    assert 0 <= r["tail_core_s"] <= r["tail_s"] <= r["admission"]
    assert (r["tail_core_s"] > 0) == (t > 0)
    assert (r["upload_s"] > 0) == (n > 0)
    assert r["gather_s"] + r["core_s"] <= r["ple_s"] + 1e-5
    assert r["tok_s"] == r["tokens"] / r["seconds"]
    assert r["tasks_min"] == 60 * r["passed"] / r["seconds"]
    assert 0 <= r["changed_stripped"] <= r["changed_outputs"] <= 3 * c
    assert 0 <= r["changed_top1"] <= 6 * c
    assert r["passed"] == sum(r["passed_by_wave"]) <= r["opened"] <= 3 * c
    assert math.isfinite(r["max_l2"]) and 0 <= r["median_l2"] <= r["max_l2"]


def matched(m):
    assert m["c"] == 16 and m["ple_rows"] == 11264 and len(m["pairs"]) == 22
    for i, x in enumerate(m["pairs"]):
        assert x["block"] == i // 2 and x["worker"] == (i // 2 + i % 2) % 2
        assert 0 <= x["overlap"] <= x["decode"] <= x["seconds"]
        assert 0 <= x["changed"] <= 8
    samples = m["pairs"][2:]
    g, h = ([x["seconds"] for x in samples if x["worker"] == w] for w in (0, 1))
    delta = [b / a - 1 for a, b in zip(g, h, strict=True)]
    return (
        median(g),
        median(h),
        median(delta),
        sum(v < 0 for v in delta),
        sum(x["changed"] for x in samples),
    )


def tables(rows, matches, probes):
    cases = {(r["c"], r["arm"]): r for r in rows}
    assert len(cases) == len(rows) == 8
    print(
        "| C | Placement | Tokens/s | vs GPU | Passed | Tool p95 (s) | Mean gap (ms) | Score error | Top-1 changes |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|")
    for c in (8, 16, 32):
        for arm in NAMES if c == 8 else ("gpu", "pair"):
            r = cases[c, arm]
            check(r)
            delta = r["tok_s"] / cases[c, "gpu"]["tok_s"] - 1
            print(
                f"| {c} | {NAMES[arm]} | {r['tok_s']:.2f} | {delta:+.1%} | {r['passed']}/{3 * c} | {r['p95_return']:.3f} | {1000 * r['mean_gap']:.1f} | {r['median_l2']:.2%} | {r['changed_top1']}/{6 * c} |"
            )
    print()
    print(
        "| C | Placement | Front rows | Tail rows | Front (ms) | Overlap | Front wait (ms) | Fence (ms) | Tail (ms) | Upload (ms) |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (c, arm), r in cases.items():
        if arm == "gpu":
            continue
        print(
            f"| {c} | {NAMES[arm]} | {r['front_rows']:,} | {r['tail_rows']:,} | {1000 * r['ple_s']:.1f} | {r['concurrent_s'] / r['ple_s']:.1%} | {1000 * r['wait_s']:.1f} | {1000 * r['fence_s']:.1f} | {1000 * r['tail_s']:.1f} | {1000 * r['upload_s']:.1f} |"
        )
    print()
    print(
        "| Matched C=16 | GPU (ms) | Hybrid (ms) | Paired time change | Hybrid wins | First-token changes |"
    )
    print("|:---|---:|---:|---:|---:|---:|")
    for arm in ("front", "pair"):
        g, h, d, w, n = matched(matches[arm])
        print(
            f"| {NAMES[arm]} | {g * 1000:.1f} | {h * 1000:.1f} | {d:+.1%} | {w}/10 | {n}/80 |"
        )
    print()
    print(
        "| Probe | Idle ANE W | Front ANE W | Tail ANE W | QKV error | Gate error | Residual error | Shared expert error |"
    )
    print("|:---|---:|---:|---:|---:|---:|---:|---:|")
    for kind in ("pair", "half"):
        p = probes[kind]
        assert p["kind"] == kind and len(p["errors"]) == 9
        assert all(0 <= v < 0.3 for v in p["errors"].values())
        assert min(p[key]["samples"] for key in ("idle", "front", "tail")) >= 8
        e = p["errors"]
        print(
            f"| {NAMES[kind]} | {p['idle']['ane_w']:.3f} | {p['front']['ane_w']:.3f} | {p['tail']['ane_w']:.3f} | {e['qkv']:.3%} | {e['gate']:.3%} | {e['residual']:.3%} | {e['shared']:.3%} |"
        )


def load(d):
    def read(name):
        return json.loads((d / (name + ".json")).read_text())

    return (
        read("summary"),
        {k: read("match-" + k) for k in ("front", "pair")},
        {k: read("probe-" + k) for k in ("pair", "half")},
    )


if __name__ == "__main__":
    tables(*load(Path(sys.argv[1])))
