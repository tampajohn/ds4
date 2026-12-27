"""Replay measured scheduling and summarize paired admissions without macOS."""

import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ple_report import validate


def tables(rows, match):
    assert len(rows) == 6
    pairs = {(r["c"], r["arm"]): r for r in rows}
    print(
        "| C | Path | Tokens/s | Repairs/min | Passed | Tool p95 (s) | Mean gap (ms) | Max gap (s) | Admission (s) | Decode (s) |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in (8, 16, 32):
        for arm, label in (("gpu", "GPU"), ("pair", "Hybrid")):
            r = pairs[c, arm]
            assert "outputs" not in r
            assert 0 <= r["changed_stripped"] <= r["changed_outputs"] <= 3 * c
            for k, v in validate(r).items():
                assert r[k] == v
            assert r["passed"] == sum(r["passed_by_wave"]) <= 3 * c
            assert r["tok_s"] == r["tokens"] / r["seconds"]
            assert r["tasks_min"] == 60 * r["passed"] / r["seconds"]
            assert r["mean_gap"] == sum(t[3] - t[2] for t in r["turns"]) / (
                r["tokens"] - 6 * c
            )
            assert 0 <= r["gather_s"] + r["core_s"] <= r["ple_s"] + 1e-6
            print(
                f"| {c} | {label} | {r['tok_s']:.2f} | {r['tasks_min']:.1f} | {r['passed']}/{3 * c} | {r['p95_return']:.3f} | {1000 * r['mean_gap']:.1f} | {r['max_gap']:.3f} | {r['admission']:.2f} | {r['decode']:.2f} |"
            )
    print()
    print(
        "| C | Rows replaced | Worker ms | Gather ms | Core AI ms | Overlap | Wait ms | Changed outputs | Changed lines | Top-1 changes | Median relative L2 |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in (8, 16, 32):
        r = pairs[c, "pair"]
        print(
            f"| {c} | {r['ple_rows']:,} | {1000 * r['ple_s']:.0f} | {1000 * r['gather_s']:.0f} | {1000 * r['core_s']:.0f} | {r['concurrent_s'] / r['ple_s']:.1%} | {1000 * r['wait_s']:.0f} | {r['changed_outputs']}/{3 * c} | {r['changed_lines']}/{3 * c} | {r['changed_top1']}/{6 * c} | {r['median_l2']:.2%} |"
        )
    samples = match["pairs"]
    assert match["c"] == 16 and len(samples) == 22 and match["ple_rows"] == 11264
    for i, x in enumerate(samples):
        assert x["block"] == i // 2 and x["worker"] == (i // 2 + i % 2) % 2
        assert 0 <= x["overlap"] <= x["decode"] < x["seconds"]
    gpu, hybrid = (
        [x["seconds"] for x in samples[2:] if x["worker"] == w] for w in (0, 1)
    )
    delta = [(h / g - 1) for h, g in zip(hybrid, gpu, strict=True)]
    print()
    print(
        f"After warmup the median matched cycle took {1000 * median(gpu):.1f} ms on GPU and {1000 * median(hybrid):.1f} ms with the hybrid. The hybrid finished first in {sum(x < 0 for x in delta)} of 10 pairs. Median paired time change was {median(delta):+.1%}, ranging from {min(delta):+.1%} to {max(delta):+.1%}. First-token choices differed on {sum(x['changed'] for x in samples[2:])} of 80 comparisons."
    )


if __name__ == "__main__":
    d = Path(sys.argv[1])
    tables(
        *(
            json.loads((d / name).read_text())
            for name in ("summary.json", "matched.json")
        )
    )
