"""Validate all paired trials and omit source token IDs."""

import json
import sys
from pathlib import Path
from statistics import median

d = Path(sys.argv[1])
metrics = {"gate": [], "seed": [], "restore": []}
for w in (4, 8, 16):
    ref = None
    for family, names in [
        ("gate", ["0", "0.5", "1", "1-rev", "0.5-rev", "0-rev"]),
        ("seed", ["cold", "metal", "ane"]),
    ]:
        repeats = {}
        for tag in names:
            file = d / f"{family}-{w}-{tag}.json"
            r = json.loads(file.read_text())
            out = r.pop("outputs")
            if ref is None:
                ref = out
            assert len(out) == r["c"] == 2 * w
            assert all(x[: len(y)] == y[: len(x)] for x, y in zip(out, ref)), file
            assert r["project"] == "pipeline" and r["reduce"] == 2
            assert (
                r["cycles"] == 24
                and r["calls"] == 48
                and r["tokens"] == 48 * w + r["accepted"]
            )
            if family == "gate":
                threshold = tag.split("-")[0]
                assert r["margin"] == float(threshold)
                cut = ["0", "0.5", "1"].index(threshold)
                assert sum(n for n, _ in r["bins"]) == 48 * w
                assert sum(n for n, _ in r["bins"][cut:]) == r["proposed"]
                assert sum(h for _, h in r["bins"]) == r["accepted"]
                if threshold in repeats:
                    assert repeats[threshold] == out
                repeats[threshold] = out
            else:
                assert r["proposed"] == 48 * w and r["margin"] == -1
                if tag == "cold":
                    assert ref == out
                if tag == "metal":
                    repeats["metal"] = out
                if tag == "ane":
                    assert repeats["metal"] == out
                    assert 0 < r["seed_overlap"] <= r["seed_work"]
                else:
                    assert r["seed_work"] == 0
            r["arm"] = tag
            r["shared_tokens"] = sum(min(len(x), len(y)) for x, y in zip(out, ref))
            metrics[family].append(r)
for strategy in ("restore", "ready"):
    rows = [json.loads(s) for s in (d / f"{strategy}.jsonl").read_text().splitlines()]
    assert len(rows) == 18
    for c in (8, 16, 32):
        subset = [r for r in rows if r["c"] == c]
        assert [r["mode"] for r in subset] == [
            "demand",
            "hit",
            "miss",
            "miss",
            "hit",
            "demand",
        ]
    for r in rows:
        assert r["matched"] == 32 and r["bytes"] == 282273888
        assert (r["wasted"] > 0) == (r["mode"] == "miss")
        r["strategy"] = strategy
        metrics["restore"].append(r)
    for mode in ("demand", "hit", "miss"):
        print(
            strategy,
            mode,
            [
                round(median(r[k] for r in rows if r["mode"] == mode) * 1000, 1)
                for k in ("wait_s", "load_s", "first_s", "max_gap_s")
            ],
            file=sys.stderr,
        )
print(json.dumps(metrics, indent=2))
