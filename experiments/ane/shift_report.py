"""Check the same draft computation across placements and discard raw outputs."""

import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
runs = []
for w, case in [
    (4, "gpu gpuskip metalgpu"),
    (8, "standard cpu gpu map mapcpu mapgpu metalgpu gpuskip gpu2"),
    (16, "standard cpu gpu gpuskip metalgpu gpu3 ramgpu gpu4"),
]:
    base = None
    banks = []
    for tag in case.split():
        path = d / f"shift-{w}-{tag}"
        r = json.loads(path.with_suffix(".json").read_text())
        ids = r.pop("outputs")
        if base is None:
            base = ids
        assert len(ids) == r["c"] == w * 2
        assert r["cycles"] == 24 and r["calls"] == 48 and r["proposed"] == 48 * w
        assert r["tokens"] == r["proposed"] + r["accepted"]
        assert r["reduce"] == (2 if "gpu" in tag else int("cpu" in tag))
        assert r["mapped"] == int("map" in tag)
        assert r.get("ram", 0) == int("ram" in tag)
        if "metal" in tag:
            assert r["mode"] == "metal" and all(
                a[: len(b)] == b[: len(a)] for a, b in zip(ids, base)
            )
        else:
            assert r["project"] == "pipeline" and ids == base
        for line in path.with_suffix(".log").read_text().splitlines():
            if line.startswith("worker_stats "):
                r["stages"] = s = json.loads(line.split(" ", 1)[1])
                assert s["calls"] == 48 and s["skip"] == int("skip" in tag)
                banks.append(s["active_banks"])
        if "skip" in tag:
            assert "stages" in r
        r["arm"] = tag
        runs.append(r)
    # Baseline timings may predate the optional stage counters.
    assert banks and len(set(banks)) == 1
print(json.dumps(runs, indent=2))
