"""Check serial and pipelined proposals against Metal and remove generated IDs."""

import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
results = []
for width in (4, 8, 16):
    records = {}
    for arm in ("metal", "pipeline", "serial", "head", "residual", "repeat", "control"):
        r = json.loads((d / f"async-{width}-{arm}.json").read_text())
        out = r.pop("outputs")
        records[arm] = out
        assert len(out) == 2 * width == r["c"] and r["calls"] == 48
        assert (
            r["tokens"] == r["accepted"] + r["proposed"] and r["proposed"] == 48 * width
        )
        base = records["metal"]
        assert all(a[: len(b)] == b[: len(a)] for a, b in zip(out, base))
        if arm == "serial":
            assert (
                r["serial"] == 1 and r["overlap_s"] == 0 and out == records["pipeline"]
            )
        if arm in ("pipeline", "residual", "repeat"):
            assert r["serial"] == 0 and 0 < r["overlap_s"] <= r["worker_s"]
        if arm == "repeat":
            assert out == records["residual"]
        r["arm"] = arm
        r["common_tokens"] = sum(min(len(a), len(b)) for a, b in zip(out, base))
        results.append(r)
print(
    json.dumps(
        {
            "runs": results,
            "residual_power_w": [
                json.loads(line)
                for line in (d / "async-power-residual.jsonl").read_text().splitlines()
            ],
            "power_w": [
                json.loads(line)
                for line in (d / "async-power.jsonl").read_text().splitlines()
            ],
        },
        indent=2,
    )
)
