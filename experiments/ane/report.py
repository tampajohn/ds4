"""Summarize the fixed experiment matrix without publishing token IDs."""

import json
import sys
from pathlib import Path

d = Path(sys.argv[1])


def read(name):
    return json.loads((d / (name + ".json")).read_text())


def lines(name):
    return [json.loads(s) for s in (d / name).read_text().splitlines()]


bench = {}
for w in (4, 8, 16):
    for g in (2, 1):
        if w == 4 and g == 1:
            continue
        names = (
            [f"{m}-unsplit-{w}" for m in ("plain", "auto", "profile", "ane")]
            if g == 1
            else [f"{m}-{w}-248320" for m in ("plain", "auto", "metal")]
            + [
                f"{m}-{w}-32768{s}"
                for s in ("", "-r1", "-r2")
                for m in ("metal", "ane")
            ]
        )
        base = read(names[0])["outputs"]
        for name in names:
            r = read(name)
            out = r.pop("outputs")
            assert len(out) == len(base) == w * g == r["c"]
            assert r["cycles"] == 24 and r["tokens"] == 24 * w * g + r["accepted"]
            assert all(len(b) == 26 and x[:26] == b for b, x in zip(base, out))
            if name.startswith("ane-") and g == 2:
                control = read(name.replace("ane-", "metal-"))["outputs"]
                r["pairs_matching_common_prefix"] = sum(
                    x[: len(y)] == y[: len(x)] for x, y in zip(out, control)
                )
            bench[name] = r
result = {
    "bench": bench,
    "cache": {m: read("cache-" + m) for m in ("default", "disabled")},
    "power_w": lines("power2.jsonl"),
    "probes": {p: lines(p + "/checked.log") for p in (".", "i8", "explicit")},
    "mixed": [x for c in (8, 16, 32) for x in lines(f"mixed-{c}.jsonl")],
}
assert len(result["mixed"]) == 9
print(json.dumps(result, indent=2))
