"""Compare greedy outputs only to the length shared with the Metal control."""

import json
import sys
from pathlib import Path

d = Path(sys.argv[1])


def read(name):
    return json.loads((d / (name + ".json")).read_text())


runs = {}
for w in (4, 8, 16):
    stem = f"body-{w}-"
    ref = read(stem + "metal-none")["outputs"]
    names = [stem + k for k in ("metal-none", "ane-none", "ane-corrected")]
    if w == 4:
        names += [
            "p-" + k for k in ("none", "qkv", "out", "eh", "all", "ehdiag", "corrected")
        ]
    for name in names:
        r = read(name)
        out = r.pop("outputs")
        assert len(ref) == len(out) == 2 * w
        assert r["tokens"] == r["accepted"] + r["proposed"] and r["proposed"] == 48 * w
        assert all(x[: len(y)] == y[: len(x)] for x, y in zip(out, ref))
        r["common_tokens"] = sum(min(len(x), len(y)) for x, y in zip(out, ref))
        runs[name] = r
print(
    json.dumps(
        {
            "runs": runs,
            "power_w": [
                json.loads(line)
                for line in (d / "body-power.jsonl").read_text().splitlines()
            ],
        },
        indent=2,
    )
)
