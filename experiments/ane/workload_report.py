"""Validate and summarize fixed-fixture runs without exporting completions."""

import json
import sys
from pathlib import Path

from repairs import score


def load(directory, context, width, arm):
    data = json.loads((directory / f"jobs-{context}-{width}-{arm}3.json").read_text())
    assert data["waves"] == 3 and data["context"] == context and data["c"] == 2 * width
    assert data["calls"] == (0 if arm == "plain" else 2 * data["rounds"])
    assert (data["worker_s"] > 0) == (arm == "ane") == (data["seed_s"] > 0)
    assert data["accepted"] <= data["proposed"]
    assert abs(data["admission"] + data["decode"] - data["seconds"]) < 0.01
    lines = [
        tuple(bytes.fromhex(s).partition(b"\n")[0].strip() for s in pair[1:])
        for pair in data["outputs"]
    ]
    result = score(data)
    result["arm"] = arm
    result["tasks_min_with_prefix"] = (
        60
        * result["passed"]
        / (result["seconds"] + result["build"] + result["restore"])
    )
    return result, lines


def compare(directory, context, width, arms):
    reference = None
    for arm in arms:
        result, lines = load(directory, context, width, arm)
        if reference is None:
            reference = lines
        result["reference"] = arms[0]
        result["different_line_pairs"] = sum(
            a != b for a, b in zip(reference, lines, strict=True)
        )
        yield result


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rows = [
        row
        for w in (4, 8, 16)
        for row in compare(d, 8192, w, ("plain", "metal", "ane"))
    ]
    rows.extend(compare(d, 16384, 4, ("metal", "ane")))
    print(json.dumps(rows, indent=2))
