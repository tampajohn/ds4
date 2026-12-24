"""Check the integrated trials and export only aggregates."""

import json
import sys
from pathlib import Path

from repairs import score

ARMS = ("plainFlow", "metalFlow", "aneFlow", "aneDynamic")


BULK = ("plainBulk", "aneBulk", "aneRolling")


def check(r):
    c = r["c"]
    assert r["waves"] == 3 and r["context"] == 8192 and c in (8, 16, 32)
    assert r["arm"] in ARMS + BULK
    if r["arm"] in BULK:
        assert c == 32 and r["packs4"] == 0 and r["packs8"] == 24
    assert len(r["lanes"]) == 2
    for lane in r["lanes"]:
        ms = lane["ms"]
        assert len(ms) == 6 and min(ms) > 0
        expected = sum(2 << i for i, x in enumerate(ms[:-1]) if x >= 50)
        assert (
            lane["mask"]
            == {
                "plainFlow": 0,
                "metalFlow": 0,
                "aneFlow": 63,
                "aneDynamic": expected,
                "aneBulk": expected,
                "aneRolling": expected,
                "plainBulk": 0,
            }[r["arm"]]
        )
        assert 0 < lane["gap"] < r["seconds"] and 0 < lane["return"] < r["seconds"]
    armed = any(l["mask"] for l in r["lanes"])
    assert 0 <= r.get("deferred", 0) <= r["calls"]
    if r["arm"] != "aneRolling":
        assert not r.get("deferred")
    assert (r["worker_s"] > 0) == (r["seed_s"] > 0) == armed
    assert 0 <= r["overlap_s"] <= r["worker_s"] + 1e-5
    assert (r["calls"] > 0) == (armed or r["arm"] == "metalFlow")
    assert 0 <= r["accepted"] <= r["proposed"] <= c * r["rounds"]
    assert r["tokens"] == c * r["rounds"] + r["accepted"]
    assert r["calls"] <= 2 * r["rounds"]
    if r["arm"] in ("metalFlow", "aneFlow"):
        assert r["calls"] == 2 * r["rounds"]
    assert r["worker_turns"] == sum(l["mask"].bit_count() for l in r["lanes"])
    assert r["max_gap"] == max(l["gap"] for l in r["lanes"])
    assert r["max_return"] == max(l["return"] for l in r["lanes"])
    assert r["packs4"] * 4 + r["packs8"] * 8 == 6 * c
    assert 0 < r["interleaved"] <= r["packs4"] + r["packs8"]
    assert r["keep"] == c // 2 - 2 and r["prefetch"] == 1
    assert r["reads"] == 12 and r["ahead"] == 6 and r["bytes"] > 0
    assert 0 <= r["hidden"] <= r["io"]
    assert min(r["spill"], r["wait"], r["io"], r["load"]) > 0
    total = sum(r[k] for k in ("admission", "decode", "spill", "wait", "load", "idle"))
    assert -0.00001 <= r["seconds"] - total < 0.1
    assert r["opened"] == r["passed"] == 3 * c and r["passed_by_wave"] == [c] * 3


def trial(d, w, arm, ref):
    r = json.loads((d / f"jobs-8192-{w}-{arm}.json").read_text())
    lines = [
        tuple(bytes.fromhex(x).partition(b"\n")[0].strip() for x in pair[1:])
        for pair in r["outputs"]
    ]
    if not ref:
        ref.extend(lines)
    r["different_lines"] = sum(x != y for x, y in zip(lines, ref, strict=True))
    r["arm"] = arm
    score(r)
    r["worker_turns"] = sum(l["mask"].bit_count() for l in r["lanes"])
    r["max_gap"] = max(l["gap"] for l in r["lanes"])
    r["max_return"] = max(l["return"] for l in r["lanes"])
    r["with_prefix"] = 60 * r["passed"] / (r["seconds"] + r["build"] + r["restore"])
    assert r["c"] == 2 * w
    check(r)
    return r


def sweep(d):
    for w in (4, 8, 16):
        ref = []
        for arm in ARMS + BULK if w == 16 else ARMS:
            yield trial(d, w, arm, ref)


if __name__ == "__main__":
    print(json.dumps(list(sweep(Path(sys.argv[1]))), indent=2))
