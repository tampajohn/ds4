"""Audit live matched routing and substitution with the standard library."""

import json
import math
import random
import sys
from pathlib import Path
from statistics import mean, median

MODES = ("stock", "safety", "decision", "latent", "lift")


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


STRESS = ("stock", "random", "safety", "latent", "lift")


MIDPOINT = ("stock", "safety", "latent")


def audit(rows, stress=False, *, midpoint=False):
    modes = MIDPOINT if midpoint else STRESS if stress else MODES
    t = {(r["c"], r["offset"], r["mode"]): r for r in rows}
    assert len(rows) == len(t) == 36 * len(modes)
    assert len({r["task_hash"] for r in rows}) == 36
    for c in (8, 16):
        for start in range(0, 192, c):
            for m in modes:
                r = t[c, start, m]
                assert r["task_hash"] == t[c, start, "stock"]["task_hash"]
                assert len(r["outcomes"]) == c and sum(r["outcomes"]) == r["correct"]
                assert 0 < r["decode_s"] <= r["wall"] and c <= r["tokens"] <= 64 * c
                depths = [3] * c
                if m != "stock":
                    scores = r["scores"]
                    assert len(scores) == c and all(0 <= p <= 1 for p in scores)
                    assert 0 < r["engine_s"] < r["wall"]
                    order = sorted(range(c), key=lambda i: -scores[i])
                    if m == "random":
                        order = list(range(c))
                        random.Random(921 + c * 1000 + start).shuffle(order)
                    k = (
                        3 * c // 8
                        if midpoint
                        else c // 2
                        if stress and m != "random"
                        else c // 4
                    )
                    for i in order[:k]:
                        depths[i] = 2
                assert depths == r["passes"]
                if m == "lift":
                    assert r["scores"] == t[c, start, "latent"]["scores"]
    return t


def summary(t, c, m, base="stock"):
    rows = [
        t[c, i, m] for i in range(0, 192, c) if (c, i, m) in t and (c, i, base) in t
    ]
    ref = [t[c, r["offset"], base] for r in rows]

    def rate(group):
        return 60 * sum(r["correct"] for r in group) / sum(r["wall"] for r in group)

    pairs = [
        (x, y)
        for r, b in zip(rows, ref, strict=True)
        for x, y in zip(r["outcomes"], b["outcomes"], strict=True)
    ]
    return [
        sum(x for x, y in pairs),
        sum(x and not y for x, y in pairs),
        sum(y and not x for x, y in pairs),
        round(sum(r["wall"] for r in rows), 2),
        round(rate(rows), 2),
        round(100 * (rate(rows) / rate(ref) - 1), 2),
        sum(r["wall"] < b["wall"] for r, b in zip(rows, ref, strict=True)),
        round(median(r.get("engine_s", 0) for r in rows) * 1000, 3),
    ]


def probe(data):
    assert [r["index"] for r in data] == list(range(64))
    assert sum("replay" in r for r in data) == 8
    assert all(max(r.get("replay", [0])) < 1e-4 for r in data)
    for k in ("copy", "half", "predicted", "shuffled", "teacher_sketch"):
        vals = [r["kl"][k] for r in data]
        assert all(math.isfinite(v) and v >= -1e-5 for v in vals)
        print(
            k, mean(vals), median(vals), sum(r["kl"][k] < r["kl"]["copy"] for r in data)
        )
    for key in ("score", "predicted_rms"):
        ordered = sorted(data, key=lambda r: r[key], reverse=key == "score")
        print(
            key,
            [
                (
                    sum(
                        not r["labels"][0] and r["labels"][1]
                        for r in ordered[i : i + 16]
                    ),
                    mean(r["kl"]["copy"] for r in ordered[i : i + 16]),
                )
                for i in range(0, 64, 16)
            ],
        )


def report(folder):
    t = audit(read(folder / "live.jsonl"))
    for c in (8, 16):
        for m in MODES:
            print(c, m, *summary(t, c, m))
        for a, b in [("latent", "decision"), ("latent", "safety"), ("lift", "latent")]:
            print(c, a, "vs", b, *summary(t, c, a, b))
    follow = audit(read(folder / "stress.jsonl"), True)
    for (c, start, m), r in follow.items():
        assert r["task_hash"] == t[c, start, "stock"]["task_hash"]
    for c in (8, 16):
        for m in STRESS:
            print("stress", c, m, *summary(follow, c, m))
        print("stress", c, "lift vs latent", *summary(follow, c, "lift", "latent"))
    middle = audit(read(folder / "midpoint.jsonl"), midpoint=True)
    for key, r in middle.items():
        assert r["task_hash"] == t[key]["task_hash"]
        if key[2] == "stock":
            assert r["outcomes"] == t[key]["outcomes"] == follow[key]["outcomes"]
    for c in (8, 16):
        for m in MIDPOINT:
            print("midpoint", c, m, *summary(middle, c, m))
    probe(read(folder / "probe.jsonl"))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
