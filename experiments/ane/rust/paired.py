"""Run balanced live trials with separate local traces. Use from the DS4 root."""

import json
import random
import sys

import live


def schedule(arms):
    order = list(arms)
    random.Random(20261226).shuffle(order)
    return (order, order[::-1])


def measure(c, i, arms, name, build=None, report=False):
    w = c // 2
    live.OUT = live.D / f"{name}-{c}-{i}"
    live.OUT.mkdir(exist_ok=True)
    if not report:
        for arm in arms:
            live.run(
                w,
                arm,
                block=True,
                pipeline=int(not arm.startswith("gpu")),
                depth=1,
                wide=c == 32,
                merged=arm in ("gpu_merge", "early"),
                early=arm == "early",
                build=build,
            )
    rows = []
    for arm in arms:
        r = live.trial(live.OUT, w, arm)
        r["mean_gap"] = sum(t[3] - t[2] for t in r["turns"]) / (
            r["tokens"] - len(r["turns"])
        )
        assert bool(r.get("merged")) == (arm in ("gpu_merge", "early"))
        assert r.get("early_rows", 0) == (r["ple_rows"] if arm == "early" else 0)
        assert r["front_rows"] == r["tail_rows"] == r["shared_rows"] == r["ple_rows"]
        print(
            c,
            i,
            arm,
            *(
                round(r[k], 4)
                for k in (
                    "tok_s",
                    "tasks_min",
                    "p95_return",
                    "mean_gap",
                    "passed",
                    "decode",
                    "admission",
                )
            ),
            flush=True,
        )
        rows.append(r)
    (live.OUT / "summary.json").write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    name = sys.argv[1]
    assert name in ("paired", "merged")
    arms = ("gpu", "whole") if name == "paired" else ("gpu", "gpu_merge", "early")
    for i, order in enumerate(schedule(arms)):
        for c in map(int, sys.argv[2:]):
            measure(
                abs(c),
                i,
                order,
                name,
                live.D / "merged" if name == "merged" else None,
                report=c < 0,
            )
