"""Use DS4 live repair tasks and the matching admission controls."""

import json
import sys

import live

live.OUT = live.D / "block-live"
live.OUT.mkdir(exist_ok=True)
order = [
    (4, "gpu"),
    (4, "pair"),
    (4, "front"),
    (4, "half"),
    (8, "pair"),
    (8, "gpu"),
    (16, "gpu"),
    (16, "pair"),
]


def report():
    rows = []
    for w, arm in order:
        r = live.trial(live.OUT, w, arm)
        r["changed_stripped"] = sum(
            a != b
            for a, b in zip(live.stripped(w, "gpu"), live.stripped(w, arm), strict=True)
        )
        r["mean_gap"] = sum(t[3] - t[2] for t in r["turns"]) / (
            r["tokens"] - len(r["turns"])
        )
        print(
            w * 2,
            arm,
            {
                k: round(r[k], 5)
                for k in [
                    "tok_s",
                    "passed",
                    "changed_top1",
                    "changed_stripped",
                    "median_l2",
                    "tail_s",
                    "core_s",
                ]
            },
        )
        rows.append(r)
    (live.OUT / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for w, arm in order:
            live.run(w, arm, block=True)
        for arm in ("match-front", "match-pair"):
            live.run(8, arm, block=True)
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("usage: block.py [report]")
    report()
