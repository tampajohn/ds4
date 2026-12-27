"""Matched cycles plus four C=32 continuous-batching runs."""

import filecmp
import json
import sys

import live

arms = ["gpu", "whole", "split", "overlap"]


def answers(arm):
    path = live.OUT / f"jobs-8192-16-plainPLE{arm}.json"
    return json.loads(path.read_text())["outputs"]


def report():
    rows = []
    for arm in arms:
        r = live.trial(live.OUT, 16, arm)
        r["changed_stripped"] = sum(
            a != b
            for a, b in zip(
                live.stripped(16, "gpu"), live.stripped(16, arm), strict=True
            )
        )
        r["mean_gap"] = sum(t[3] - t[2] for t in r["turns"]) / (
            r["tokens"] - len(r["turns"])
        )
        r["same_scores_as_overlap"] = filecmp.cmp(
            live.OUT / f"ple-16-{arm}.f32",
            live.OUT / "ple-16-overlap.f32",
            shallow=False,
        )
        r["same_outputs_as_overlap"] = answers(arm) == answers("overlap")
        rows.append(r)
        print(arm, r["tok_s"], r["passed"], r["pipeline"])
    (live.OUT / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    variant = args.pop(0) if args and args[0] in ("1", "2", "wide") else ""
    wide = variant == "wide"
    depth = 1 if wide else int(variant or 0)
    directory = f"pipe-depth-{depth}" if depth else "pipe-live"
    live.OUT = live.D / ("pipe-wide" if wide else directory)
    live.OUT.mkdir(exist_ok=True)
    if args == ["compare"] and not wide:
        live.run(8, "match-depth", block=True, pipeline=3, depth=depth, wide=wide)
        sys.exit()
    if not args or args == ["match"]:
        live.run(
            16 if wide else 8, "match", block=True, pipeline=3, depth=depth, wide=wide
        )
    if not args or args == ["live"]:
        for arm in ("whole", "overlap", "split", "gpu"):
            live.run(
                16, arm, block=True, pipeline=arms.index(arm), depth=depth, wide=wide
            )
    if args in ([], ["report"], ["live"]):
        report()
    elif args != ["match"]:
        raise SystemExit("usage: pipe_run.py [1|2|wide] [match|live|report|compare]")
