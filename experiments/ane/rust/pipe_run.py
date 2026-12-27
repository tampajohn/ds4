"""Matched cycles plus four C=32 continuous-batching runs."""

import filecmp
import json
import sys

import live

depth = 0
if len(sys.argv) > 1 and sys.argv[1] in ("1", "2"):
    depth = int(sys.argv.pop(1))
live.OUT = live.D / (f"pipe-depth-{depth}" if depth else "pipe-live")
live.OUT.mkdir(exist_ok=True)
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
    if args == ["compare"]:
        live.run(8, "match-depth", block=True, pipeline=3, depth=depth)
        sys.exit()
    if not args or args == ["match"]:
        live.run(8, "match", block=True, pipeline=3, depth=depth)
    if not args or args == ["live"]:
        for arm in ("whole", "overlap", "split", "gpu"):
            live.run(16, arm, block=True, pipeline=arms.index(arm), depth=depth)
    if args in ([], ["report"], ["live"]):
        report()
    elif args != ["match"]:
        raise SystemExit("usage: pipe_run.py [1|2] [match|live|report|compare]")
