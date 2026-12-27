"""Run the Rust planner with DS4 and leave generated text and logits local."""

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ple_report import trial

D = Path("../ane-ds4")
OUT = D / "rust-live"
ORDER = [(4, "gpu"), (4, "pair"), (8, "pair"), (8, "gpu"), (16, "gpu"), (16, "pair")]


def run(
    width,
    arm,
    *,
    block=False,
    pipeline=None,
    depth=0,
    wide=False,
    merged=False,
    early=False,
    build=None,
):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
    env.update(
        DS4_LIVE="1",
        DS4_PACK="8",
        DS4_FLOW_BULK="1",
        DS4_AHEAD="1",
        DS4_PLE_EXPERIMENT="1",
        DS4_KEEP=str(width - 2),
        DS4_JOB_CONTEXT="8192",
        DS4_JOB_FILE=str(D / "jobs.txt"),
        DS4_PLE_LOGITS=str(OUT / f"ple-{width}-{arm}.f32"),
    )
    if merged:
        env["DS4_MERGE_DECODE"] = "1"
    if early:
        env["DS4_EARLY_GATHER"] = "1"
    if arm.startswith("match"):
        env.pop("DS4_PLE_LOGITS")
        env["DS4_PLE_MATCH"] = "1"
    if block and not arm.startswith("gpu"):
        env["DS4_PLE_KIND"] = str(
            D / ("block0-half" if "half" in arm else "block0-pair")
        )
        if "front" in arm:
            env["DS4_FRONT_ONLY"] = "1"
    elif arm in ("pair", "match"):
        env["DS4_PLE_KIND"] = str(D / "ple-pair.aimodel")
    binary = "block-rs" if block else "live-rs"
    if pipeline is not None:
        binary = "pipe-rs"
        if wide:
            env["DS4_WIDE"] = "1"
        env["DS4_PIPE_MODE"] = str(pipeline)
        if arm == "match-depth":
            env["DS4_PIPE_COMPARE"] = "1"
        if depth:
            env["DS4_PIPE_DEPTH"] = str(depth)
    print("start", width * 2, arm, flush=True)
    with (OUT / f"{width}-{arm}.log").open("w") as log:
        proc = subprocess.run(
            [
                (build or D) / binary,
                "ds4flash.gguf",
                D / "repository.txt",
                "plain",
                "2",
                str(width),
                "24",
                "32768",
                *(["-1"] * 5),
            ],
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            check=True,
            timeout=600,
        )
    row = json.loads(proc.stdout.splitlines()[-1])
    if arm.startswith("match"):
        (OUT / (arm + ".json" if block else "matched.json")).write_text(
            json.dumps(row, indent=2) + "\n"
        )
        return
    (OUT / f"jobs-8192-{width}-plainPLE{arm}.json").write_text(json.dumps(row))
    print(width * 2, arm, row["seconds"], row["tokens"], row["ple_rows"], flush=True)


def stripped(width, arm):
    path = OUT / f"jobs-8192-{width}-plainPLE{arm}.json"
    return [
        tuple(bytes.fromhex(x).strip() for x in row[1:])
        for row in json.loads(path.read_text())["outputs"]
    ]


def report():
    rows = []
    for w, arm in ORDER:
        r = trial(OUT, w, arm)
        r["changed_stripped"] = sum(
            a != b for a, b in zip(stripped(w, "gpu"), stripped(w, arm), strict=True)
        )
        # Each step in this workload emits exactly one token.
        r["mean_gap"] = sum(t[3] - t[2] for t in r["turns"]) / (
            r["tokens"] - len(r["turns"])
        )
        rows.append(r)
        print(
            r["c"],
            arm,
            r["passed"],
            round(r["tok_s"], 1),
            round(r["p95_return"], 2),
            r["changed_outputs"],
        )
    (OUT / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) == 1:
        for width, arm in ORDER:
            run(width, arm)
        run(8, "match")
    elif sys.argv[1:] == ["match"]:
        run(8, "match")
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("usage: live.py [match|report]")
    report()
