"""Run a mirrored trial sequence on one loaded DS4 engine."""

import filecmp
import json
import os
import subprocess
import sys

import live
from resident_table import NAMES, reference


def run(c, sequence, d):
    w = c // 2
    d.mkdir(parents=True, exist_ok=True)
    scores = d / "scores"
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
    env.update(
        DS4_SEQUENCE=sequence,
        DS4_JOB_CONTEXT="8192",
        DS4_PACK="8",
        DS4_JOB_FILE=str(live.D / "jobs.txt"),
        DS4_LIVE="1",
        DS4_KEEP=str(w),
        DS4_FLOW_BULK="1",
        DS4_PLE_EXPERIMENT="1",
        DS4_PLE_KIND=str(live.D / "block0-pair"),
        DS4_PLE_LOGITS=str(scores),
    )
    if c == 32:
        env["DS4_WIDE"] = "1"
    args = [
        live.D / "resident/pipe-rs",
        "ds4flash.gguf",
        live.D / "repository.txt",
        "plain",
        "2",
        str(w),
        "24",
        "32768",
        *(["-1"] * 5),
    ]
    with (d / "run.log").open("w") as log, (d / "live.jsonl").open("w") as out:
        subprocess.run(
            args,
            env=env,
            stderr=log,
            stdout=out,
            check=True,
            timeout=240 * len(sequence),
        )


def report(c, sequence, d):
    w = c // 2
    records = [json.loads(line) for line in (d / "live.jsonl").read_text().splitlines()]
    assert len(records) == len(sequence)

    def stripped(record):
        return [
            tuple(bytes.fromhex(v).strip() for v in case[1:])
            for case in record["outputs"]
        ]

    baseline = stripped(records[sequence.index("b")])
    summaries = []
    for i, (mode, r) in enumerate(zip(sequence, records, strict=True)):
        arm = NAMES[mode]
        folder = d / str(i)
        folder.mkdir(exist_ok=True)
        refs = {"gpu": sequence.index("b"), arm: i}
        for label, j in refs.items():
            (folder / f"jobs-8192-{w}-plainPLE{label}.json").write_text(
                json.dumps(records[j])
            )
            link = folder / f"ple-{w}-{label}.f32"
            link.unlink(missing_ok=True)
            link.symlink_to(f"../scores-{j}.f32")
        row = live.trial(folder, w, arm)
        assert row["resident"] and row["merged"] == (mode != "b")
        assert row["fused"] == (mode in "ghacfsmwx")
        assert row["front_rows"] == row["ple_rows"]
        assert (
            row["early_rows"]
            == row["tail_rows"]
            == row["shared_rows"]
            == (6 * c * 128 if mode in "hc" else 0)
        )
        row["changed_stripped"] = sum(
            a != b for a, b in zip(baseline, stripped(r), strict=True)
        )
        row["mean_gap"] = sum(t[3] - t[2] for t in row["turns"]) / (
            row["tokens"] - len(row["turns"])
        )
        ref = reference(sequence, mode)
        row["same_scores"] = filecmp.cmp(
            d / f"scores-{i}.f32", d / f"scores-{ref}.f32", shallow=False
        )
        row["same_text"] = r["outputs"] == records[ref]["outputs"]
        row["reference_index"] = ref
        summaries.append(row)
        print(
            c,
            i,
            arm,
            *(
                round(row[k], 4)
                for k in (
                    "tok_s",
                    "tasks_min",
                    "p95_return",
                    "mean_gap",
                    "passed",
                    "decode",
                    "admission",
                    "changed_top1",
                )
            ),
            row["same_scores"],
            row["same_text"],
            flush=True,
        )
    (d / "summary.json").write_text(json.dumps(summaries, allow_nan=False) + "\n")


if __name__ == "__main__":
    sequence = sys.argv[1]
    assert "b" in sequence and set(sequence) <= NAMES.keys()
    for arg in sys.argv[2:]:
        c = abs(int(arg))
        assert c in (8, 16, 32)
        d = live.D / f"resident-{sequence}-{c}"
        if int(arg) > 0:
            run(c, sequence, d)
        report(c, sequence, d)
