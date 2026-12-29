"""Offline audit. Inputs contain only scores, counts, choices and clock samples."""

import json
import sys
from pathlib import Path
from statistics import mean


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit_coverage(report):
    y = report["outcomes"]
    d = report["depths"]
    assert len(y) == len(d) == 160 and all(len(row) == 5 for row in y)
    assert all(1 <= p <= 5 for p in d)
    for key, sl in {
        "train": slice(96),
        "validation": slice(96, 128),
        "test": slice(128, 160),
        "crux_test": slice(128, 160, 2),
        "lcb_test": slice(129, 160, 2),
    }.items():
        a = report[key]
        assert a["fixed"] == [sum(column) for column in zip(*y[sl])]
        assert a["student"]["correct"] == sum(
            row[p - 1] for row, p in zip(y[sl], d[sl], strict=True)
        )
        assert a["oracle"]["correct"] == sum(any(row) for row in y[sl])
        assert a["solved_all"] == sum(all(row) for row in y[sl])
        assert a["oracle"]["mean_passes"] == mean(
            row.index(True) + 1 if any(row) else 3 for row in y[sl]
        )
        assert a["student"]["mean_passes"] == mean(d[sl])


def audit_live(live, report):
    assert len(live) == 24
    for i, r in enumerate(live):
        n = r["n"]
        modes = [3, "individual", "cohort", 2]
        assert n == (8, 16, 32, 32, 16, 8)[i // 4]
        assert r["mode"] == (modes if i < 12 else modes[::-1])[i % 4]
        assert len(r["passes"]) == len(r["outcomes"]) == n
        assert sum(r["outcomes"]) == r["correct"]
        assert r["groups"] == len(set(r["passes"]))
        assert (
            0 < r["decode_s"] <= r["wall"]
            and r["prefix_s"] + r["route_s"] + r["decode_s"] <= r["wall"] + 1e-6
        )
        if isinstance(r["mode"], int):
            assert r["passes"] == [r["mode"]] * n and r["route_s"] == 0
        else:
            assert r["prefix_s"] > 0 and r["route_s"] > 0
            if r["mode"] == "individual":
                assert r["passes"] == report["depths"][128 : 128 + n]
            else:
                assert r["groups"] == 1


def show(root):
    baseline = load(root / "throughput.jsonl")
    report = json.loads((root / "oracle.json").read_text())
    live = load(root / "live.jsonl")
    audit_coverage(report)
    audit_live(live, report)
    assert [r["batch"] for r in baseline] == [2, 8, 16, 32, 32, 16, 8]
    print("| Sessions | Decode tok/s | End-to-end tok/s | Mean prefill s |")
    print("|---:|---:|---:|---:|")
    for c in (8, 16, 32):
        rows = [r for r in baseline if r["batch"] == c]
        tokens = sum(r["gen_tokens"] for r in rows)
        assert tokens == 64 * c
        print(
            f"| {c} | {tokens / sum(r['gen_s'] for r in rows):.1f} | {tokens / sum(r['wall'] for r in rows):.1f} | {mean(r['prefill_s'] for r in rows):.2f} |"
        )
    print(
        "\n| Sessions | Policy | Correct per pass | Mean depth | Mean wall s | Correct/min |"
    )
    print("|---:|:---|:---|---:|---:|---:|")
    for n in (8, 16, 32):
        for m in (2, 3, "individual", "cohort"):
            rows = [r for r in live if r["n"] == n and r["mode"] == m]
            wall = mean(r["wall"] for r in rows)
            acc = [r["correct"] for r in rows]
            passes = mean(mean(r["passes"]) for r in rows)
            print(
                f"| {n} | {m} | {acc[0]}/{n}, {acc[1]}/{n} | {passes:.2f} | {wall:.2f} | {60 * mean(acc) / wall:.1f} |"
            )


if __name__ == "__main__":
    show(Path(sys.argv[1]))
