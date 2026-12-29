"""Offline replay of all recorded routing decisions and outcome counts."""

import itertools
import json
import sys
from pathlib import Path
from statistics import mean

if __package__:
    from .trajectory_policy import choose
else:
    from trajectory_policy import choose


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def audit(a, n):
    assert len(a["passes"]) == len(a["outcomes"]) == n
    assert all(isinstance(v, bool) for v in a["outcomes"])
    assert sum(a["outcomes"]) == a["correct"]
    assert a["wall"] >= a["decode_s"] > 0
    if isinstance(a["mode"], int):
        assert a["passes"] == [a["mode"]] * n


def initial(root):
    assert json.loads((root / "resume0.json").read_text()) == [[0, 0]] * 6
    fit = json.loads((root / "trajectory_fit.json").read_text())
    assert sum(fit["train_counts"]) == 192 and len(fit["validation"]) == 64
    for k in ("control", "coach"):
        assert fit[k]["max_delta"] < 0.05
        assert len(fit[k]["logits"]) == 64
    print(
        "| Dense bits | C | Mode | Correct | Mean loops | Mean batch s | Correct/min |"
    )
    print("|---:|---:|:---|---:|---:|---:|---:|")
    for bits, policies in [
        (4, [2, 3, "control", "coach"]),
        (6, [2, 3, "individual", "packed"]),
    ]:
        rows = records(root / f"bench{bits}_0.jsonl")
        assert len(rows) == 36
        assert {(a["n"], a["mode"], a["offset"]) for a in rows} == set(
            itertools.product([8, 16, 32], policies, [0, 32, 64])
        )
        for a in rows:
            audit(a, a["n"])
            assert a["bits"] == bits and a["groups"] == len(set(a["passes"]))
            if a["mode"] in ("control", "coach"):
                assert a["passes"] == choose(a["logits"])
        for n, m in itertools.product([8, 16, 32], policies):
            group = [a for a in rows if a["n"] == n and a["mode"] == m]
            total = sum(a["wall"] for a in group)
            solved = sum(a["correct"] for a in group)
            depth = mean(mean(a["passes"]) for a in group)
            print(
                f"| {bits} | {n} | {m} | {solved}/{3 * n} | {depth:.2f} | {total / 3:.2f} | {60 * solved / total:.1f} |"
            )


def paired(a, b):
    pairs = list(zip(a, b, strict=True))
    w = sum(x and not y for x, y in pairs)
    l = sum(y and not x for x, y in pairs)
    return w, l


def mixed(root, confirmation=False):
    rows = records(root / ("sequence.jsonl" if confirmation else "mixed.jsonl"))
    modes = [2, 3, "shuffle", "control", "coach", "observe", "serial"]
    if confirmation:
        modes = [2, 3, "shuffle", "coach", "sequence", "hindsight"]
        assert json.loads((root / "sequence_fit.json").read_text())["max_delta"] < 0.05
    assert len(rows) == 3 * len(modes) and {
        (a["mode"], a["offset"]) for a in rows
    } == set(itertools.product(modes, [0, 32, 64]))
    assert all(
        y == 0 and x < 0.25
        for x, y in json.loads((root / "mixed_check.json").read_text())["mixed"]
    )
    lookup = {(a["offset"], a["mode"]): a for a in rows}
    for start in (0, 32, 64):
        if confirmation:
            diff = [
                int(b) - int(a)
                for a, b in zip(
                    lookup[start, 2]["outcomes"],
                    lookup[start, 3]["outcomes"],
                    strict=True,
                )
            ]
            assert lookup[start, "hindsight"]["gains"] == diff
        else:
            assert (
                lookup[start, "coach"]["passes"]
                == lookup[start, "serial"]["passes"]
                == lookup[start, "observe"]["passes"]
            )
    matched = {}
    print("| Policy | Correct | Mean loops | Mean batch s | Decode s | Correct/min |")
    print("|:---|---:|---:|---:|---:|---:|")
    for m in modes:
        group = sorted((r for r in rows if r["mode"] == m), key=lambda r: r["offset"])
        for r in group:
            audit(r, 32)
            if isinstance(m, str):
                assert r["passes"].count(3) == r["passes"].count(2) == 16
            if isinstance(m, str) and m != "shuffle":
                order = sorted(range(32), key=lambda i: -r["gains"][i])
                assert all(
                    r["passes"][i] == 2 + (rank < 16) for rank, i in enumerate(order)
                )
            if m == "observe":
                assert r["updates"]
                for ids, gains in r["updates"]:
                    assert len(ids) == len(gains) and set(ids) <= set(range(32))
        total = sum(r["wall"] for r in group)
        decode = mean(r["decode_s"] for r in group)
        matched[m] = [x for r in group for x in r["outcomes"]]
        solved = sum(matched[m])
        depth = mean(mean(r["passes"]) for r in group)
        print(
            f"| {m} | {solved}/96 | {depth:.2f} | {total / 3:.2f} | {decode:.2f} | {60 * solved / total:.1f} |"
        )
    print()
    candidate = "sequence" if confirmation else "coach"
    for m in [2, 3, "shuffle", "coach" if confirmation else "control"]:
        w, l = paired(matched[candidate], matched[m])
        print(
            f"* Against {m}, the {candidate} policy gained {w} and lost {l} correct answers."
        )


def equal_work(root):
    rows = json.loads((root / "equal_work.json").read_text())
    assert len(rows) == 12 and all(
        r["positions"] == 384 and r["seconds"] > 0 for r in rows
    )
    for offset in (0, 32, 64):
        assert [r["mode"] for r in rows if r["offset"] == offset] == [
            "mixed",
            "serial",
            "serial",
            "mixed",
        ]
    print(
        "| Decoder | Timed positions | Total s | Positions/s | Top choice differences |"
    )
    print("|:---|---:|---:|---:|---:|")
    for mode in ("serial", "mixed"):
        group = [r for r in rows if r["mode"] == mode]
        seconds = sum(r["seconds"] for r in group)
        positions = sum(r["positions"] for r in group)
        delta = sum(r["top1_changes"] for r in group)
        if mode == "serial":
            assert delta == 0
        print(
            f"| {mode} | {positions} | {seconds:.3f} | {positions / seconds:.1f} | {delta} |"
        )


if __name__ == "__main__":
    initial(Path(sys.argv[1]))
    if (Path(sys.argv[1]) / "mixed.jsonl").exists():
        print()
        mixed(Path(sys.argv[1]))
    if (Path(sys.argv[1]) / "sequence.jsonl").exists():
        print()
        mixed(Path(sys.argv[1]), True)
    if (Path(sys.argv[1]) / "equal_work.json").exists():
        print()
        equal_work(Path(sys.argv[1]))
