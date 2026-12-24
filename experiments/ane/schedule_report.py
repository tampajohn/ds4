"""Validate packed prefill, returning streams and pressure-based drafting."""

import json
import sys
from pathlib import Path

from repairs import score


def measurements(folder, stem):
    return [
        json.loads(line) for line in (folder / f"{stem}.jsonl").read_text().splitlines()
    ]


def check_prefix(rows):
    assert [r["width"] for r in rows] == [1, 2, 4, 8]
    for r in rows:
        assert r["matched"] == 32 * r["width"] and r["top"] == r["width"]
        assert 0 <= r["max_rel_l2"] < 1e-5 and min(r["serial"], r["pack"]) > 0


def check_returns(rows):
    assert [(r["c"], r["mode"]) for r in rows] == [
        (c, m) for c in (8, 16, 32) for m in range(5)
    ]
    for r in rows:
        m = r["mode"]
        assert r["tokens"] == 16 * (r["c"] - 4) + 32
        assert r["matched"] == r["tokens"]
        assert r["hits"] == [0, 0, 0, 2, 1][m]
        assert (
            (r["evicted_bytes"] > 0) == (r["spill"] > 0) == (r["load"] > 0) == (m >= 2)
        )
        assert (
            r["elapsed"] >= r["max_gap"] > 0 and 0 < r["mean_first"] <= r["worst_first"]
        )
        assert 0 <= r["pairs"] <= 2
        if m < 2:
            assert r["pairs"] == 2 * m
        r["tok_s"] = r["tokens"] / r["elapsed"]
        r["tok_s_with_spill"] = r["tokens"] / (r["elapsed"] + r["spill"])


def check_pacing(rows):
    assert [r["mode"] for r in rows] == [0, 1, 5, 5, 1, 0]
    for r in rows:
        assert r["c"] == 32 and r["tokens"] == r["matched"] == 480
        assert r["evicted_bytes"] == r["wait"] == r["load"] == r["hits"] == 0
        assert (
            r["elapsed"] >= r["max_gap"] > 0 and 0 < r["mean_first"] <= r["worst_first"]
        )
        assert 0 <= r["pairs"] <= 2
        if r["mode"] != 5:
            assert r["pairs"] == 2 * r["mode"]
        r["tok_s"] = r["tokens"] / r["elapsed"]


def compare(folder, w):
    ref = None
    for arm in ("plainEight", "metalEight", "aneEight", "aneRoute"):
        row = json.loads((folder / f"jobs-8192-{w}-{arm}.json").read_text())
        assert (
            row["pack"] == 8
            and row["c"] == w * 2
            and row["context"] == 8192
            and row["waves"] == 3
        )
        lat = row["round_ms"]
        assert len(lat) == 6 and min(lat) > 0
        expected = {
            "plainEight": 0,
            "metalEight": 0,
            "aneEight": 63,
            "aneRoute": sum(1 << (i + 1) for i, t in enumerate(lat[:-1]) if t >= 100),
        }[arm]
        assert row["worker_mask"] == expected
        assert (row["worker_s"] > 0) == (row["seed_s"] > 0) == bool(expected)
        assert (
            0 <= row["accepted"] <= row["proposed"]
            and row["calls"] <= 2 * row["rounds"]
        )
        assert (row["calls"] > 0) == (bool(expected) or arm == "metalEight")
        if expected == 63 or arm == "metalEight":
            assert row["calls"] == 2 * row["rounds"]
        lines = [
            tuple(bytes.fromhex(o).partition(b"\n")[0].strip() for o in pair[1:])
            for pair in row["outputs"]
        ]
        if ref is None:
            ref = lines
        row["different_line_pairs"] = sum(
            a != b for a, b in zip(ref, lines, strict=True)
        )
        row["arm"] = arm
        score(row)
        assert row["passed"] == row["opened"] == row["c"] * 3
        yield row


if __name__ == "__main__":
    d = Path(sys.argv[1])
    stable = measurements(d, "stable")
    check_prefix(stable)
    resident = measurements(d, "resident")
    check_returns(resident)
    pacing = measurements(d, "pacing")
    check_pacing(pacing)
    jobs = [r for w in (4, 16) for r in compare(d, w)]
    print(
        json.dumps(
            {"stable": stable, "resident": resident, "pacing": pacing, "repairs": jobs},
            indent=2,
        )
    )
