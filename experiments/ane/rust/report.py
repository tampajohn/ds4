"""Validate paired timing windows and summarize the release benchmark."""

import json
import math
import sys
from pathlib import Path
from statistics import median

MODES = {
    "G": "GPU single",
    "Q": "GPU queued",
    "S": "SME2",
    "A": "ANE",
    "GA": "GPU single + ANE",
    "QA": "GPU queued + ANE",
    "GSA": "GPU single + SME2 + ANE",
    "QSA": "GPU queued + SME2 + ANE",
    "R": "Split correction",
    "QR": "GPU queued + split correction",
    "C": "ANE conversion control",
}


def report(data):
    for k in "GSAR":
        a, b = data["rust"][k], data["python"][k]
        assert len(a) == len(b) == 30
        assert all(
            math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-8)
            for x, y in zip(a, b, strict=True)
        )
    assert data["rust"]["Q"] == data["rust"]["G"]
    assert data["rust"]["C"] == data["rust"]["A"]
    rates = {}
    for row in data["runs"]:
        engine, mode, rep = row["engine"], row["mode"], row["rep"]
        key = (engine, mode, rep)
        assert key not in rates and set(row["perf"]) == set(mode)
        for k, p in row["perf"].items():
            assert (
                0 <= p["late"] < 0.05
                and p["elapsed"] + p["late"] >= data["seconds"] - 1e-6
            )
            assert p["n"] > 0 and (k != "Q" or p["n"] % 30 == 0)
            if engine == "rust":
                assert 0 <= p["core"] <= p["calls"] <= p["elapsed"]
        rates[key] = sum(p["n"] / p["elapsed"] for p in row["perf"].values())
    assert len(rates) == 63
    print("| Workload | Python | Rust | Median change | Paired changes |")
    print("|:---|---:|---:|---:|---:|")
    for mode, label in MODES.items():
        rs = [rates["rust", mode, i] for i in range(3)]
        if mode == "C":
            print(f"| {label} | — | {median(rs):,.0f} | — | — |")
            continue
        py = [rates["python", mode, i] for i in range(3)]
        changes = [r / p - 1 for r, p in zip(rs, py, strict=True)]
        values = ", ".join(f"{x:+.1%}" for x in changes)
        print(
            f"| {label} | {median(py):,.0f} | {median(rs):,.0f} | {median(rs) / median(py) - 1:+.1%} | {values} |"
        )
    print()
    for mode in "ACR":
        ps = [
            x["perf"][mode]
            for x in data["runs"]
            if x["engine"] == "rust" and x["mode"] == mode
        ]
        wall = median(p["elapsed"] * 1e6 / p["n"] for p in ps)
        core = median(p["core"] * 1e6 / p["n"] for p in ps)
        print(
            f"* {MODES[mode]} took {wall:.1f} µs per projection with {core:.1f} µs inside Core AI."
        )


if __name__ == "__main__":
    report(json.loads(Path(sys.argv[1]).read_text()))
