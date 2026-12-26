"""Generate the throughput, power and bandwidth tables from the two sweeps."""

import json
import sys
from pathlib import Path
from statistics import median


def samples(data, mode):
    group = [r for r in data["runs"] if r["mode"] == mode]
    assert len(group) == 3
    return group


def rate(row, key=None):
    return sum(
        p["n"] / p["elapsed"] for k, p in row["perf"].items() if key is None or key == k
    )


def report(directory):
    sync, queued = [
        json.loads((directory / f"{k}.json").read_text()) for k in ("triad", "queued")
    ]
    print(
        "| Active engines | Single rate | Single W | Queued rate | Queued W | Queued range |"
    )
    print("|:---|---:|---:|---:|---:|---:|")
    for mode, name in zip(
        ("G", "S", "A", "GS", "GA", "SA", "GSA", "P", "R", "GR"),
        (
            "GPU",
            "SME2",
            "ANE",
            "GPU + SME2",
            "GPU + ANE",
            "SME2 + ANE",
            "All three",
            "ANE pair",
            "Split correction",
            "GPU + split correction",
        ),
        strict=True,
    ):
        fields = []
        for data, key in ((sync, mode), (queued, mode.replace("G", "Q"))):
            rows = samples(data, key)
            rates = [rate(r) for r in rows]
            fields.extend(
                [
                    f"{median(rates):,.0f}",
                    f"{median(r['chip_power'] for r in rows):.1f}",
                ]
            )
        print(
            "|",
            name,
            "|",
            " | ".join(fields),
            "|",
            f"{min(rates):,.0f}–{max(rates):,.0f}",
            "|",
        )
    print()
    print("| Other active work | GPU GB/s, four at once | GPU GB/s, 30 at once |")
    print("|:---|---:|---:|")
    for extra, label in zip(
        ("", "S", "A", "SA"), ("None", "SME2", "ANE", "SME2 + ANE"), strict=True
    ):
        gb = [
            median(rate(r, k) for r in samples(data, k + extra)) * 4096 * 2048 * 2 / 1e9
            for data, k in ((sync, "B"), (queued, "W"))
        ]
        print(f"| {label} | {gb[0]:.1f} | {gb[1]:.1f} |")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
