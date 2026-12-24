"""Verify removal on the Metal trace and intersect sibling work with host calls."""

import json
import sys
from pathlib import Path

from pack_profile import layout


def intersect(start, end, times):
    elapsed = 0
    for a, b in times:
        assert a <= b
        elapsed += max(0, min(b, end) - max(a, start))
        start = max(start, b)
    return elapsed


def audit(d, branch):
    info = json.loads((d / f"{branch}-timeline.json").read_text())
    assert info["context"] == 8192 and info["width"] == 8
    with (d / f"{branch}-timeline.log").open("rb") as f:
        f.seek(info["start"])
        events = [
            s.split()
            for s in f.read(info["end"] - info["start"]).decode().splitlines()
            if s.startswith("E ")
        ]
    shared = branch == "shared"
    omit = (
        {"shared_gate", "shared_up", "shared_down", "swiglu"}
        if shared
        else {"gdn_gate"}
    )
    begin, stop = ("router", "moe_reduce") if shared else ("gdn_qkv", "gdn_out")
    expected = [(n, k) for n, k in layout(8) if n not in omit]
    spans = []
    current = None
    for (op, kernel), e in zip(expected, events, strict=True):
        assert (
            e[11]
            .removesuffix("+kernel_dsv4_tp_keepalive")
            .removeprefix("kernel_qwen4_")
            == kernel
        ), (op, e)
        if op == begin and current is None:
            current = []
        if op == stop:
            assert current
            spans.append(current)
            current = None
        if current is not None:
            current.append((int(e[3]), int(e[4])))
    assert current is None and len(spans) == (40 if shared else 30)
    samples = []
    for times, (a, b) in zip(spans, info["intervals"], strict=True):
        start, end = round(a * 1e9), round(b * 1e9)
        samples.append(
            {
                "metal_ns": intersect(0, 10**20, times),
                "worker_ns": end - start,
                "both_ns": intersect(start, end, times),
                "offset_ns": start - times[0][0],
            }
        )
    return {
        "seconds": info["seconds"],
        "encoder_count": len(events),
        "removed": len(layout(8)) - len(events),
        "samples": samples,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: audit(Path(sys.argv[1]), k) for k in ("gdn", "shared")}, indent=2
        )
    )
