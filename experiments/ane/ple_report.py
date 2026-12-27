"""Audit integrated PLE runs. Keep relative timing and numerical summaries only."""

import json
import sys
from pathlib import Path

from live_report import replay
from repairs import score

RUNS = {
    4: ("gpu", "int4", "pair"),
    8: ("gpu", "int4", "pair"),
    16: ("gpu", "int4", "pair", "serial", "gpu2", "pair2"),
}


def validate(r):
    c = r["c"]
    mode = r["arm"]
    assert r["context"] == 8192
    if r.get("resident"):
        assert r["keep"] == c // 2 and r["reads"] == 0
        assert all(r[k] == 0 for k in ("spill", "load", "wait"))
    else:
        assert r["keep"] == c // 2 - 2
    assert not r["calls"] and not r["accepted"] and not r["proposed"]
    assert r["ple_rows"] == (0 if mode.startswith("gpu") else 6 * c * 128)
    stats = replay(r, bulk=True, reserve=mode != "serial")
    packs = {}
    for t in r["turns"]:
        packs.setdefault(t[5], []).append(t)
    times = overlap = compute = 0.0
    ahead = 0
    assert len(r["events"]) == (len(packs) if r["ple_rows"] else 0)
    last = 0
    for tick, event in zip(sorted(packs), r["events"]):
        n, b, e, core, d0, d1, loaded = event
        turns = packs[tick]
        assert len(turns) == n and 1 <= n <= min(
            len(r["packs"]), c if r.get("full_admission") else c // 2
        )
        assert last <= b <= e <= loaded <= min(t[2] for t in turns)
        assert max(t[0] for t in turns) <= b
        assert 0 <= core <= e - b + 1e-7
        if d0:
            assert mode != "serial" and tick > 1
            assert r["trace"][tick - 2][0] <= d0 < d1 <= r["trace"][tick - 1][0]
            assert b >= r["trace"][tick - 2][0]
            ahead += n
        else:
            assert d1 == 0 and b >= turns[0][1]
        times += e - b
        compute += core
        overlap += max(0, min(d1, e) - max(d0, b))
        last = loaded
    assert sum(x[0] * 128 for x in r["events"]) == r["ple_rows"]
    assert 0 <= overlap <= times
    assert 0 <= r["prep_s"] + r["copy_s"] + r["wait_s"] <= r["admission"]
    total = sum(r[k] for k in ("admission", "decode", "idle", "spill", "wait", "load"))
    assert abs(total - r["seconds"]) < 0.1
    return dict(
        **stats, ple_s=times, core_s=compute, concurrent_s=overlap, reserved=ahead
    )


def logits(d, w, mode):
    import numpy as np

    def load(name):
        return np.memmap(d / f"ple-{w}-{name}.f32", mode="r", dtype="<f4").reshape(
            w * 12, 248320
        )

    ref = load("gpu")
    trial = load(mode)
    errors = []
    different = 0
    for a, b in zip(ref, trial, strict=True):
        assert np.isfinite(a).all() and np.isfinite(b).all()
        different += int(a.argmax() != b.argmax())
        errors.append(float(np.linalg.norm(a - b) / np.linalg.norm(a)))
    return {
        "changed_top1": different,
        "median_l2": float(np.median(errors)),
        "max_l2": max(errors),
    }


def trial(d, w, mode):
    def read(name):
        return json.loads((d / f"jobs-8192-{w}-plainPLE{name}.json").read_text())

    r = read(mode)
    ref = read("gpu")
    assert r["c"] == w * 2
    r["arm"] = mode
    r["changed_outputs"] = sum(
        a != b for a, b in zip(ref["outputs"], r["outputs"], strict=True)
    )

    def line(row):
        return tuple(
            bytes.fromhex(text).partition(b"\n")[0].strip() for text in row[1:]
        )

    r["changed_lines"] = sum(
        line(a) != line(b) for a, b in zip(ref["outputs"], r["outputs"], strict=True)
    )
    score(r)
    r.update(validate(r))
    r.update(logits(d, w, mode))
    return r


if __name__ == "__main__":
    d = Path(sys.argv[1])
    results = [trial(d, w, name) for w, names in RUNS.items() for name in names]
    print(json.dumps(results, indent=2, allow_nan=False))
