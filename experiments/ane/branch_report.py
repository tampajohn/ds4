"""Check matched pack controls and replay closed-loop synthetic work."""

import json
import sys
from pathlib import Path

from live_report import replay
from repairs import score

LAYERS = {"gdn": 30, "shared": 40}
ORDERS = ((0, 1, 2), (0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1))


def coverage(r, layers, rows, packs, mode):
    assert r["mode"] == mode
    assert r["calls"] == (layers * packs if mode else 0)
    assert r["rows"] == (layers * rows if mode else 0)
    assert 0 <= r["inference"] <= r["service"] + 1e-6
    for k in ("write", "wait", "service", "inference"):
        assert r[k] >= 0 and (r[k] > 0) == (mode == 2)


def check_matches(matches, layers, context):
    order = [
        (width, rep, m)
        for width in (4, 8)
        for rep, sequence in enumerate(ORDERS)
        for m in sequence
    ]
    for r, (width, rep, m) in zip(matches, order, strict=True):
        assert (r["width"], r["rep"], r["mode"], r["context"]) == (
            width,
            rep,
            m,
            context,
        )
        coverage(r, layers, width * 128, 1, m)
        assert (
            r["seconds"] > 0
            and 0 <= r["top"] <= width
            and r["top"] <= r["matched"] <= 8 * width
        )
        assert r["seconds"] >= r["wait"] + r["write"] + r["submit"]
        if m != 2:
            assert r["top"] == width and r["matched"] == 8 * width and r["max_l2"] == 0
        else:
            assert r["max_l2"] > 0


def check_live(r, layers):
    c = r["c"]
    assert r["context"] == 8192 and r["keep"] == c // 2 - 2
    assert r["calls"] == r["accepted"] == 0
    if r["arm"] == "gate":
        coverage(r["gdn"], layers, c * 6 * 128, sum(r["packs"]), 2)
    else:
        assert r["arm"] == "gpu" and "gdn" not in r
    assert 0 <= r["changed_lines"] <= r["changed_bytes"] <= 3 * c
    assert r["passed"] == sum(r["passed_by_wave"]) <= r["opened"] <= c * 3
    return replay(r, bulk=True)


def live(d, key, width):
    ref = None

    def first(pair):
        return tuple(bytes.fromhex(x).partition(b"\n")[0].strip() for x in pair[1:])

    for mode in ("gpu", "gate"):
        r = json.loads((d / f"{key}-{width}-{mode}.json").read_text())
        if ref is None:
            ref = r["outputs"]
        pairs = list(zip(ref, r["outputs"], strict=True))
        r["changed_bytes"] = sum(a != b for a, b in pairs)
        r["changed_lines"] = sum(first(a) != first(b) for a, b in pairs)
        r["arm"] = mode
        score(r)
        assert r["c"] == 2 * width
        r.update(check_live(r, LAYERS[key]))
        yield r


def report(d, key):
    matches = []
    for context in (8192, 32768):
        rows = [
            json.loads(s)
            for s in (d / f"{key}-{context}.jsonl").read_text().splitlines()
        ]
        check_matches(rows, LAYERS[key], context)
        matches += rows
    return {
        "matches": matches,
        "live": [r for width in (4, 8, 16) for r in live(d, key, width)],
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
