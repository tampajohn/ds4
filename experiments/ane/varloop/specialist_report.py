"""Offline audit of the separate binary heads and native batch comparisons."""

import json
import sys
from pathlib import Path

if __package__:
    from .pool_report import comparison, quota_distribution, totals
else:
    from pool_report import comparison, quota_distribution, totals

MODES = (
    "stock6",
    "repeat6",
    "stock4",
    2,
    3,
    "shuffle",
    "scaled",
    "temporal",
    "specialist",
)
OFFSETS = range(0, 256, 32)


def load(root):
    table = {}
    for file in ("live6", "live4", "repeat6"):
        for line in (root / f"{file}.jsonl").read_text().splitlines():
            r = json.loads(line)
            m = "repeat6" if file == "repeat6" else r["mode"]
            key = (r["offset"], m)
            assert key not in table
            table[key] = r
    return table


def check(table):
    assert set(table) == {(i, m) for i in OFFSETS for m in MODES}
    assert len({table[i, 2]["task_hash"] for i in OFFSETS}) == 8
    for (i, m), r in table.items():
        assert r["task_hash"] == table[i, 2]["task_hash"] and r["eos"] == 200006
        assert r["mode"] == ("stock6" if m == "repeat6" else m)
        assert r["source"] == ("pyx" if i < 128 else "mbpp")
        assert 0 < r["decode_s"] <= r["wall"] and 32 <= r["tokens"] <= 2048
        assert len(r["outcomes"]) == 32 and sum(r["outcomes"]) == r["correct"]
        assert all(isinstance(b, bool) for b in r["outcomes"])
        p = r["passes"]
        if m in ("stock4", "stock6", "repeat6", 2, 3):
            assert p == [2 if m == 2 else 3] * 32
            continue
        assert len(p) == 32 and p.count(2) == p.count(3) == 16
        if m == "shuffle":
            continue
        assert len(r["gains"]) == 32
        order = sorted(range(32), key=lambda j: -r["gains"][j])
        assert all(p[j] == (3 if k < 16 else 2) for k, j in enumerate(order))
        if m == "specialist":
            assert len(r["specialists"]) == 32
            for score, (a, b, c) in zip(r["gains"], r["specialists"], strict=True):
                assert all(0 <= v <= 1 for v in (a, b, c))
                assert abs(score - (a - b) * (1 - c)) < 0.002


def diagnose(table, rule):
    results = [0, 0, 0, 0, 0]
    for i in OFFSETS:
        a, b = (table[i, k]["outcomes"] for k in (2, 3))
        r = table[i, "specialist"]
        scores = [rule(*v) for v in r["specialists"]] if rule else r["gains"]
        picked = set(sorted(range(32), key=lambda j: -scores[j])[:16])
        for j, (early, late) in enumerate(zip(a, b, strict=True)):
            results[0] += late if j in picked else early
            if late != early:
                pos = 1 if late else 3
                results[pos] += j in picked
                results[pos + 1] += 1
    return results


def show(root):
    table = load(root)
    check(table)
    print("| Policy | PyX /128 | MBPP /128 | Total /256 | Batch s | Correct/min |")
    print("|:---|---:|---:|---:|---:|---:|")
    for mode in MODES:
        rows = [table[i, mode] for i in OFFSETS]
        a = totals(rows[:4])[0]
        total, t, rate = totals(rows)
        print(f"| {mode} | {a} | {total - a} | {total} | {t / 8:.2f} | {rate:.1f} |")
    print()
    print("| Specialist vs | Gained | Lost | Paired p |")
    print("|:---|---:|---:|---:|")
    for m in ("repeat6", "stock4", 2, 3, "shuffle", "scaled", "temporal"):
        w, l, p = comparison(table, "specialist", m)
        print(f"| {m} | {w} | {l} | {p:.4f} |")
    print()
    print(
        "| Offline rule | Fixed-output replay /256 | Fixes selected | Regressions selected |"
    )
    print("|:---|---:|---:|---:|")
    for name, rule in [
        ("Improvement only", lambda a, b, c: a),
        ("Avoid regression", lambda a, b, c: -b),
        ("Avoid convergence", lambda a, b, c: -c),
        ("Improvement minus regression", lambda a, b, c: a - b),
        ("Full Core AI score", None),
    ]:
        n, w, nw, l, nl = diagnose(table, rule)
        print(f"| {name} | {n} | {w}/{nw} | {l}/{nl} |")
    d = quota_distribution(table)
    threshold = diagnose(table, None)[0]
    tail = sum(cnt for value, cnt in d.items() if value >= threshold) / sum(d.values())
    avg = sum(k * v for k, v in d.items()) / sum(d.values())
    print(
        f"\nUniform allocations average {avg:g} on replay. {tail:.2%} match or exceed the full score. The hindsight maximum is {max(d)}."
    )


if __name__ == "__main__":
    show(Path(sys.argv[1]))
