"""Next disjoint set of PyX and MBPP problems."""

from pool_data import read, select
from specialist_data import holdout, problem


def fresh(start=0):
    prev = holdout()
    old = read() + prev + holdout(exclude=prev)
    seen = {problem(r) for r in old}
    codes = {r["code_hash"] for r in old}
    data = []
    for source, rows in select(candidates=True).items():
        chosen = []
        for r in rows:
            if problem(r) in seen or r["code_hash"] in codes:
                continue
            seen.add(problem(r))
            codes.add(r["code_hash"])
            chosen.append(r)
        if source == "pyx":
            data.extend(chosen[:192] if start == 0 else chosen[start : start + 256])
        elif not start:
            data.extend(chosen[:64])
    assert len(data) == 256
    assert len({r["prompt"] for r in old + data}) == len(old) + len(data)
    return data
