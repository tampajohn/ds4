"""Fresh, source-balanced holdout, excluding all earlier pool problems."""

import re

from pool_data import read, select


def problem(r):
    return re.sub(r"_\d+$", "", r["key"]) if r["source"] == "mbpp" else r["key"]


def holdout(*, exclude=()):
    old = read() + list(exclude)
    seen = {problem(r) for r in old}
    codes = {r["code_hash"] for r in old}
    tests = []
    for source, group in select(candidates=True).items():
        chosen = []
        for r in group:
            if problem(r) in seen or r["code_hash"] in codes:
                continue
            seen.add(problem(r))
            codes.add(r["code_hash"])
            chosen.append(r)
            if len(chosen) == 128:
                break
        assert len(chosen) == 128, source
        tests.extend(chosen)
    assert len({r["prompt"] for r in old + tests}) == len(old) + len(tests)
    return tests
