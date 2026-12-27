"""Replay admissions from clock samples and per-request events. Omit completions."""

import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

from flow_report import check as check_group
from repairs import score

RUNS = {
    4: ("plainLive", "aneLiveRoute"),
    8: ("plainLive", "aneLiveRoute"),
    16: ("plainGroup", "plainLive", "aneLiveRoute", "aneGroup", "aneLive", "metalLive"),
}


class Turn(NamedTuple):
    due: float
    admit: float
    first: float
    done: float
    gap: float
    begin: int
    end: int
    steps: int
    emitted: int
    worker: int


def replay(r, *, bulk=False, reserve=False):
    width = r["c"] // 2
    assert len(r["turns"]) == 12 * width and len(r["trace"]) == r["ticks"]
    sessions = [
        [Turn(*t) for t in r["turns"][i : i + 6]] for i in range(0, len(r["turns"]), 6)
    ]
    active = {}
    cursor = [0] * len(sessions)
    cold = {}
    returns = []
    capacity = len(r["packs"])
    assert (
        capacity == 8
        or (capacity == 16 and width == 16 and bulk)
        or (r.get("resident") and capacity == 2 * width)
    )
    limit = 2 * width if r.get("full_admission") else width
    packs = [0] * capacity
    merged = r.get("merged", 0)
    assert merged in (0, 1)
    decode_width = width * (1 + merged)
    sizes = [0] * (32 if merged else 16)
    calls = mixed = holes = reads = ahead = interleaved = 0
    early = 0
    prev = -1
    for tick, (now, ms) in enumerate(r["trace"], 1):
        assert now > prev and ms >= 0
        prev = now
        waiting = sorted(
            (s[cursor[i]].due, i)
            for i, s in enumerate(sessions)
            if i not in active and cursor[i] < 6 and s[cursor[i]].due <= now
        )
        cap = 4 if active and ms > 85 and not bulk else min(limit, capacity)
        if waiting and r.get("stagger") and cursor[waiting[0][1]] % 2 == 0:
            cap = min(cap, width // 2)
        if reserve and waiting:
            # A pack reserved before the previous decode may be smaller
            # than the current queue. Enforce oldest-first and full use
            # of slots for requests already waiting at the previous tick.
            actual = sum(t.begin == tick for s in sessions for t in s)
            prior = r["trace"][tick - 2][0] if tick > 1 else now
            assert (
                max(1, min(cap, sum(due <= prior for due, _ in waiting)))
                <= actual
                <= cap
            )
            cap = actual
        entering = waiting[:cap]
        if entering:
            packs[len(entering) - 1] += 1
            interleaved += bool(active)
        for _, i in entering:
            t = sessions[i][cursor[i]]
            assert (
                t.begin == tick
                and now <= t.admit < t.first <= t.done <= r["seconds"] + 1e-6
            )
            if tick < len(r["trace"]):
                assert t.first <= r["trace"][tick][0]
            assert t.end == tick + t.steps - 1 and 1 <= t.steps <= (
                24 if cursor[i] % 2 else 10
            )
            assert t.steps <= t.emitted <= 2 * t.steps
            assert t.worker == int(
                r["arm"] == "aneLive" or (r["arm"] == "aneLiveRoute" and ms >= 100)
            )
            if cursor[i] % 2:
                returns.append(t.first - t.due)
            if i in cold:
                reads += 1
                ahead += cold.pop(i)
            active[i] = t
        assert active
        mixed += len({t.worker for t in active.values()}) == 2
        for g in range(1 if merged else 2):
            for spec in (False, True):
                ids = sorted(
                    i % decode_width
                    for i, t in active.items()
                    if i // decode_width == g
                    and bool(t.worker or r["arm"] == "metalLive") == spec
                )
                if ids:
                    sizes[len(ids) - 1] += 1
                    if spec:
                        calls += 1
                        holes += sum(lane != j for j, lane in enumerate(ids))
        for i, t in list(active.items()):
            if t.end != tick:
                continue
            assert now <= t.done
            if tick < len(r["trace"]):
                assert t.done <= r["trace"][tick][0]
            del active[i]
            cursor[i] += 1
            if cursor[i] < 6:
                next_turn = sessions[i][cursor[i]]
                assert (
                    abs(next_turn.due - t.done - (0.150 if cursor[i] % 2 else 0)) < 2e-8
                )
                assert next_turn.begin > tick
                early += any(
                    j // width == i // width
                    and j != i
                    and peer[cursor[i] - 1].begin
                    < next_turn.begin
                    <= peer[cursor[i] - 1].end
                    for j, peer in enumerate(sessions)
                )
        for g in range(2):
            idle = sorted(
                (sessions[i][k - 1].done, i)
                for i, k in enumerate(cursor)
                if i // width == g and k % 2 and i not in active and i not in cold
            )
            while len(idle) > r["keep"]:
                _, i = idle.pop(0)
                cold[i] = not any(v for j, v in cold.items() if j // width == g)
    assert all(k == 6 for k in cursor) and not active and not cold
    assert (reads, ahead) == (r["reads"], r["ahead"])
    assert packs == r["packs"] and sizes == r["sizes"]
    assert (calls, holes, mixed, interleaved) == (
        r["calls"],
        r["remapped"],
        r["mixed"],
        r["interleaved"],
    )
    assert sum((i + 1) * n for i, n in enumerate(sizes)) == r["rounds"] * r["c"]
    assert sum(t.emitted for s in sessions for t in s) == r["tokens"]
    assert sum(t.steps for s in sessions for t in s) == r["tokens"] - r["accepted"]
    returns.sort()
    worker_rows = sum(t.worker * t.steps for s in sessions for t in s)
    assert 0 <= worker_rows <= calls * width
    assert all(s[0].due == 0 for s in sessions)
    assert r["packs4"] == packs[3] and r["packs8"] == packs[7]
    return {
        "early": early,
        "max_queue_restore": max(t.admit - t.due for s in sessions for t in s[1::2]),
        "worker_fill": worker_rows / (calls * width) if worker_rows else None,
        "worker_turns": sum(t.worker for s in sessions for t in s),
        "p50_return": returns[math.ceil(len(returns) * 0.5) - 1],
        "p95_return": returns[math.ceil(len(returns) * 0.95) - 1],
        "max_return": max(returns),
        "max_gap": max(t.gap for s in sessions for t in s),
    }


def report(d):
    for width, arms in RUNS.items():
        ref = None
        for arm in arms:
            r = json.loads((d / f"jobs-8192-{width}-{arm}.json").read_text())
            lines = [
                tuple(bytes.fromhex(x).partition(b"\n")[0].strip() for x in pair[1:])
                for pair in r["outputs"]
            ]
            if ref is None:
                ref = lines
            r["different_lines"] = sum(a != b for a, b in zip(lines, ref, strict=True))
            r["arm"] = arm
            assert (
                r["context"] == 8192 and r["c"] == 2 * width and r["keep"] == width - 2
            )
            score(r)
            if "turns" in r:
                r.update(replay(r))
            else:
                r["worker_turns"] = sum(l["mask"].bit_count() for l in r["lanes"])
                r["max_return"] = max(l["return"] for l in r["lanes"])
                r["max_gap"] = max(l["gap"] for l in r["lanes"])
                check_group(
                    dict(r, arm="plainFlow" if arm == "plainGroup" else "aneDynamic")
                )
            yield r


if __name__ == "__main__":
    print(json.dumps(list(report(Path(sys.argv[1]))), indent=2))
