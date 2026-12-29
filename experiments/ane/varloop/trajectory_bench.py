"""Benchmark the same fresh requests with each controller."""

import json
import sys

import mlx.core as mx
import numpy as np
from pair_policy import route
from policy import Engine
from serve import generate
from sweep import encode, score
from tasks import ROOT, model
from trajectory import rows
from trajectory_live import adaptive, check


def main(bits, trial):
    bot = model(bits)
    tests = rows()[256 + trial * 96 : 352 + trial * 96]
    assert len(tests) == 96
    engines = {}
    if bits == 4:
        errors = check(bot)
        (ROOT / f"resume{trial}.json").write_text(json.dumps(errors) + "\n")
        assets = {"coach": "coach", "control": "control"}
        modes = [2, "coach", 3, "control"]
    else:
        assets = {"individual": "student", "packed": "pair"}
        modes = [3, "individual", 2, "packed"]
    try:
        for k, v in assets.items():
            engines[k] = Engine(v + ".aimodel")
            engines[k](np.zeros((32, 9216), np.float32))
        generate(bot, None, encode(bot, rows()[:4]), 3)
        path = ROOT / f"bench{bits}_{trial}.jsonl"
        done = set()
        if path.exists():
            done = {
                (r["offset"], r["n"], r["mode"])
                for r in map(json.loads, path.read_text().splitlines())
            }
        with path.open("a") as f:
            for j, (start, n) in enumerate(
                [
                    (0, 32),
                    (32, 32),
                    (64, 32),
                    (0, 16),
                    (32, 16),
                    (64, 16),
                    (0, 8),
                    (32, 8),
                    (64, 8),
                ]
            ):
                tasks = tests[start : start + n]
                ids = encode(bot, tasks)
                assert all(64 < z.shape[1] <= 1024 for z in ids)
                for mode in np.random.default_rng(931 + j).permutation(len(modes)):
                    m = modes[mode]
                    if (start, n, m) in done:
                        continue
                    mx.reset_peak_memory()
                    if m in ("coach", "control"):
                        outputs, stats = adaptive(bot, engines[m], ids, m)
                    else:
                        outputs, stats = generate(
                            bot,
                            engines.get(m),
                            ids,
                            m,
                            router=route if m == "packed" else None,
                        )
                    outcomes = [
                        score(bot, z, t) for z, t in zip(outputs, tasks, strict=True)
                    ]
                    stats.update(
                        bits=bits,
                        n=n,
                        offset=start,
                        correct=sum(outcomes),
                        outcomes=outcomes,
                        peak_gb=mx.get_peak_memory() / 1e9,
                    )
                    print(json.dumps(stats), file=f, flush=True)
                    print(
                        start,
                        n,
                        m,
                        stats["correct"],
                        stats["passes"].count(3),
                        round(stats["wall"], 3),
                        flush=True,
                    )
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
