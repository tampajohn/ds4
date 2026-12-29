"""Fresh confirmation and measured hindsight headroom. Never expose labels to learned policies."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from mixed_trial import run
from policy import Engine
from sweep import encode, score
from tasks import ROOT, model
from trajectory import rows


def main():
    bot = model(4)
    tests = rows()[448:544]
    assert len(tests) == 96
    engines = {}
    try:
        for key in ("coach", "sequence"):
            engines[key] = Engine(key + ".aimodel")
            engines[key](np.zeros((32, 9216), np.float32))
        path = ROOT / "sequence.jsonl"
        done = {}
        if path.exists():
            done = {
                (r["offset"], r["mode"]): r["outcomes"]
                for r in map(json.loads, path.read_text().splitlines())
            }
        with ThreadPoolExecutor(max_workers=1) as pool, path.open("a") as f:
            run(bot, encode(bot, rows()[:4]), None, 2, 0, pool)
            for offset in (0, 32, 64):
                group = tests[offset : offset + 32]
                ids = encode(bot, group)
                seed = 813 + offset
                modes = [2, 3, "shuffle", "coach", "sequence"]
                for i in [
                    *np.random.default_rng(seed + 1).permutation(len(modes)),
                    len(modes),
                ]:
                    m = (modes + ["hindsight"])[i]
                    if (offset, m) in done:
                        continue
                    labels = None
                    if m == "hindsight":
                        labels = [
                            int(b) - int(a)
                            for a, b in zip(
                                done[offset, 2], done[offset, 3], strict=True
                            )
                        ]
                    outputs, stats = run(
                        bot, ids, engines.get(m), m, seed, pool, hindsight=labels
                    )
                    outcomes = [
                        score(bot, z, t) for z, t in zip(outputs, group, strict=True)
                    ]
                    done[offset, m] = outcomes
                    stats.update(
                        mode=m, offset=offset, correct=sum(outcomes), outcomes=outcomes
                    )
                    print(json.dumps(stats), file=f, flush=True)
                    print(offset, m, sum(outcomes), round(stats["wall"], 3), flush=True)
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    main()
