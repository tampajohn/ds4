"""Live, closed-batch test on new source groups after the students are frozen."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from mixed_trial import run
from policy import Engine
from pool_data import STORE, TEST, TRAIN, VAL, read
from sweep import encode, score
from tasks import model


def main():
    assert (STORE / "fit.json").exists()
    bot = model(4)
    rows = read()
    holdout = rows[TRAIN + VAL :]
    assert len(holdout) == TEST
    engines = {}
    try:
        for name in ("small", "scaled", "temporal", "sequence"):
            asset = (
                "sequence.aimodel" if name == "sequence" else f"pool1/{name}.aimodel"
            )
            engines[name] = Engine(asset)
            engines[name](np.zeros((32, 9216), np.float32))
        path = STORE / "live.jsonl"
        done = set()
        if path.exists():
            done = {
                (r["offset"], r["mode"])
                for r in map(json.loads, path.read_text().splitlines())
            }
        with ThreadPoolExecutor(max_workers=1) as pool, path.open("a") as f:
            run(bot, encode(bot, rows[:4]), None, 2, 0, pool, answer_limit=64)
            for offset in (0, 128, 32, 160, 64, 192, 96, 224):
                group = holdout[offset : offset + 32]
                ids = encode(bot, group)
                assert all(64 < z.shape[1] <= 1024 for z in ids)
                assert len({r["source"] for r in group}) == 1
                modes = [2, 3, "shuffle", *engines]
                seed = 1817 + offset
                for i in np.random.default_rng(seed).permutation(len(modes)):
                    mode = modes[i]
                    if (offset, mode) in done:
                        continue
                    outputs, stats = run(
                        bot,
                        ids,
                        engines.get(mode),
                        mode,
                        seed + 1,
                        pool,
                        answer_limit=64,
                    )
                    outcomes = [
                        score(bot, z, t) for z, t in zip(outputs, group, strict=True)
                    ]
                    stats.update(
                        mode=mode,
                        offset=offset,
                        source=group[0]["source"],
                        outcomes=outcomes,
                        correct=sum(outcomes),
                    )
                    print(json.dumps(stats), file=f, flush=True)
                    print(
                        offset, mode, sum(outcomes), round(stats["wall"], 3), flush=True
                    )
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    main()
