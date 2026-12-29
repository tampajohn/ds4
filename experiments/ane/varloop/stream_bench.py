"""Matched six-bit continuous service with a finite backlog."""

import json
import random

import numpy as np
from budget_data import stream_set
from policy import Engine
from pool_data import read
from specialist_bench import native
from stream_loop import stream
from sweep import encode, score
from tasks import ROOT, digest, model


def main():
    folder = ROOT / "safety"
    path = folder / "stream.jsonl"
    done = (
        {
            (r["offset"], r["mode"])
            for r in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    group = stream_set()
    bot = model(6)
    ids = encode(bot, group)
    print("lengths", min(z.shape[1] for z in ids), max(z.shape[1] for z in ids))
    assert all(64 < z.shape[1] <= 1024 for z in ids)
    engine = Engine("safety/model.aimodel")
    try:
        engine(np.zeros((8, 9216), np.float32))
        warm = encode(bot, read()[4096:4120])
        ref, _ = native(bot, warm[:8], 6)
        trial, _ = stream(bot, warm[:8], 8, "stock")
        assert trial == ref
        for m in ["stock", "fixed", "token"]:
            out, r = stream(bot, warm, 8, m, None if m == "stock" else engine)
            print("warm", m, r["refills"], len(r["events"]), r["wall"])
        with path.open("a") as f:
            for start in range(0, 1024, 64):
                c = 8 if (start // 64) % 2 == 0 else 16
                tasks = group[start : start + 64]
                modes = ["stock", "fixed", "token"]
                random.Random(109 + start).shuffle(modes)
                for m in modes:
                    if (start, m) in done:
                        continue
                    out, r = stream(
                        bot,
                        ids[start : start + 64],
                        c,
                        m,
                        None if m == "stock" else engine,
                    )
                    labels = [score(bot, z, t) for z, t in zip(out, tasks, strict=True)]
                    r.update(
                        mode=m,
                        c=c,
                        offset=start,
                        outcomes=labels,
                        correct=sum(labels),
                        task_hash=digest("|".join(t["id"] for t in tasks)),
                    )
                    print(json.dumps(r), file=f, flush=True)
                    print(
                        start,
                        c,
                        m,
                        sum(labels),
                        round(r["wall"], 2),
                        r["refills"],
                        len(r["events"]),
                    )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
