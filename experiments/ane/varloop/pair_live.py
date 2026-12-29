"""Mirrored live trial on previously unused tasks."""

import json

import numpy as np
from pair_data import split
from pair_policy import gains, schedule
from policy import Engine
from serve import generate
from sweep import encode, score
from tasks import ROOT, model


def main():
    _, tasks = split()
    bot = model()
    ids = encode(bot, tasks)
    pair = Engine("pair.aimodel")
    old = Engine()
    try:
        for worker in (pair, old):
            worker(np.zeros((32, 9216), np.float32))
        generate(bot, pair, encode(bot, split()[0][:4]), 2)
        modes = [2, "free", "individual", "packed", 3]
        with (ROOT / "pair_live.jsonl").open("x") as f:
            for index, n in enumerate([8, 16, 32, 32, 16, 8]):
                for mode in modes if index < 3 else modes[::-1]:
                    values = []

                    def choose(raw, name, values=values):
                        values.extend(gains(raw))
                        return schedule(values, name)

                    routed = mode in ("packed", "free")
                    outputs, stats = generate(
                        bot,
                        pair if routed else old,
                        ids[:n],
                        mode,
                        router=choose if routed else None,
                    )
                    outcomes = [
                        score(bot, z, t)
                        for z, t in zip(outputs, tasks[:n], strict=True)
                    ]
                    stats.update(gain=values, outcomes=outcomes, correct=sum(outcomes))
                    print(json.dumps(stats), file=f, flush=True)
                    print(
                        n,
                        mode,
                        stats["correct"],
                        stats["groups"],
                        stats["passes"].count(3),
                        round(stats["wall"], 2),
                        flush=True,
                    )
    finally:
        pair.close()
        old.close()


if __name__ == "__main__":
    main()
