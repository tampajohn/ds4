"""Matched fixed-batch ablations on previously used prompts."""

import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from budget import baseline, depths
from budget_data import fresh
from budget_pressure import Probe, load
from mixed_trial import run
from policy import Engine
from specialist_bench import native
from sweep import encode, score
from tasks import ROOT, digest, model


class Exit:
    def __init__(self, probe, idle):
        self.probe = probe
        self.idle = idle

    def __call__(self, raw):
        ratio = self.probe.sample(27) / self.idle if self.probe else 1
        cutoff = 0.825 if ratio >= 1.75 else 0.9
        self.stats = {"ratio": ratio, "cutoff": cutoff}
        return depths(raw[:, 0].tolist(), cutoff)


def main():
    tasks = fresh(448)[:32]
    bot = model(6)
    ids = encode(bot, tasks)
    engines = {}
    rng = random.Random(733)
    try:
        for unit in ["cpu", "gpu", "ane"]:
            engines[unit] = Engine("safety/model.aimodel", unit)
            engines[unit](np.zeros((8, 9216), np.float32))
        native(bot, ids[:4], 6)
        probe = Probe()
        idle = baseline(probe)
        with (
            ThreadPoolExecutor(1) as pool,
            (ROOT / "safety/pilot.jsonl").open("w") as f,
        ):
            for c in [8, 16]:
                for i in range(0, 32, c):
                    batch = ids[i : i + c]
                    for busy in [bool(i // c % 2), not (i // c % 2)]:
                        modes = ["stock", "ane", "dynamic", "gpu", "cpu"]
                        rng.shuffle(modes)
                        with load(busy):
                            for m in modes:
                                if m == "stock":
                                    out, r = native(bot, batch, 6)
                                else:
                                    gate = Exit(probe if m == "dynamic" else None, idle)
                                    out, r = run(
                                        bot,
                                        batch,
                                        engines.get(m, engines["ane"]),
                                        "adaptive",
                                        0,
                                        pool,
                                        answer_limit=64,
                                        native_stop=True,
                                        queued=True,
                                        budget=gate,
                                    )
                                group = tasks[i : i + c]
                                labels = [
                                    score(bot, z, t)
                                    for z, t in zip(out, group, strict=True)
                                ]
                                r.update(
                                    c=c,
                                    start=i,
                                    busy=busy,
                                    mode=m,
                                    outcomes=labels,
                                    correct=sum(labels),
                                    task_hash=digest("|".join(t["id"] for t in group)),
                                )
                                print(json.dumps(r), file=f, flush=True)
                                print(
                                    c,
                                    i,
                                    busy,
                                    m,
                                    sum(labels),
                                    round(r["wall"], 2),
                                    r["passes"].count(2),
                                )
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    main()
