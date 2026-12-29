"""Counterbalanced C32, same engine and prompts at both load levels."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from budget import Budget, baseline
from budget_data import fresh
from budget_pressure import Probe, load
from mixed_trial import run
from policy import Engine
from specialist_bench import native
from sweep import encode, score
from tasks import ROOT, digest, model


def main(queued, guard):
    queued = queued or guard
    path = (
        ROOT
        / "adaptive"
        / ("guard.jsonl" if guard else "queued.jsonl" if queued else "live.jsonl")
    )
    path.parent.mkdir(exist_ok=True)
    done = (
        {
            (r["offset"], r["loaded"], r["mode"])
            for r in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    group = fresh(448 if guard else 192 if queued else 0)
    bot = model(6)
    ids = encode(bot, group)
    print(min(z.shape[1] for z in ids), max(z.shape[1] for z in ids))
    assert bot.passes == 3 and all(64 < z.shape[1] <= 1024 for z in ids)
    engine = Engine("specialist6/model.aimodel")
    try:
        engine(np.zeros((8, 9216), np.float32))
        native(bot, ids[:4], 6)
        probe = Probe()
        budget = Budget(probe, baseline(probe), strict=queued, guard=guard)
        print("idle", budget.idle)
        with ThreadPoolExecutor(max_workers=1) as pool, path.open("a") as f:
            for i, start in enumerate((0, 192, 32, 64, 96, 224, 128, 160)):
                tasks = group[start : start + 32]
                batch = ids[start : start + 32]
                for busy in (bool(i % 2), not i % 2):
                    modes = (
                        ["stock6", "adaptive", 3]
                        if queued
                        else ["stock6", "specialist6", "adaptive", 3]
                    )
                    if guard:
                        modes = ["stock6", "adaptive"]
                        if (i // 2 + busy) % 2:
                            modes.reverse()
                    else:
                        random.Random(901 + start + busy).shuffle(modes)
                    todo = [m for m in modes if (start, busy, m) not in done]
                    if not todo:
                        continue
                    records = []
                    with load(busy):
                        for mode in todo:
                            outputs, stats = (
                                native(bot, batch, 6)
                                if mode == "stock6"
                                else run(
                                    bot,
                                    batch,
                                    engine if mode != 3 else None,
                                    mode,
                                    0,
                                    pool,
                                    answer_limit=64,
                                    native_stop=True,
                                    queued=queued,
                                    budget=budget if mode == "adaptive" else None,
                                )
                            )
                            labels = [
                                score(bot, z, r)
                                for z, r in zip(outputs, tasks, strict=True)
                            ]
                            stats.update(
                                dense_bits=6,
                                guard=guard and mode == "adaptive",
                                queued=queued and mode != "stock6",
                                mode=mode,
                                source=tasks[0]["source"],
                                offset=start,
                                loaded=busy,
                                correct=sum(labels),
                                outcomes=labels,
                                task_hash=digest("|".join(t["id"] for t in tasks)),
                                eos=bot.eos_id,
                            )
                            records.append(json.dumps(stats))
                            print(
                                start,
                                busy,
                                mode,
                                sum(labels),
                                round(stats["wall"], 3),
                                stats["passes"].count(2),
                                stats.get("cutoff"),
                            )
                    print("\n".join(records), file=f, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queued", action="store_true")
    parser.add_argument("--guard", action="store_true")
    main(**vars(parser.parse_args()))
