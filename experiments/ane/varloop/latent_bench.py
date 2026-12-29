"""Paired fresh PyX queues at two batch sizes."""

import argparse
import json
import random

from budget_data import latent_set
from latent_live import run, verify
from policy import Engine
from pool_data import read
from specialist_bench import native
from sweep import encode, score
from tasks import ROOT, digest, model


def main(stress, midpoint):
    root = ROOT / "latent"
    data = root / "tasks.json"
    if not data.exists():
        data.write_text(json.dumps(latent_set()))
    tasks = json.loads(data.read_text())
    assert len(tasks) == 192
    path = root / (
        "midpoint.jsonl" if midpoint else "stress.jsonl" if stress else "live.jsonl"
    )
    done = (
        {
            (r["c"], r["offset"], r["mode"])
            for r in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    bot = model(6)
    ids = encode(bot, tasks)
    print("lengths", min(z.shape[1] for z in ids), max(z.shape[1] for z in ids))
    assert all(64 < z.shape[1] <= 1024 for z in ids)
    warm = encode(bot, read()[4096:4104])
    checks = verify(bot, warm[:2])
    print(checks)
    (root / "check.json").write_text(json.dumps(checks, indent=2) + "\n")
    engines = {}
    try:
        engines["safety"] = Engine("latent/control.aimodel", width=3264)
        native(bot, warm, 6)
        for m in ("safety", "decision", "latent"):
            print("loading", m)
            if m != "safety":
                engines[m] = Engine("latent/" + m + ".aimodel", width=3264)
            run(bot, warm, engines[m], 1 if m == "latent" else 0)
        with path.open("a") as f:
            for block in range(0, 192, 16):
                for c in (8, 16) if block % 32 == 0 else (16, 8):
                    for offset in range(block, block + 16, c):
                        batch = ids[offset : offset + c]
                        group = tasks[offset : offset + c]
                        modes = ["stock", "safety", "decision", "latent", "lift"]
                        if stress:
                            modes = ["stock", "safety", "random", "latent", "lift"]
                        random.Random(
                            (891 if stress else 411) + c * 1000 + offset
                        ).shuffle(modes)
                        if midpoint:
                            # All six orders repeated equally within each concurrency.
                            import itertools

                            modes = list(
                                itertools.permutations(("stock", "latent", "safety"))
                            )[offset // c % 6]
                        for m in modes:
                            if (c, offset, m) in done:
                                continue
                            if m == "stock":
                                outputs, r = native(bot, batch, 6)
                            else:
                                outputs, r = run(
                                    bot,
                                    batch,
                                    engines["latent" if m in ("lift", "random") else m],
                                    1 if m == "lift" else 0,
                                    eighths=3
                                    if midpoint
                                    else 4
                                    if stress and m != "random"
                                    else 2,
                                    shuffle_seed=921 + c * 1000 + offset
                                    if m == "random"
                                    else None,
                                )
                            labels = [
                                score(bot, o, t)
                                for o, t in zip(outputs, group, strict=True)
                            ]
                            r.update(
                                mode=m,
                                c=c,
                                offset=offset,
                                correct=sum(labels),
                                outcomes=labels,
                                task_hash=digest("|".join(t["id"] for t in group)),
                            )
                            print(json.dumps(r), file=f, flush=True)
                            print(c, offset, m, sum(labels), round(r["wall"], 3))
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stress", action="store_true")
    group.add_argument("--midpoint", action="store_true")
    main(**vars(parser.parse_args()))
