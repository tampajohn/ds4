"""Native batch controls and mixed routing using the same EOS, tasks and cap."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from mixed_trial import run
from policy import Engine
from specialist_data import holdout
from sweep import encode, score
from tasks import ROOT, digest, model


def native(bot, ids, bits):
    begin = time.perf_counter()
    tokens, metrics = bot.generate_batch_tokens(ids, max_tokens=64, temperature=0)
    mx.synchronize()
    return tokens, {
        "wall": time.perf_counter() - begin,
        "decode_s": metrics["gen_s"],
        "tokens": sum(map(len, tokens)),
        "passes": [3] * len(ids),
        "gains": [],
        "wait_s": 0.0,
    }


def main(bits, repeat=False, matched=False):
    assert bits in (4, 6) and (not repeat or bits == 6)
    folder = ROOT / ("specialist6" if matched else "specialist")
    folder.mkdir(exist_ok=True)
    group = holdout()
    if matched:
        assert not repeat
        group = holdout(exclude=group)
    bot = model(bits)
    assert bot.passes == 3
    ids = encode(bot, group)
    print(
        "tokens", min(z.shape[1] for z in ids), max(z.shape[1] for z in ids), bot.eos_id
    )
    assert all(64 < z.shape[1] <= 1024 for z in ids)
    path = folder / ("repeat6.jsonl" if repeat else f"live{bits}.jsonl")
    done = set()
    if path.exists():
        done = {
            (r["offset"], r["mode"])
            for r in map(json.loads, path.read_text().splitlines())
        }
    engines = {}
    modes = ["stock" + str(bits)]
    try:
        if matched:
            modes.extend(
                ["specialist"]
                if bits == 4
                else [2, 3, "shuffle", "transfer", "convergence", "specialist6"]
            )
            for name in modes:
                if name in ("specialist", "transfer", "convergence", "specialist6"):
                    asset = (
                        "specialist"
                        if name in ("specialist", "transfer")
                        else "specialist6"
                    )
                    engines[name] = Engine(asset + "/model.aimodel")
                    engines[name](np.zeros((32, 9216), np.float32))
        elif bits == 4:
            for mode in ("scaled", "temporal", "specialist"):
                engines[mode] = Engine(
                    "specialist/model.aimodel"
                    if mode == "specialist"
                    else "pool1/" + mode + ".aimodel"
                )
                engines[mode](np.zeros((32, 9216), np.float32))
            modes.extend([2, 3, "shuffle", *engines])
        native(bot, ids[:4], bits)
        with ThreadPoolExecutor(max_workers=1) as pool, path.open("a") as f:
            for start in (0, 128, 32, 160, 64, 192, 96, 224):
                tasks = group[start : start + 32]
                batch = ids[start : start + 32]
                for index in np.random.default_rng(909 + start).permutation(len(modes)):
                    m = modes[index]
                    if (start, m) in done:
                        continue
                    if str(m).startswith("stock"):
                        outputs, stats = native(bot, batch, bits)
                    else:
                        outputs, stats = run(
                            bot,
                            batch,
                            engines.get(m),
                            m,
                            1003 + start,
                            pool,
                            answer_limit=64,
                            native_stop=True,
                        )
                    labels = [
                        score(bot, z, r) for z, r in zip(outputs, tasks, strict=True)
                    ]
                    stats.update(
                        dense_bits=bits,
                        mode=m,
                        source=tasks[0]["source"],
                        offset=start,
                        correct=sum(labels),
                        outcomes=labels,
                        task_hash=digest("|".join(t["id"] for t in tasks)),
                        eos=bot.eos_id,
                    )
                    print(json.dumps(stats), file=f, flush=True)
                    print(start, m, sum(labels), round(stats["wall"], 3), flush=True)
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    main(int(sys.argv[1]), "--repeat" in sys.argv, "--matched" in sys.argv)
