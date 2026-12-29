"""Rank versus matched arbitrary allocations, with a single shared decode batch."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from inkling2_mini.generate import _cache_arrays
from inkling2_mini.model import CacheList
from mixed import decode, forward
from policy import Engine
from sweep import encode, score
from tasks import ROOT, model
from trajectory import rows
from trajectory_live import adaptive, finish, pause
from trajectory_policy import gain


class Observer:
    """Append live token features and queue one prediction while MLX advances."""

    def __init__(self, executor, engine, features):
        self.executor = executor
        self.engine = engine
        self.history = features.reshape(-1, 3, 16, 192).copy()
        self.queue = []
        self.replies = []

    def enqueue(self, active, path):
        value = (
            mx.stack(path, axis=1)
            .reshape(len(active), 3, 12, 192)
            .astype(mx.float32)
            .mean(2)
        )
        mx.async_eval(value)
        self.queue.append((active, value))

    def send(self):
        active, value = self.queue.pop(0)
        self.history[active, :, :-1] = self.history[active, :, 1:]
        self.history[active, :, -1] = np.asarray(value)
        x = self.history[active].reshape(len(active), -1)
        self.replies.append((active, self.executor.submit(self.engine, x)))

    def drain(self):
        values = []
        for active, future in self.replies:
            logits = future.result().reshape(-1, 16, 12)[:, :, :3].mean(1)
            values.append([active, list(map(gain, logits))])
        return values


def allocation(mode, gains, seed):
    n = len(gains)
    if isinstance(mode, int):
        return [mode] * n
    if mode == "shuffle":
        order = np.random.default_rng(seed).permutation(n).tolist()
    else:
        order = sorted(range(n), key=lambda i: -gains[i])
    deep = set(order[: n // 2])
    return [3 if i in deep else 2 for i in range(n)]


def rank(logits):
    return allocation("coach", list(map(gain, logits)), 0)


def run(
    bot,
    ids,
    engine,
    mode,
    seed,
    pool,
    *,
    hindsight=None,
    answer_limit=None,
    native_stop=False,
    budget=None,
    queued=False,
):
    begin = time.perf_counter()
    states = []
    work = []
    # Pipeline the first groups through Core AI while preparing subsequent groups.
    for i in range(0, len(ids), 8):
        chunk = [pause(bot, z, queued=queued) for z in ids[i : i + 8]]
        if queued:
            mx.synchronize()
        states += chunk
        if engine is not None:
            x = np.asarray(mx.stack([s[-1] for s in chunk]))
            work.append((x, pool.submit(engine, x)))
    wait = time.perf_counter()
    gains = []
    observer = None
    specialists = []
    if work:
        raw = np.concatenate([f.result() for _, f in work])
        if mode in ("specialist", "specialist6", "transfer", "convergence", "adaptive"):
            gains = (-raw[:, 3] if mode == "convergence" else raw[:, 0]).tolist()
            specialists = raw[:, 1:4].tolist()
        else:
            gains = list(map(gain, raw.reshape(-1, 16, 12)[:, :, :3].mean(1)))
        if mode == "observe":
            observer = Observer(pool, engine, np.concatenate([x for x, _ in work]))
    if mode == "hindsight":
        assert hindsight is not None and engine is None
        gains = hindsight
    if (mode == "adaptive") != (budget is not None) or (budget and not work):
        raise ValueError("adaptive mode requires a budget and engine")
    decisions = (
        budget(raw) if budget else allocation(mode, gains or [0] * len(ids), seed)
    )
    stall = time.perf_counter() - wait
    prepared = []
    for state, p in zip(states, decisions, strict=True):
        cache = bot.model.make_cache(passes=p)
        logits, _ = finish(bot, state, cache)
        (mx.async_eval if queued else mx.eval)(logits, _cache_arrays(cache))
        prepared.append((logits, cache))
        # Limit queued work and include the final drain in prefill time.
        if queued and (len(prepared) % 8 == 0 or len(prepared) == len(ids)):
            mx.synchronize()
    start = time.perf_counter()
    outputs = decode(
        bot,
        prepared,
        decisions,
        observer=observer,
        max_tokens=answer_limit or 32,
        stop_at_answer=answer_limit is not None and not native_stop,
    )
    mx.synchronize()
    stream = observer.drain() if observer else []
    end = time.perf_counter()
    return outputs, {
        "gains": gains,
        **(budget.stats if budget else {}),
        "specialists": specialists,
        "passes": decisions,
        "wall": end - begin,
        "decode_s": end - start,
        "wait_s": stall,
        "updates": stream,
        "tokens": sum(map(len, outputs)),
    }


def verify(bot):
    # Keep full-width reference batches so the padding and token positions match.
    ids = encode(bot, rows()[:8])
    data = {}
    for p in (2, 3):
        for i, z in enumerate(ids):
            cache = bot.model.make_cache(passes=p)
            logits, _ = bot._prefill(bot.model.embed(z), cache, 1024, None)
            data[p, i] = (logits, cache)

    def merge(group):
        stacks = [data[key][1] for key in group]
        return [
            CacheList.merge([c[j] for c in stacks if j < len(c)])
            for j in range(max(map(len, stacks)))
        ]

    a = [(3, i) for i in range(8)]
    b = [(2, i) for i in range(8)]
    m = merge(a[:4] + b[4:])
    l, r = merge(a), merge(b)
    s1, s2 = merge(a[:4]), merge(b[4:])
    t = mx.concatenate([mx.argmax(data[key][0], axis=-1) for key in a]).astype(mx.int32)
    lm = bot.model.language_model
    diffs = {"mixed": [], "serial": []}
    for _ in range(4):
        y, _ = forward(bot, t, m, 4)
        ref = mx.concatenate([lm(t, cache=l)[:4], lm(t, cache=r)[4:]])
        split = mx.concatenate([lm(t[:4], cache=s1), lm(t[4:], cache=s2)])
        for key, v in [("mixed", y), ("serial", split)]:
            diffs[key].append(
                [
                    float(mx.max(mx.abs(v - ref)).item()),
                    int(mx.sum(mx.argmax(v, -1) != mx.argmax(ref, -1)).item()),
                ]
            )
        t = mx.argmax(ref, axis=-1).astype(mx.int32)
    return diffs


def main():
    bot = model(4)
    diff = verify(bot)
    print("mixed verification", diff, flush=True)
    assert not any(t for _, t in diff["mixed"]) and all(
        v < 0.25 for v, _ in diff["mixed"]
    )
    (ROOT / "mixed_check.json").write_text(json.dumps(diff) + "\n")
    tests = rows()[352:448]
    assert len(tests) == 96
    engines = {}
    try:
        for key in ("coach", "control"):
            engines[key] = Engine(key + ".aimodel")
            engines[key](np.zeros((32, 9216), np.float32))
        path = ROOT / "mixed.jsonl"
        done = set()
        if path.exists():
            done = {
                (r["offset"], r["mode"])
                for r in map(json.loads, path.read_text().splitlines())
            }
        with ThreadPoolExecutor(max_workers=1) as pool, path.open("a") as f:
            for offset in (0, 32, 64):
                group = tests[offset : offset + 32]
                ids = encode(bot, group)
                modes = [2, 3, "shuffle", "control", "coach", "observe", "serial"]
                seed = 2241 + offset
                for index in np.random.default_rng(seed + 1).permutation(len(modes)):
                    m = modes[index]
                    if (offset, m) in done:
                        continue
                    engine = engines.get("coach" if m == "observe" else m)
                    if m == "serial":
                        outputs, stats = adaptive(
                            bot, engines["coach"], ids, m, policy=rank
                        )
                        stats.update(
                            updates=[], gains=list(map(gain, stats.pop("logits")))
                        )
                    else:
                        outputs, stats = run(bot, ids, engine, m, seed, pool)
                    outcomes = [
                        score(bot, z, t) for z, t in zip(outputs, group, strict=True)
                    ]
                    stats.update(
                        mode=m, offset=offset, correct=sum(outcomes), outcomes=outcomes
                    )
                    print(json.dumps(stats), file=f, flush=True)
                    print(
                        offset,
                        m,
                        sum(outcomes),
                        round(stats["wall"], 3),
                        round(stats["decode_s"], 3),
                        len(stats["updates"]),
                        flush=True,
                    )
    finally:
        for engine in engines.values():
            engine.close()


if __name__ == "__main__":
    main()
