"""Rank at matched budgets, optionally lift a predicted sketch into the GPU residual."""

import random
import time

import mlx.core as mx
import numpy as np
from inkling2_mini.generate import _cache_arrays
from mixed import decode
from trajectory_live import finish, pause


def resume(bot, state, p, delta=None):
    old, (start, (x, blocks, messages)), features = state
    if delta is not None:
        assert p == 2 and x.shape[-1] == 2304 and x.shape[1] > 64
        # Minimum-norm lift through the 12-way group average. Keep within-group
        # deviations and leave every unsampled prompt position unchanged.
        idx = mx.arange(16) * (x.shape[1] - 1) // 15
        correction = mx.tile(mx.array(delta.reshape(16, 192)), (1, 12))
        x = x.at[0, idx].add(correction.astype(x.dtype))
    end = bot.model.language_model.model.layers[17](
        x, blocks, old[35], messages=messages
    )
    cache = bot.model.make_cache(passes=p)
    logits, _ = finish(bot, (old, (start, (end, blocks)), features), cache)
    return logits, cache


def run(bot, ids, engine, scale=0, *, eighths=2, shuffle_seed=None):
    begin = time.perf_counter()
    states = [pause(bot, z, queued=True, defer_last=True) for z in ids]
    inputs = np.asarray(mx.stack([s[-1] for s in states]))
    t = time.perf_counter()
    raw = engine(inputs)
    seconds = time.perf_counter() - t
    assert np.isfinite(raw).all()
    scores = raw[:, 0].tolist()
    assert eighths in (2, 3, 4)
    k = len(ids) * eighths // 8
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    if shuffle_seed is not None:
        order = list(range(len(ids)))
        random.Random(shuffle_seed).shuffle(order)
    shallow = set(order[:k])
    passes = [2 if i in shallow else 3 for i in range(len(ids))]
    ready = []
    for i, (s, p) in enumerate(zip(states, passes, strict=True)):
        delta = raw[i, 192:] * scale if scale and p == 2 else None
        logits, cache = resume(bot, s, p, delta)
        mx.async_eval(logits, _cache_arrays(cache))
        ready.append((logits, cache))
    mx.synchronize()
    start = time.perf_counter()
    out = decode(bot, ready, passes, max_tokens=64)
    mx.synchronize()
    end = time.perf_counter()
    return out, {
        "wall": end - begin,
        "decode_s": end - start,
        "engine_s": seconds,
        "passes": passes,
        "scores": scores,
        "tokens": sum(map(len, out)),
    }


def verify(bot, ids):
    records = []
    for p in (2, 3):
        for z in ids:
            a = bot.model.make_cache(passes=p)
            ref, _ = bot._prefill(bot.model.embed(z), a, 1024, None)
            got, b = resume(bot, pause(bot, z, defer_last=True), p)
            errors = []
            for j in range(4):
                errors.append(float(mx.max(mx.abs(ref - got)).item()))
                token = mx.argmax(ref, axis=-1).astype(mx.int32)
                if j < 3:
                    ref = bot.model.language_model(token, cache=a)
                    got = bot.model.language_model(token, cache=b)
            assert max(errors) < 1e-4, errors
            records.append({"depth": p, "max_logit_errors": errors})
    return records
