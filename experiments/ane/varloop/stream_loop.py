"""Continuous refill with irreversible per-token retirement of pass three."""

import time

import mlx.core as mx
import numpy as np
from inkling2_mini.generate import _cache_arrays
from inkling2_mini.model import CacheList
from mixed import forward
from trajectory_live import finish, pause


def admit(bot, ids, engine):
    states = []
    scores = [0.0] * len(ids)
    history = None
    if engine:
        states = [pause(bot, x, queued=True) for x in ids]
        history = np.asarray(mx.stack([s[-1] for s in states])).copy()
        scores = engine(history)[:, 0].tolist()
    first = []
    caches = []
    for j, x in enumerate(ids):
        cache = bot.model.make_cache(passes=2 if 0.9 <= scores[j] <= 1 else 3)
        logits, _ = (
            finish(bot, states[j], cache)
            if engine
            else bot._prefill(bot.model.embed(x), cache, 1024, None)
        )
        token = mx.argmax(logits, axis=-1).reshape(-1)
        mx.async_eval(token, _cache_arrays(cache))
        first.append(token)
        caches.append(cache)
    return mx.concatenate(first).tolist(), caches, history, scores


def append(cache, new):
    # All shared slots use the same permutation. Extra slots already contain
    # just the deep rows, in previous-then-new order.
    for j in range(max(map(len, new))):
        incoming = CacheList.merge([c[j] for c in new if j < len(c)])
        if j < len(cache):
            cache[j].extend(incoming)
        else:
            cache.append(incoming)


def select(cache, indices, deep_indices):
    if not indices:
        cache.clear()
        return
    index = mx.array(indices)
    for slot in cache[:36]:
        slot.filter(index)
    if not deep_indices:
        del cache[36:]
    else:
        idx = mx.array(deep_indices)
        for slot in cache[36:]:
            slot.filter(idx)


def stream(bot, ids, c, mode, engine=None):
    assert mode in ("stock", "fixed", "token") and (mode == "stock") == (engine is None)
    begin = time.perf_counter()
    outputs = [[] for _ in ids]
    history = np.zeros((len(ids), 3, 16, 192), np.float32)
    active = []
    cache = []
    deep = set()
    scores = []
    events = []
    occupancy = []
    refills = 0
    calls = 0
    next_id = 0
    while next_id < len(ids) or active:
        if len(active) < c and next_id < len(ids):
            new = list(range(next_id, min(len(ids), next_id + c - len(active))))
            next_id += len(new)
            refills += int(bool(active))
            tokens, caches, h, s = admit(bot, [ids[i] for i in new], engine)
            scores.extend(s)
            if engine:
                calls += 1
                history[new] = h.reshape(-1, 3, 16, 192)
            rows = []
            for i, t, k in zip(new, tokens, caches, strict=True):
                outputs[i].append(t)
                if t == bot.eos_id:
                    continue
                if len(k) == 48:
                    deep.add(i)
                active.append(i)
                rows.append(k)
            if rows:
                append(cache, rows)
                order = sorted(range(len(active)), key=lambda j: active[j] not in deep)
                if order != list(range(len(active))):
                    idx = mx.array(order)
                    for slot in cache[:36]:
                        slot.filter(idx)
                    active = [active[j] for j in order]
        if not active:
            continue
        n = len(deep)
        occupancy.append((len(active), n))
        x = mx.array([[outputs[i][-1]] for i in active], mx.int32)
        watch = mode == "token" and n > 0
        if mode == "stock":
            logits = bot.model.language_model(x, cache=cache)
        else:
            logits, path = forward(bot, x, cache, n, watch)
        y = mx.argmax(logits, axis=-1).reshape(-1)
        mx.async_eval(y)
        if watch:
            z = (
                mx.stack(path, axis=1)[:n]
                .reshape(n, 3, 12, 192)
                .astype(mx.float32)
                .mean(2)
            )
            mx.async_eval(z)
        for i, t in zip(active, y.tolist(), strict=True):
            outputs[i].append(t)
        keep = [
            j
            for j, i in enumerate(active)
            if outputs[i][-1] != bot.eos_id and len(outputs[i]) < 64
        ]
        if watch:
            group = active[:n]
            history[group, :, :-1] = history[group, :, 1:]
            history[group, :, -1] = np.asarray(z)
            live = [active[j] for j in keep if j < n]
            if live:
                calls += 1
                pred = engine(history[live].reshape(len(live), -1))[:, 0]
                for i, p in zip(live, pred.tolist(), strict=True):
                    if 0.825 <= p <= 1:
                        deep.remove(i)
                        events.append([i, len(outputs[i]), p])
        order = sorted(keep, key=lambda j: active[j] not in deep)
        extra = [j for j in order if active[j] in deep]
        if len(order) != len(active) or len(extra) != n:
            select(cache, order, extra)
            active = [active[j] for j in order]
            deep.intersection_update(active)
    mx.synchronize()
    return outputs, {
        "wall": time.perf_counter() - begin,
        "scores": scores,
        "events": events,
        "refills": refills,
        "calls": calls,
        "occupancy": occupancy,
        "lengths": list(map(len, outputs)),
    }
