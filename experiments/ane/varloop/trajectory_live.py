"""Suspend after loop two, predict loop three and resume with intact caches."""

import time
from collections import deque
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from inkling2_mini.generate import _cache_arrays
from inkling2_mini.model import TextModel
from sweep import encode
from trajectory import rows, sketch


def proxy(text, layers):
    return SimpleNamespace(
        layers=layers,
        config=text.config,
        message_query=text.message_query,
        final_input=text.final_input,
        norm=text.norm,
    )


def pause(bot, ids, *, queued=False, defer_last=False):
    text = bot.model.language_model.model
    cache = bot.model.make_cache(passes=2)
    layers = list(text.layers)
    saved = []
    points = []

    class Boundary(Exception):
        pass

    def enter(x, blocks, c):
        x = text.layers[5](x, blocks, c)
        saved.append((x, list(blocks)))
        points.append(sketch(x))
        return x

    def near(x, blocks, c, messages=None):
        points.append(sketch(x))
        if defer_last and len(points) == 3:
            assert c is cache[35] and messages is not None
            saved.append((x, list(blocks), messages))
            raise Boundary
        return text.layers[17](x, blocks, c, messages=messages)

    def stop(x, blocks, c):
        saved.append((x, list(blocks)))
        raise Boundary

    layers[5], layers[17], layers[18] = enter, near, stop
    try:
        TextModel._forward(proxy(text, layers), bot.model.embed(ids), cache, None)
    except Boundary:
        pass
    assert len(points) == 3 and len(saved) == 2
    features = mx.stack(points).reshape(-1)
    (mx.async_eval if queued else mx.eval)(features, _cache_arrays(cache), saved)
    return cache, saved, features


def finish(bot, state, cache, future=None):
    text = bot.model.language_model.model
    old, (start, end), _ = state
    cache[:18] = old[:18]
    cache[24:36] = old[24:36]

    # Map loop two onto the initial loop in a shortened view. The next loop
    # reads the last pass's residuals, and uses the original third KV slots.
    def substitute(i):
        def layer(x, blocks, c, messages=None):
            if messages is not None:
                if i == 17 and future is not None:
                    future.append(sketch(x))
                return text.layers[i](x, blocks, c, messages=messages)
            if i in (5, 17):
                x, history = start if i == 5 else end
                blocks[:] = history
            return x

        return layer

    layers = [substitute(i) for i in range(18)] + list(text.layers)[18:]
    out = TextModel._forward(
        proxy(text, layers), start[0], cache[:24] + cache[36:], None
    )
    return bot.model.language_model.logits(out[:, -1:]), None


def check(bot):
    errors = []
    for ids in encode(bot, rows()[:3]):
        state = pause(bot, ids)
        lm = bot.model.language_model
        for p in (2, 3):
            a = bot.model.make_cache(passes=p)
            b = bot.model.make_cache(passes=p)
            ref, _ = bot._prefill(bot.model.embed(ids), a, 1024, None)
            got, _ = finish(bot, state, b)
            token = mx.argmax(ref, axis=-1).astype(mx.int32)
            diff = [
                float(mx.max(mx.abs(u - v)).item())
                for u, v in [(ref, got), (lm(token, cache=a), lm(token, cache=b))]
            ]
            errors.append(diff)
            assert max(diff) == 0, diff
            # A continuation mutates cache state.
            state = pause(bot, ids)
    return errors


def adaptive(bot, engine, ids, mode, policy=None):
    from trajectory_policy import choose

    begin = time.perf_counter()
    states = [pause(bot, z) for z in ids]
    x = np.asarray(mx.stack([s[-1] for s in states]))
    t = time.perf_counter()
    logits = engine(x).reshape(-1, 16, 12)[:, :, :3].mean(1).tolist()
    choices = (policy or choose)(logits)
    route_s = time.perf_counter() - t
    outputs = [None] * len(ids)
    decode = 0
    for p in sorted(set(choices)):
        bot.passes = p
        group = [i for i, q in enumerate(choices) if q == p]
        queue = deque(states[i] for i in group)

        def resume(h, cache, step, capture, ctx=0, queue=queue):
            assert not ctx and capture is None
            return finish(bot, queue.popleft(), cache)

        bot._prefill = resume
        try:
            tokens, stats = bot.generate_batch_tokens(
                [ids[i] for i in group], temperature=0, max_tokens=32
            )
            assert not queue
        finally:
            del bot._prefill
        decode += stats["gen_s"]
        for i, z in zip(group, tokens, strict=True):
            outputs[i] = z
    mx.synchronize()
    return outputs, {
        "mode": mode,
        "passes": choices,
        "wall": time.perf_counter() - begin,
        "prefix_s": t - begin,
        "route_s": route_s,
        "decode_s": decode,
        "tokens": sum(map(len, outputs)),
        "groups": len(set(choices)),
        "logits": logits,
    }
