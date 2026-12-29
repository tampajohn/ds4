"""Single decoder batch with an optional third loop on a contiguous subset."""

import mlx.core as mx
from inkling2_mini.model import CacheList, TextModel, depth_kernels
from trajectory_live import proxy


def forward(bot, ids, cache, deep, watch=False):
    lm = bot.model.language_model
    text = lm.model
    x = text.embed(ids)
    n = ids.shape[0]
    assert 0 <= deep <= n and len(cache) == (48 if deep else 36)
    second = []
    path = []
    visit = 0

    def wrap(i):
        def layer(h, blocks, c, messages=None):
            nonlocal visit
            if i == 6:
                visit += 1
            if watch and ((i == 6 and visit == 1) or (i == 17 and visit <= 2)):
                path.append(h)
            if visit == 3 and i < 18:
                if i == 6:
                    h = h[:deep]
                    blocks[:] = [v[:deep] for v in blocks]
                messages = messages[:deep]
            if visit == 3 and i == 18:
                # Mix the two residual histories row by row before the tail.
                prev, history = second
                h = mx.concatenate([h, prev[deep:]])
                blocks[:] = [
                    mx.concatenate([a, b[deep:]])
                    for a, b in zip(blocks, history, strict=True)
                ]
            result = text.layers[i](h, blocks, c, messages=messages)
            if visit == 2 and i == 17 and deep:
                second.extend([result, list(blocks)])
            return result

        return layer

    layers = [wrap(i) for i in range(24)]
    depth_kernels.begin(n)
    try:
        out = TextModel._forward(proxy(text, layers), x, cache, None)
    finally:
        depth_kernels.end()
    return lm.logits(out), path


def decode(bot, prefills, passes, max_tokens=32, observer=None, stop_at_answer=False):
    # All global cache slots use the same row order. The extra slots only
    # contain deep rows. Filtering is stable, preserving the deep prefix.
    stops = {bot.eos_id}
    if stop_at_answer:
        stops.add(bot.ids["<|end_message|>"])
    outputs = [
        [t]
        for t in mx.concatenate(
            [mx.argmax(pair[0], axis=-1).reshape(-1) for pair in prefills]
        ).tolist()
    ]
    active = sorted(
        (i for i, z in enumerate(outputs) if z[0] not in stops),
        key=lambda i: -passes[i],
    )
    if not active or max_tokens == 1:
        return outputs
    count = sum(passes[i] == 3 for i in active)
    cache = [
        CacheList.merge(
            [prefills[r][1][j] for r in (active if j < 36 else active[:count])]
        )
        for j in range(48 if count else 36)
    ]
    ids = mx.array([[outputs[r][0]] for r in active], mx.int32)

    def step(z):
        logits, path = forward(bot, z, cache, count, observer is not None)
        if observer is not None:
            observer.enqueue(active, path)
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    pending = step(ids)
    mx.async_eval(pending)
    for j in range(1, max_tokens):
        if j + 1 < max_tokens:
            following = step(pending)
            mx.async_eval(following)
        if observer is not None:
            observer.send()
        keep = []
        for k, (r, token) in enumerate(
            zip(active, pending.reshape(-1).tolist(), strict=True)
        ):
            outputs[r].append(token)
            if token not in stops:
                keep.append(k)
        if not keep or j + 1 == max_tokens:
            break
        if len(keep) < len(active):
            deep_keep = [k for k in keep if k < count]
            if not deep_keep:
                cache = cache[:36]
            indices = mx.array(keep)
            for slot in cache[:36]:
                slot.filter(indices)
            if 0 < len(deep_keep) < count:
                deep_indices = mx.array(deep_keep)
                for slot in cache[36:]:
                    slot.filter(deep_indices)
            count = len(deep_keep)
            active = [active[k] for k in keep]
            following = following[indices]
        pending = following
    return outputs
