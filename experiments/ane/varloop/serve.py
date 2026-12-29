"""Batch admission at visit 17, then decode in compatible cache groups."""

import json
import time
from collections import deque
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from inkling2_mini.generate import _cache_arrays
from inkling2_mini.model import TextModel
from policy import Engine, decide, unpack
from sweep import encode, pool, score
from tasks import ROOT, model, sample


def prefix(bot, ids):
    """Preserve the KV, convolution and block residuals before depth selection."""
    text = bot.model.language_model.model
    cfg = bot.text_config
    assert (cfg.loop_start, cfg.loop_end) == (6, 18) and 64 < ids.shape[1] <= 1024
    cache = bot.model.make_cache(passes=1)[:17]
    x = bot.model.embed(ids)
    blocks = []
    for i in range(17):
        x = text.layers[i](x, blocks, cache[i])
        if i == 5:
            pre = x, list(blocks)
    features = mx.stack([pool(pre[0]), pool(x)]).reshape(-1)
    mx.eval(features, x, blocks, pre[0], _cache_arrays(cache))
    return cache, pre, (x, list(blocks)), features


def resume(bot, state, cache):
    """Use the upstream loop/message gates and tail, substituting saved prefix states."""
    text = bot.model.language_model.model
    saved, pre, last, _ = state
    cache[:17] = saved

    # _forward only consumes the prefix at the pre-loop and final skip boundary.
    def replay(i):
        def layer(x, blocks, c, messages=None):
            # Later passes revisit the same physical layers with new messages.
            if messages is not None:
                return text.layers[i](x, blocks, c, messages=messages)
            if i in (5, 16):
                value, history = pre if i == 5 else last
                blocks[:] = history
                return value
            return x

        return layer

    layers = list(text.layers)
    layers[:17] = [replay(i) for i in range(17)]
    proxy = SimpleNamespace(
        layers=layers,
        config=text.config,
        message_query=text.message_query,
        final_input=text.final_input,
        norm=text.norm,
    )
    out = TextModel._forward(proxy, pre[0], cache, None)
    return bot.model.language_model.logits(out[:, -1:]), None


def check(bot, tasks):
    ids = encode(bot, tasks)
    errors = []
    for p, z in enumerate(ids, 1):
        a = bot.model.make_cache(passes=p)
        ref, _ = bot._prefill(bot.model.embed(z), a, 1024, None)
        b = bot.model.make_cache(passes=p)
        out, _ = resume(bot, prefix(bot, z), b)
        token = mx.argmax(ref, axis=-1).astype(mx.int32)
        lm = bot.model.language_model
        diff = [
            float(mx.max(mx.abs(u - v)).item())
            for u, v in [(ref, out), (lm(token, cache=a), lm(token, cache=b))]
        ]
        assert max(diff) == 0, diff
        errors.append(diff)
    return errors


def generate(bot, engine, ids, mode, *, router=None):
    if not 1 <= len(ids) <= 32:
        raise ValueError("a batch needs 1 to 32 prompts")
    if (
        router is None
        and not isinstance(mode, int)
        and mode not in ("individual", "cohort")
    ):
        raise ValueError("choose an integer depth, individual or cohort")
    begin = time.perf_counter()
    n = len(ids)
    prefix_s = route_s = 0
    if isinstance(mode, int):
        choices = np.full(n, mode)
    else:
        states = [prefix(bot, z) for z in ids]
        features = np.asarray(mx.stack([s[-1] for s in states]))
        t = time.perf_counter()
        if router is not None:
            choices = np.asarray(router(engine(features), mode))
            assert choices.shape == (n,) and np.isin(choices, [2, 3]).all()
        else:
            logits = unpack(engine(features))
            choices = decide(logits)
            if mode == "cohort":
                choices = np.full(n, decide(logits.mean(0, keepdims=True))[0])
        prefix_s = t - begin
        route_s = time.perf_counter() - t
    outputs = [None] * n
    rates = []
    for p in sorted(set(choices.tolist())):
        group = np.flatnonzero(choices == p)
        bot.passes = bot.check_passes(p)
        if not isinstance(mode, int):
            queue = deque(states[i] for i in group)

            def continuation(h, cache, step, capture, ctx=0, queue=queue):
                assert capture is None and not ctx
                return resume(bot, queue.popleft(), cache)

            bot._prefill = continuation
        try:
            results, stats = bot.generate_batch_tokens(
                [ids[i] for i in group], temperature=0, max_tokens=32
            )
        finally:
            if not isinstance(mode, int):
                del bot._prefill
        rates.append(stats["gen_s"])
        for i, tokens in zip(group, results, strict=True):
            outputs[i] = tokens
    mx.synchronize()
    wall = time.perf_counter() - begin
    return outputs, {
        "mode": mode,
        "n": n,
        "passes": choices.tolist(),
        "wall": wall,
        "prefix_s": prefix_s,
        "route_s": route_s,
        "decode_s": sum(rates),
        "tokens": sum(map(len, outputs)),
        "groups": len(rates),
    }


def run(bot, engine, ids, tasks, mode):
    outputs, stats = generate(bot, engine, ids, mode)
    passed = [score(bot, z, r) for z, r in zip(outputs, tasks, strict=True)]
    return dict(stats, correct=sum(passed), outcomes=passed)


def main():
    bot = model()
    data = sample(80)
    tests = data[128:]
    errors = check(bot, data[:5])
    (ROOT / "resume.json").write_text(json.dumps(errors) + "\n")
    print("resume", errors, flush=True)
    engine = Engine()
    try:
        engine(np.zeros((32, 9216), np.float32))
        with (ROOT / "live.jsonl").open("x") as f:
            for index, c in enumerate((8, 16, 32, 32, 16, 8)):
                reverse = index >= 3
                group = tests[:c]
                ids = encode(bot, group)
                order = [3, "individual", "cohort", 2]
                for mode in order[::-1] if reverse else order:
                    row = run(bot, engine, ids, group, mode)
                    print(
                        c,
                        mode,
                        row["correct"],
                        row["groups"],
                        round(row["wall"], 3),
                        flush=True,
                    )
                    print(json.dumps(row), file=f, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
