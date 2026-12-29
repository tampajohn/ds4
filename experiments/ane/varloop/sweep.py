"""Collect visit summaries and greedy direct-answer labels without running code."""

import json
import time

import mlx.core as mx
import numpy as np
from tasks import ROOT, grade, model, prompts, sample

PREF = "<|message_model|><|content_thinking|>Ready.<|end_message|><|message_model|><|content_text|>"


def encode(bot, tasks):
    return [
        mx.array(
            [
                bot.tokenizer.encode(
                    bot.render(m, "none") + PREF, add_special_tokens=False
                )
            ],
            dtype=mx.int32,
        )
        for m in prompts(tasks)
    ]


def score(bot, ids, task):
    stop = bot.ids["<|end_message|>"]
    if stop not in ids:
        return False
    return grade(bot.tokenizer.decode(ids[: ids.index(stop)]), task["answer"])


def visits(cfg, p):
    return [
        cfg.loop_start,
        cfg.loop_end - 1,
        cfg.loop_end + (p - 1) * cfg.num_loop_layers,
        cfg.visits(p),
    ]


def pool(h):
    return mx.stack([h[0, -1], mx.mean(h[0].astype(mx.float32), axis=0)]).astype(
        mx.float32
    )


def collect(bot, tasks, p):
    bot.passes = bot.check_passes(p)
    lm = bot.model.language_model
    cfg = bot.text_config
    obs = []

    def tap(h, cache, step, capture, ctx=0):
        assert capture is None and not ctx and 64 < h.shape[1] <= step
        out, states = lm.model(cache=cache, input_embeddings=h, capture=visits(cfg, p))
        obs.append(mx.stack([pool(z) for z in states]))
        return lm.logits(out[:, -1:]), None

    ids = encode(bot, tasks)
    start = time.perf_counter()
    bot._prefill = tap
    try:
        tokens, stats = bot.generate_batch_tokens(ids, max_tokens=32, temperature=0)
        mx.synchronize()
        features = np.stack([np.asarray(x) for x in obs])
    finally:
        del bot._prefill
    stats["wall"] = time.perf_counter() - start
    correct = [score(bot, x, t) for x, t in zip(tokens, tasks, strict=True)]
    assert np.isfinite(features).all()
    return {
        "features": features,
        "correct": correct,
        "length": [len(x) for x in tokens],
        "prompt": [x.shape[1] for x in ids],
        "stats": json.dumps(stats),
    }


def main():
    bot = model()
    tasks = sample(80)
    assert len(tasks) == 160
    print(
        "lengths",
        min(x.shape[1] for x in encode(bot, tasks)),
        max(x.shape[1] for x in encode(bot, tasks)),
    )
    for j in range(0, len(tasks), 16):
        for p in np.random.default_rng(42 + j).permutation([1, 2, 3, 4, 5]).tolist():
            path = ROOT / f"t{j}-{p}.npz"
            if path.exists():
                continue
            result = collect(bot, tasks[j : j + 16], p)
            np.savez(ROOT / "current.npz", **result)
            (ROOT / "current.npz").replace(path)
            print(
                j,
                p,
                sum(result["correct"]),
                round(json.loads(result["stats"])["wall"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
