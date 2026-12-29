"""Compare directions to a full third pass and replay injected cache histories."""

import json

import mlx.core as mx
import numpy as np
from inkling2_mini.model import TextModel
from latent_live import pause, resume
from policy import Engine
from pool_data import read
from pool_features import load
from sweep import encode
from tasks import ROOT, model
from trajectory_live import proxy


def direct(bot, z, delta):
    # Independent full two-pass traversal, no pause or cache splicing.
    lm = bot.model.language_model
    text = lm.model
    layers = list(text.layers)

    def inject(x, blocks, c, messages=None):
        if messages is not None:
            idx = mx.arange(16) * (x.shape[1] - 1) // 15
            updates = mx.broadcast_to(
                mx.array(delta).reshape(16, 1, 192), (16, 12, 192)
            )
            x = x.at[0, idx].add(updates.reshape(16, -1).astype(x.dtype))
        return text.layers[17](x, blocks, c, messages=messages)

    layers[17] = inject
    cache = bot.model.make_cache(passes=2)
    h = TextModel._forward(proxy(text, layers), bot.model.embed(z), cache, None)
    return lm.logits(h[:, -1:]), cache


def fork(bot, state):
    # The preceding visits are read only. Each continuation owns slot 35.
    old, (start, (x, blocks, messages)), features = state
    fresh = bot.model.make_cache(passes=2)
    return [*old[:35], fresh[35]], (start, (x, list(blocks), messages)), features


def replay(bot, z, delta, logits, cache):
    lm = bot.model.language_model
    ref, a = direct(bot, z, delta)
    errs = []
    for j in range(4):
        errs.append(float(mx.max(mx.abs(logits - ref)).item()))
        if j < 3:
            token = mx.argmax(ref, axis=-1).astype(mx.int32)
            ref = lm(token, cache=a)
            logits = lm(token, cache=cache)
    assert max(errs) < 1e-4, errs
    return errs


def main():
    bot = model(6)
    ids = encode(bot, read()[4096:4160])
    assert all(z.shape[1] > 64 for z in ids)
    h, y, *_ = load(4096, 4160, 6)
    engine = Engine("latent/latent.aimodel", width=3264)
    try:
        with (ROOT / "latent/probe.jsonl").open("w") as f:
            for offset in range(0, len(ids), 8):
                batch = ids[offset : offset + 8]
                states = [pause(bot, z, defer_last=True, queued=True) for z in batch]
                raw = engine(np.asarray(mx.stack([s[-1] for s in states])))
                for j, (state, z) in enumerate(zip(states, batch, strict=True)):
                    i = offset + j
                    delta = raw[j, 192:].reshape(16, 192)
                    teacher, _ = resume(bot, fork(bot, state), 3)
                    logp = (
                        mx.log_softmax(teacher, axis=-1)
                        if hasattr(mx, "log_softmax")
                        else teacher - mx.logsumexp(teacher, axis=-1, keepdims=True)
                    )
                    r = {
                        "index": i,
                        "predicted_rms": float(np.mean(delta**2) ** 0.5),
                        "score": float(raw[j, 0]),
                        "labels": y[i].tolist(),
                        "kl": {},
                    }
                    truth = h[i, 3].astype(float) - h[i, 2]
                    for name, d in [
                        ("copy", None),
                        ("half", 0.5 * delta),
                        ("predicted", delta),
                        ("shuffled", raw[(j + 1) % 8, 192:]),
                        ("teacher_sketch", truth.astype(np.float32)),
                    ]:
                        logits, cache = resume(bot, fork(bot, state), 2, d)
                        logq = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                        r["kl"][name] = float(
                            mx.sum(mx.exp(logp) * (logp - logq)).item()
                        )
                        if name == "predicted" and j == 0:
                            r["replay"] = replay(bot, z, d, logits, cache)
                    print(json.dumps(r), file=f, flush=True)
                print(offset)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
