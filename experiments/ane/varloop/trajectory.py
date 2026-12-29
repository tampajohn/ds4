"""Teacher trajectories through successive loops of frozen TML."""

import mlx.core as mx
import numpy as np
from sweep import encode, score
from tasks import ROOT, model, sample


def rows():
    data = sample(800, by_source=True)[0]
    assert len({t["prompt"] for t in data}) == 800
    return data[228:]


def sketch(x):
    # Sixteen ordered positions, including the last token, across the prompt.
    h = x[0, mx.arange(16) * (x.shape[1] - 1) // 15].astype(mx.float32)
    return mx.mean(h.reshape(16, 12, 192), axis=1)


def collect(bot, tasks, p):
    bot.passes = p
    lm = bot.model.language_model
    obs = []

    def tap(h, cache, step, capture, ctx=0):
        assert not ctx and capture is None and 64 < h.shape[1] <= step
        out, states = lm.model(
            cache=cache, input_embeddings=h, capture=[6, 17, 29, 41][: p + 1]
        )
        obs.append(mx.stack([sketch(z) for z in states]))
        return lm.logits(out[:, -1:]), None

    ids = encode(bot, tasks)
    bot._prefill = tap
    try:
        outputs, _ = bot.generate_batch_tokens(ids, temperature=0, max_tokens=32)
        mx.synchronize()
    finally:
        del bot._prefill
    return np.stack([np.asarray(z) for z in obs]), [
        score(bot, z, t) for z, t in zip(outputs, tasks, strict=True)
    ]


if __name__ == "__main__":
    bot = model(4)
    data = rows()[:256]
    for i in range(0, len(data), 16):
        path = ROOT / f"traj{i}.npz"
        if path.exists():
            continue
        group = data[i : i + 16]
        a, y = collect(bot, group, 2)
        b, z = collect(bot, group, 3)
        assert np.array_equal(a, b[:, :3]) and np.isfinite(b).all()
        np.savez(ROOT / "traj_tmp.npz", h=b, y=np.stack([y, z], 1))
        (ROOT / "traj_tmp.npz").replace(path)
        print(i, sum(y), sum(z), flush=True)
