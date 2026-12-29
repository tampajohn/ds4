"""Generate two on-policy trajectories per task. Shard by batch number."""

import argparse
import time

import mlx.core as mx
import numpy as np
from inkling2_mini.generate import _cache_arrays
from mixed import decode
from pool_data import STORE, TEST, TRAIN, VAL, read
from sweep import encode, score
from tasks import digest, model
from trajectory_live import finish, pause

BATCH = 32


class Trace:
    def __init__(self, n):
        self.history = np.zeros((n, 63, 3, 192), np.float16)
        self.queue = []
        self.step = 0

    def enqueue(self, active, path):
        z = (
            mx.stack(path, axis=1)
            .reshape(len(active), 3, 12, 192)
            .astype(mx.float32)
            .mean(2)
            .astype(mx.float16)
        )
        mx.async_eval(z)
        self.queue.append((active, z))

    def send(self):
        active, z = self.queue.pop(0)
        self.history[active, self.step] = np.asarray(z)
        self.step += 1


def collect(bot, tasks):
    ids = encode(bot, tasks)
    for i, z in enumerate(ids):
        if z.shape[1] <= 64:
            task = tasks[i]
            ids[i] = encode(
                bot,
                [
                    {
                        **task,
                        "prompt": "Use Python semantics for the following task. "
                        + task["prompt"],
                    }
                ],
            )[0]
    assert all(64 < z.shape[1] <= 1024 for z in ids)
    prepared = {2: [], 3: []}
    features = []
    for z in ids:
        state = pause(bot, z)
        future = []
        for p in (2, 3):
            c = bot.model.make_cache(passes=p)
            logits, _ = finish(bot, state, c, future)
            mx.eval(logits, _cache_arrays(c))
            prepared[p].append((logits, c))
        assert len(future) == 1
        features.append(
            mx.concatenate([state[-1].reshape(3, 16, 192), future[0][None]], axis=0)
        )
    h = np.asarray(mx.stack(features))
    labels = []
    lengths = []
    traces = []
    for p in (2, 3):
        monitor = Trace(len(tasks))
        outputs = decode(
            bot,
            prepared[p],
            [p] * len(tasks),
            max_tokens=64,
            observer=monitor,
            stop_at_answer=True,
        )
        labels.append([score(bot, v, t) for v, t in zip(outputs, tasks, strict=True)])
        lengths.append(list(map(len, outputs)))
        traces.append(monitor.history[:, : max(lengths[-1]) - 1])
    assert np.isfinite(h).all() and all(np.isfinite(t).all() for t in traces)
    return {
        "h": h,
        "y": np.array(labels).T,
        "length": np.array(lengths).T,
        "trace2": traces[0],
        "trace3": traces[1],
        "task_hash": digest("|".join(r["id"] for r in tasks)),
        "prompt": [z.shape[1] for z in ids],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=(TRAIN + VAL) // BATCH)
    parser.add_argument("--bits", type=int, choices=(4, 6), default=4)
    args = parser.parse_args()
    assert 0 <= args.start < args.end <= (TRAIN + VAL + TEST) // BATCH
    store = STORE if args.bits == 4 else STORE.parent / "pool6"
    store.mkdir(exist_ok=True)
    bot = model(args.bits)
    data = read()
    for i in range(args.start, args.end):
        path = store / f"batch{i:03d}.npz"
        if path.exists():
            continue
        mx.reset_peak_memory()
        t = time.monotonic()
        batch = data[i * BATCH : (i + 1) * BATCH]
        result = collect(bot, batch)
        result["dense_bits"] = args.bits
        tm = store / f"temp{i:03d}.npz"
        np.savez(tm, **result)
        tm.replace(path)
        y = result["y"]
        print(
            i,
            round(time.monotonic() - t, 2),
            round(mx.get_peak_memory() / 1e9, 2),
            y.sum(0).tolist(),
            int((y[:, 0] != y[:, 1]).sum()),
            int(result["length"].sum()),
            flush=True,
        )


if __name__ == "__main__":
    main()
