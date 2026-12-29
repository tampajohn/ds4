"""Isolate decode cost using identical, teacher-forced histories on both paths."""

import json
import time

import mlx.core as mx
from inkling2_mini.model import CacheList
from mixed import forward
from sweep import encode
from tasks import ROOT, model
from trajectory import rows
from trajectory_live import finish, pause


def main():
    bot = model(4)
    lm = bot.model.language_model
    tasks = rows()[352:448]
    decisions = {
        r["offset"]: r["passes"]
        for r in map(json.loads, (ROOT / "mixed.jsonl").read_text().splitlines())
        if r["mode"] == "coach"
    }
    results = []
    for start, passes in sorted(decisions.items()):
        ids = encode(bot, tasks[start : start + 32])
        order = sorted(range(32), key=lambda i: -passes[i])
        caches = []
        tokens = []
        for i in order:
            c = bot.model.make_cache(passes=passes[i])
            z, _ = finish(bot, pause(bot, ids[i]), c)
            caches.append(c)
            tokens.append(mx.argmax(z, -1))
            mx.eval(tokens[-1])

        def merge(group, caches=caches):
            return [
                CacheList.merge([c[j] for c in group if len(c) > j])
                for j in range(len(group[0]))
            ]

        def step(t, cache):
            if len(cache) == 1:
                return forward(bot, t, cache[0], 16)[0]
            return mx.concatenate(
                [lm(t[:16], cache=cache[0]), lm(t[16:], cache=cache[1])]
            )

        # A fixed number of decode forwards, intentionally ignoring EOS.
        # Use serial greedy predictions as inputs for both timed paths.
        inputs = [mx.concatenate(tokens).astype(mx.int32)]
        cache = [merge(caches[:16]), merge(caches[16:])]
        for _ in range(12):
            inputs.append(mx.argmax(step(inputs[-1], cache), -1).astype(mx.int32))
            mx.eval(inputs[-1])
        for i, mode in enumerate(
            ["mixed", "serial", "mixed", "serial", "serial", "mixed"]
        ):
            cache = (
                [merge(caches)]
                if mode == "mixed"
                else [merge(caches[:16]), merge(caches[16:])]
            )
            from inkling2_mini.generate import _cache_arrays

            mx.eval([_cache_arrays(c) for c in cache])
            mx.synchronize()
            begin = time.perf_counter()
            out = []
            for t in inputs[:-1]:
                pred = mx.argmax(step(t, cache), -1).astype(mx.int32)
                mx.async_eval(pred)
                out.append(pred)
            mx.synchronize()
            seconds = time.perf_counter() - begin
            mismatch = int(mx.sum(mx.stack(out) != mx.stack(inputs[1:])).item())
            if i >= 2:
                results.append(
                    {
                        "offset": start,
                        "mode": mode,
                        "seconds": seconds,
                        "top1_changes": mismatch,
                        "positions": 384,
                    }
                )
                print(start, mode, round(seconds, 3), mismatch, flush=True)
    (ROOT / "equal_work.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
