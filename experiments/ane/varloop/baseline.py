import json
import time

import mlx.core as mx
from tasks import ROOT, model, prompts, sample


def main():
    bot = model()
    tasks = sample(16)
    assert len(tasks) == 32
    with (ROOT / "throughput.jsonl").open("x") as f:
        for c in [2, 8, 16, 32, 32, 16, 8]:
            mx.reset_peak_memory()
            start = time.perf_counter()
            replies, stats = bot.chat_batch(
                prompts(tasks[:c]),
                reasoning_effort="none",
                max_tokens=32,
                temperature=0,
            )
            mx.synchronize()
            elapsed = time.perf_counter() - start
            assert len(replies) == c
            stats.update(
                wall=elapsed,
                passes=bot.passes,
                completed=sum(x.tokens[-1] == bot.eos_id for x in replies),
            )
            print(json.dumps(stats), file=f, flush=True)
            print(
                c,
                round(elapsed, 2),
                round(stats["gen_tps"], 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
