"""Same Core AI asset and transport, requested unit varied on validation data."""

import json
import random
import time

import numpy as np
from budget_pressure import load
from policy import Engine
from pool_features import load as features
from tasks import ROOT


def main():
    x = features(4096, 4352, 6)[0][:, :3].reshape(-1, 9216)
    engines = {}
    rng = random.Random(902)
    try:
        for u in ("ane", "gpu", "cpu"):
            engines[u] = Engine("safety/model.aimodel", u)
            print(u, engines[u](x[:8])[0, :4])
        with (ROOT / "safety/units.jsonl").open("w") as f:
            for c in (8, 16):
                for busy in (False, True):
                    samples = {u: [] for u in engines}
                    with load(busy):
                        for i in range(4 + 3 * 256 // c):
                            a = x[i * c % 256 : i * c % 256 + c]
                            order = list(engines)
                            rng.shuffle(order)
                            for u in order:
                                start = time.perf_counter_ns()
                                z = engines[u](a)[:, 0].copy()
                                if i >= 4:
                                    samples[u].append(
                                        ((time.perf_counter_ns() - start) / 1e6, z)
                                    )
                    ref = np.concatenate([v for _, v in samples["ane"]])
                    for u, rows in samples.items():
                        times, values = zip(*rows, strict=True)
                        scores = np.concatenate(values)
                        assert np.isfinite(scores).all()
                        r = {
                            "c": c,
                            "busy": busy,
                            "unit": u,
                            "calls": len(rows),
                            "median_ms": float(np.median(times)),
                            "p95_ms": float(np.percentile(times, 95)),
                            "max_diff": float(abs(scores - ref).max()),
                            "changed": int(((scores >= 0.9) != (ref >= 0.9)).sum()),
                        }
                        print(r)
                        print(json.dumps(r), file=f, flush=True)
    finally:
        for e in engines.values():
            e.close()


if __name__ == "__main__":
    main()
