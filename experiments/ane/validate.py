"""Compare the Core AI worker to packed-weight arithmetic on Metal."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dir", type=Path)
p.add_argument("model")
p.add_argument("rows", type=int)
p.add_argument("batch", type=int)
args = p.parse_args()
d = args.dir
n = args.rows
b = args.batch
w = (
    mx.array(np.memmap(d / "head.bf16", dtype="<u2", mode="c", shape=(n, 2048)))
    .view(mx.bfloat16)
    .astype(mx.float32)
)
s = mx.maximum(mx.max(mx.abs(w), 1, keepdims=True) / 7, 1e-7).astype(mx.float16)
w4 = (mx.clip(mx.round(w / s.astype(mx.float32)), -7, 7) * s).astype(mx.float16)
mx.eval(w, w4)
rng = np.random.default_rng(55)
worker = subprocess.Popen(
    [d / "head", d / (args.model + ".aimodel"), str(b), str(n)],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
)


def step(x):
    worker.stdin.write(x.tobytes())
    worker.stdin.flush()
    ids = np.frombuffer(worker.stdout.read(4 * b), dtype="i")
    assert len(ids) == b and min(ids) >= 0 and max(ids) < n, ids
    return ids


try:
    X = rng.normal(size=(32 * b, 2048)).astype("f")
    a = np.array(mx.argmax(mx.array(X).astype(mx.float16) @ w4.T, -1))
    ref = np.array(mx.argmax(mx.array(X) @ w.T, -1))
    y = np.concatenate([step(x) for x in X.reshape(-1, b, 2048)])
    ts = []
    for _ in range(100):
        t = time.perf_counter()
        step(X[:b])
        ts.append(1e3 * (time.perf_counter() - t))
    print(
        json.dumps(
            {
                "rows": n,
                "batch": b,
                "top1_vs_w4": float((a == y).mean()),
                "top1_vs_bf16": float((ref == y).mean()),
                "median_ms": float(np.median(ts)),
                "p95_ms": float(np.percentile(ts, 95)),
                "ids": y[:6].tolist(),
                "expected": a[:6].tolist(),
            }
        )
    )
    assert (a == y).mean() > 0.93
finally:
    worker.stdin.close()
    worker.wait()
