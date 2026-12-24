"""Check model-specific Core AI projections and the full vision output."""

import argparse
import json
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dir", type=Path)
p.add_argument("--model", default="ds4flash.gguf")
a = p.parse_args()
d = a.dir


def measure(tag):
    proc = subprocess.run(
        [d / "tower", d, tag], capture_output=True, check=False, timeout=360
    )
    (d / (tag + ".log")).write_bytes(proc.stderr)
    proc.check_returncode()
    if b"CompilationFailure" in proc.stderr or b"Error Domain" in proc.stderr:
        raise ValueError("placement failed: " + tag)
    return float(proc.stdout.strip())


def stats(y, ref):
    assert y.shape == ref.shape and np.isfinite(y).all() and np.isfinite(ref).all()
    return {
        "relative_l2": float(np.linalg.norm(y - ref) / np.linalg.norm(ref)),
        "cosine": float(np.vdot(y, ref) / (np.linalg.norm(y) * np.linalg.norm(ref))),
    }


ref = np.fromfile(d / "reference.bin", dtype="<f4", offset=16).reshape(64, 2048)
ms = measure("image")
im = np.fromfile(d / "image.out", dtype="<f2").reshape(64, 2048).astype("f")
print(json.dumps(dict(vision_ms=ms, **stats(im, ref))), flush=True)
# Non-contiguous samples from the actual n-gram table. No claim about token frequencies.
rows = np.memmap(
    a.model, dtype="<u2", offset=24389828608, shape=(160003584, 128), mode="r"
)
sample = rows[np.random.default_rng(9).integers(0, len(rows), 4096)].reshape(256, 2048)
x = mx.array(sample).view(mx.bfloat16).astype(mx.float16)
np.asarray(x.astype(mx.float32)).tofile(d / "ple.in")
w = (
    mx.array(np.memmap(d / "ple.bf16", dtype="<u2", shape=(10240, 2048), mode="c"))
    .view(mx.bfloat16)
    .astype(mx.float32)
)
scale = mx.maximum(mx.max(mx.abs(w), 1, keepdims=True) / 7, 1e-7).astype(mx.float16)
w4 = (mx.clip(mx.round(w / scale.astype(mx.float32)), -7, 7) * scale).astype(mx.float16)
ref = np.array(x.astype(mx.float32) @ w.T)
same = np.array((x @ w4.T).astype(mx.float32))
ms = measure("ple")
y = np.fromfile(d / "ple.out", dtype="<f2").reshape(256, 10240).astype("f")
print(
    json.dumps(
        {"ple_ms": ms, "vs_ptq": stats(y, same), "vs_native_weights": stats(y, ref)}
    )
)
