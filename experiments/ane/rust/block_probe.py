"""Probe both compiled halves against BF16 source weights outside DS4 timing."""

import ctypes as ct
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import gguf

D = Path("../ane-ds4")


def weight(key, n):
    raw = D / "block0" / key
    if key.endswith("_norm"):
        return np.fromfile(raw, "<f4").reshape(1, 4, 2048)
    return (np.fromfile(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(n, -1)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def mix(r, kind):
    key = "hc_" + kind
    xn = (
        r
        * weight(key + "_norm", 4)
        / np.sqrt(np.mean(r * r, axis=-1, keepdims=True) + 1e-6)
    )
    low = xn.reshape(-1, 8192) @ weight(key + "_down_inject", 260).T
    h = low[:, :256] * 0.25
    gates = (h * sigmoid(h)) @ weight(key + "_up", 8192).T
    return (xn * sigmoid(gates.reshape(-1, 4, 2048))).mean(1), low[:, 256:]


def check(a, call):
    # Nonrepeating real token embeddings exercise both halves and the pack boundaries.
    rng = np.random.default_rng(168)
    t = next(
        t
        for t in gguf.GGUFReader("ds4flash.gguf").tensors
        if t.name == "token_embd.weight"
    )
    assert t.tensor_type.name == "BF16" and t.data.view("<u2").shape == (248320, 2048)
    x = (
        t.data.view("<u2")[rng.choice(248320, 256, replace=False)].astype("<u4") << 16
    ).view("<f4")
    scan = rng.normal(0, 0.05, (256, 4096)).astype("f")
    errors = {}

    def plane(start, width):
        return a[start : start + width // 4].reshape(256, width)

    def diff(name, actual, ref):
        errors[name] = float(np.linalg.norm(actual - ref) / np.linalg.norm(ref))
        assert np.isfinite(errors[name]) and errors[name] < 0.3, (name, errors[name])

    plane(0, 2048)[:] = x
    call(2)
    h, inj = mix(x[:, None, :], "attn")
    qkvz = h @ weight("attn_qkv_gate", 12288).T
    ba = h @ weight("ssm_beta_alpha", 64).T
    diff("qkv", plane(2048, 8192), qkvz[:, :8192])
    diff("gate", plane(10240, 4096), qkvz[:, 8192:])
    diff("beta", plane(14336, 32), ba[:, :32])
    diff("alpha", plane(14368, 32), ba[:, 32:])
    diff("attn_inject", plane(14400, 128)[:, :4], inj)
    plane(14528, 4096)[:] = scan
    call(-2)
    y = scan @ weight("ssm_out", 2048).T
    r = x[:, None, :] + (2 * sigmoid(inj[:, :, None] * 0.25)) * y[:, None, :]
    diff("residual", plane(18624, 8192), r.reshape(256, -1))
    m, inj2 = mix(r, "ffn")
    diff("ffn_mix", plane(26816, 2048), m)
    diff("ffn_inject", plane(14400, 128)[:, :4], inj2)
    g = m @ weight("ffn_gate_shexp", 512).T
    u = m @ weight("ffn_up_shexp", 512).T
    shared = (g * sigmoid(g) * u) @ weight("ffn_down_shexp", 2048).T
    diff("shared", plane(28864, 2048), shared)
    return errors


def run(kind):
    lib = ct.CDLL(str(D / "libblock.dylib"))
    lib.live_open.argtypes = [ct.c_char_p]
    lib.live_open.restype = None
    lib.live_project.argtypes = [ct.c_int32, ct.c_void_p]
    lib.live_project.restype = ct.c_double
    lib.live_open(bytes(D / f"block0-{kind}"))
    a = np.zeros((32768, 1024), "f")

    def call(n):
        return lib.live_project(n, a.ctypes.data)

    result = {"kind": kind, "errors": check(a, call)}
    samples = []
    with subprocess.Popen(
        ["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE
    ) as mon:

        def collect():
            for line in mon.stdout:
                samples.append((time.monotonic(), json.loads(line)["ane_power"]))

        reader = threading.Thread(target=collect, daemon=True)
        reader.start()
        try:
            for name, n in [("idle", 0), ("front", 2), ("tail", -2)]:
                call(2)
                # Tail writes the next injection vector into the same plane.
                # Restore the front values before each independent repetition.
                inj = a[14400:14432].copy()
                start = time.monotonic()
                if n:
                    while time.monotonic() - start < 2:
                        if n < 0:
                            a[14400:14432] = inj
                        call(n)
                else:
                    time.sleep(2)
                watts = [v for t, v in list(samples) if t > start + 0.5]
                assert len(watts) >= 8
                result[name] = {"ane_w": statistics.mean(watts), "samples": len(watts)}
        finally:
            mon.terminate()
            mon.wait(timeout=10)
            reader.join(timeout=5)
    call(0)
    return result


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), allow_nan=False))
