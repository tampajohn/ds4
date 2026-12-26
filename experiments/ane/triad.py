"""Concurrent M5 gate projections. Run from the DS4 checkout."""

import ctypes as ct
import json
import mmap
import socket
import statistics
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from gdn_run import worker

D = Path("../ane-ds4")
LAYERS = [i for i in range(40) if i % 4 != 3]
X = np.random.default_rng(47).normal(size=(128, 2048)).astype("<f2")
clock = time.perf_counter


def weights(layer):
    return (
        (np.fromfile(D / "gdn" / f"{layer}.bf16", dtype="<u2").astype("<u4") << 16)
        .view("<f4")
        .reshape(4096, 2048)
    )


def packed(x):
    return x.reshape(-1, 32, 1024, 2).transpose(0, 2, 1, 3).copy()


class SME:
    def __init__(self, residual=False):
        lib = ct.CDLL(str(D / "sme.dylib"))
        if not lib.supported():
            raise RuntimeError("Expected SME2 with 512-bit streaming vectors")
        self.fn = lib.multiply
        self.fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int]
        self.fn.restype = None
        self.x = packed(X)
        self.out = np.empty((128, 4096), dtype="<f4")
        self.w = [
            packed(
                np.fromfile(D / "single" / f"{l}.residual", dtype="<f2").reshape(
                    4096, 2048
                )
                if residual
                else weights(l).astype("<f2")
            )
            for l in LAYERS
        ]
        self.jobs = 8

    def __call__(self, j):
        self.fn(
            self.x.ctypes.data, self.w[j].ctypes.data, self.out.ctypes.data, self.jobs
        )
        return self.out

    def tune(self):
        times = {}
        for jobs in (1, 2, 3, 4, 6, 8, 12, 16):
            self.jobs = jobs
            self(0)
            samples = []
            for _ in range(3):
                start = clock()
                for i in range(30):
                    self(i)
                samples.append(clock() - start)
            times[jobs] = statistics.median(samples)
        self.jobs = min(times, key=times.get)
        return times


class Metal:
    def __init__(self):
        import mlx.core as mx

        self.mx = mx
        mx.set_default_device(mx.gpu)
        self.w = [mx.array(weights(i).astype("<f2")) for i in LAYERS]
        self.x = mx.array(X)
        mx.eval(self.w, self.x)

    def __call__(self, j):
        y = self.x @ self.w[j].T
        self.mx.eval(y)
        return y

    def queued(self, j):
        # One synchronization after all 30 distinct multiplies.
        self.mx.eval([self.x @ w.T for w in self.w])

    def bandwidth(self, j):
        self.mx.eval(self.x[:1] @ self.flat.T)

    def stream(self, j):
        # Four independent single-row projections to keep the queue fed.
        self.mx.eval([self.x[:1] @ self.w[(j + k) % 30].T for k in range(4)])


class Neural:
    def __init__(self, stack, kind):
        self.sock, mem = stack.enter_context(worker(D, kind))
        self.buf = stack.enter_context(mmap.mmap(mem.fileno(), 0))
        self.buf[: 128 * 2048 * 4] = X.astype("<f4").tobytes()
        self.out = np.frombuffer(
            self.buf, dtype="<f4", offset=8 << 20, count=128 * 4096
        ).reshape(128, 4096)
        stack.callback(self.release)

    def release(self):
        self.out = None

    def send(self, j):
        self.sock.sendall(bytes([j * 8]))

    def recv(self):
        if len(self.sock.recv(24, socket.MSG_WAITALL)) != 24:
            raise RuntimeError("worker stopped")
        return self.out

    def __call__(self, j):
        self.send(j)
        return self.recv()


class Corrected:
    def __init__(self, ane, sme):
        self.a = ane
        self.s = sme
        self.out = np.empty_like(sme.out)

    def __call__(self, j):
        self.a.send(j)
        self.s(j)
        np.add(self.s.out, self.a.recv(), out=self.out)
        return self.out


def emit(x):
    print(json.dumps(x, allow_nan=False), flush=True)


def serve(kind, jobs):
    with ExitStack() as stack:
        if kind == "G":
            op = Metal()
        elif kind == "S":
            op = SME()
            op.jobs = jobs
        elif kind == "R":
            s = SME(True)
            s.jobs = jobs
            op = Corrected(Neural(stack, "single"), s)
        else:
            op = Neural(stack, {"A": "single", "P": "gdn"}[kind])
        errors = []
        for j, l in enumerate(LAYERS):
            ref = X.astype("f") @ weights(l).T
            diff = np.asarray(op(j), dtype="f") - ref
            errors.append(float(np.linalg.norm(diff) / np.linalg.norm(ref)))
        if kind == "G":
            op.flat = op.mx.concatenate(op.w, axis=0)
            op.mx.eval(op.flat)
            op.queued(0)
            op.bandwidth(0)
        emit(errors)
        for line in sys.stdin:
            tag, begin, stop = json.loads(line)
            call = op
            step = 1
            if tag in "BQW":
                call = {"B": op.stream, "Q": op.queued, "W": op.bandwidth}[tag]
                step = 4 if tag == "B" else 30
            time.sleep(max(0, begin - clock()))
            t = clock()
            n = 0
            while clock() < stop:
                call(n % 30)
                n += step
            end = clock()
            emit({"n": n, "elapsed": end - t, "late": t - begin, "over": end - stop})


MODES = [
    "idle",
    "G",
    "S",
    "A",
    "GS",
    "GA",
    "SA",
    "GSA",
    "B",
    "BS",
    "BA",
    "BSA",
    "P",
    "R",
    "GR",
]
QUEUED = [
    "idle",
    "Q",
    "S",
    "A",
    "QS",
    "QA",
    "SA",
    "QSA",
    "W",
    "WS",
    "WA",
    "WSA",
    "QR",
    "QP",
    "P",
    "SP",
    "QSP",
    "R",
]


def sweep(queued=False):
    import random

    rng = random.Random(47)
    if queued:
        prev = json.loads((D / "triad.json").read_text())
        tune, jobs = prev["tune"], prev["jobs"]
    else:
        s = SME()
        tune = s.tune()
        jobs = s.jobs
        del s
    raw = {"jobs": jobs, "tune": tune, "errors": {}, "runs": []}
    with ExitStack() as stack:
        procs = {}

        def close(p):
            p.stdin.close()
            if p.wait(timeout=15):
                raise RuntimeError("projection process failed")

        for k in "GSAPR":
            p = subprocess.Popen(
                [sys.executable, __file__, k, str(jobs)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            stack.callback(close, p)
            procs[k] = p
            raw["errors"][k] = json.loads(p.stdout.readline())
        mon = subprocess.Popen(["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE)
        samples = []

        def read():
            for line in mon.stdout:
                samples.append((clock(), json.loads(line)))

        th = threading.Thread(target=read, daemon=True)
        th.start()
        try:
            for rep in range(3):
                order = (QUEUED if queued else MODES).copy()
                rng.shuffle(order)
                for mode in order:
                    workers = {
                        k: procs["G" if k in "BQW" else k]
                        for k in mode
                        if mode != "idle"
                    }
                    start = clock() + 0.08
                    stop = start + 2.5
                    for k, p in workers.items():
                        p.stdin.write(json.dumps([k, start, stop]) + "\n")
                        p.stdin.flush()
                    if not workers:
                        time.sleep(2.6)
                    perf = {
                        k: json.loads(p.stdout.readline()) for k, p in workers.items()
                    }
                    power = [x for t, x in list(samples) if start + 0.45 < t < stop]
                    assert len(power) > 12
                    row = {
                        "rep": rep,
                        "mode": mode,
                        "perf": perf,
                        "samples": len(power),
                    }
                    for name in (
                        "ane_power",
                        "gpu_power",
                        "cpu_power",
                        "ram_power",
                        "chip_power",
                        "gpu_active_ratio",
                    ):
                        row[name] = statistics.mean(v[name] for v in power)
                    raw["runs"].append(row)
                    (D / ("queued.json" if queued else "triad.json")).write_text(
                        json.dumps(raw, indent=2, allow_nan=False) + "\n"
                    )
                    print(
                        rep,
                        mode,
                        {k: round(t["n"] / t["elapsed"]) for k, t in perf.items()},
                        round(row["chip_power"], 1),
                        flush=True,
                    )
        finally:
            mon.terminate()
            mon.wait(timeout=5)
            th.join(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        serve(sys.argv[1], int(sys.argv[2]))
    elif sys.argv[1:] in ([], ["queued"]):
        sweep(len(sys.argv) > 1)
    else:
        raise SystemExit("usage: triad.py [queued]")
