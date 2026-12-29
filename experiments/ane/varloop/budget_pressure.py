"""Short MLX latency samples and an optional, bounded second GPU process for tests."""

import json
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager

import mlx.core as mx


class Probe:
    def __init__(self, width=2048):
        self.a = mx.random.normal((width, width), dtype=mx.float16)
        self.b = mx.random.normal((width, width), dtype=mx.float16)
        mx.eval(self.a, self.b)

    def sample(self, n=9):
        times = []
        for _ in range(n):
            t = time.perf_counter()
            mx.eval(self.a @ self.b)
            times.append((time.perf_counter() - t) * 1000)
        return statistics.median(times)


@contextmanager
def load(enabled):
    if not enabled:
        yield
        return
    with subprocess.Popen(
        [sys.executable, __file__, "worker"], stdout=subprocess.PIPE, text=True
    ) as worker:
        try:
            if worker.stdout.readline().strip() != "ready":
                raise RuntimeError("MLX load worker failed")
            yield
            if worker.poll() is not None:
                raise RuntimeError("load ended early")
        finally:
            worker.terminate()
            worker.wait(timeout=10)


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        p = Probe(3072)
        p.sample()
        print("ready", flush=True)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            mx.eval(p.a @ p.b)
            time.sleep(0.001)
    else:
        p = Probe()
        p.sample()
        for enabled in (False, True, False):
            with load(enabled):
                print(json.dumps([enabled, [round(p.sample(), 3) for i in range(8)]]))
