"""Compare every worker layer with BF16 source weights on deterministic inputs."""

import json
import mmap
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from gdn_run import worker


def calculate(w, x, expert):
    if not expert:
        return x @ w.reshape(4096, 2048).T
    g, u, d = w.reshape(3, -1)
    gate = x @ g.reshape(512, 2048).T
    up = x @ u.reshape(512, 2048).T
    return ((gate / (1 + np.exp(-gate))) * up) @ d.reshape(2048, 512).T


def run(d, branch):
    expert = branch == "shared"
    layers = [i for i in range(40) if expert or i % 4 != 3]
    width, cols = (512, 2048) if expert else (128, 4096)
    radix = 1024 // width
    x = (
        np.random.default_rng(12)
        .standard_normal((1024, 2048))
        .astype("<f2")
        .astype("<f4")
    )
    errors = []
    with worker(d, branch) as (s, mem), mmap.mmap(mem.fileno(), 0) as buf:
        buf[: x.nbytes] = x.tobytes()

        def send(j):
            s.sendall(bytes([j * radix + radix - 1]))
            if len(s.recv(24, socket.MSG_WAITALL)) != 24:
                raise RuntimeError("response")

        for j, i in enumerate(layers):
            send(j)
            w = (
                np.fromfile(d / branch / f"{i}.bf16", dtype="<u2").astype("<u4") << 16
            ).view("<f4")
            # Check distinct rows at both ends of every worker invocation.
            indices = [
                k + offset
                for k in range(0, 1024, width)
                for offset in (0, 1, width - 2, width - 1)
            ]
            ref = calculate(w, x[indices], expert)
            y = np.frombuffer(
                buf, offset=x.nbytes, count=1024 * cols, dtype="<f4"
            ).reshape(1024, cols)[indices]
            error = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
            assert np.isfinite(error) and error < 0.1
            errors.append(error)
        samples = []

        def reader():
            for line in mon.stdout:
                samples.append((time.monotonic(), json.loads(line)["ane_power"]))

        def window(active):
            t = time.monotonic()
            j = 0
            while time.monotonic() - t < 2.5:
                if active:
                    send(j % len(layers))
                    j += 1
                else:
                    time.sleep(0.05)
            values = [v for ts, v in list(samples) if t + 0.5 < ts]
            assert len(values) > 10
            return statistics.mean(values)

        with subprocess.Popen(
            ["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE
        ) as mon:
            th = threading.Thread(target=reader, daemon=True)
            th.start()
            try:
                watts = [window(active) for active in (False, True, False)]
            finally:
                mon.terminate()
                th.join(timeout=5)
    return {"layers": layers, "l2": errors, "ane_w": watts}


if __name__ == "__main__":
    print(
        json.dumps({b: run(Path(sys.argv[1]), b) for b in ("gdn", "shared")}, indent=2)
    )
