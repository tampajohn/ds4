"""Run separately from DS4. Sample system power around the actual PLE workers."""

import json
import mmap
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from ple_worker import ple_worker


def observe(d, src):
    samples = []

    def collect():
        for line in mon.stdout:
            samples.append((time.monotonic(), json.loads(line)))

    def measure(kind, sock=None):
        start = time.monotonic()
        while time.monotonic() - start < 2.5:
            if sock:
                sock.sendall(b"\x08")
                assert len(sock.recv(24, socket.MSG_WAITALL)) == 24
            else:
                time.sleep(0.1)
        end = time.monotonic()
        rows = [r for t, r in list(samples) if start + 0.5 < t < end]
        assert len(rows) >= 10
        return {
            "mode": kind,
            "samples": len(rows),
            **{
                k: statistics.mean(r[k] for r in rows)
                for k in ["cpu_power", "gpu_power", "ane_power"]
            },
        }

    import numpy as np

    if src.stat().st_size != 66253568128:
        raise ValueError("unexpected GGUF bundle")
    table = np.memmap(
        src, dtype="<u2", offset=24389828608, shape=(160003584, 128), mode="r"
    )
    ids = np.random.default_rng(9).integers(0, len(table), 16384)
    data = (table[ids].astype("<u4") << 16).tobytes()
    with subprocess.Popen(
        ["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE
    ) as mon:
        thread = threading.Thread(target=collect, daemon=True)
        thread.start()
        try:
            results = [measure("idle")]
            for mode in ("int4", "pair"):
                with (
                    ple_worker(d, mode) as (sock, mem),
                    mmap.mmap(mem.fileno(), 0) as buf,
                ):
                    buf[: len(data)] = data
                    results.append(measure(mode, sock))
            results.append(measure("idle"))
            return results
        finally:
            mon.terminate()
            thread.join(timeout=5)


if __name__ == "__main__":
    print(json.dumps(observe(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
