"""Isolated system-wide macmon samples. No inference process should be active."""

import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

d = Path(sys.argv[1])
samples = []
mon = subprocess.Popen(["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE)


def read():
    for line in mon.stdout:
        samples.append((time.perf_counter(), json.loads(line)))


threading.Thread(target=read, daemon=True).start()


def finish(tag, start):
    end = time.perf_counter()
    a = [v for t, v in samples if max(start + 0.3, end - 1.25) < t < end]
    assert len(a) > 5
    print(
        json.dumps(
            dict(
                mode=tag,
                n=len(a),
                **{
                    k: round(statistics.mean(r[k] for r in a), 3)
                    for k in ("gpu_power", "ane_power", "cpu_power")
                },
            )
        ),
        flush=True,
    )


try:
    t = time.perf_counter()
    time.sleep(2)
    finish("idle", t)
    if "--pipeline" in sys.argv:
        import tempfile

        with tempfile.TemporaryFile() as f:
            f.truncate(16 << 20)
            with subprocess.Popen(
                [d / "pipeline", d, "16", str(f.fileno())],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                pass_fds=(f.fileno(),),
            ) as worker:
                for i in range(3):
                    worker.stdin.write(bytes(1))
                    worker.stdin.flush()
                    if len(worker.stdout.read(80)) != 80:
                        raise RuntimeError("warmup")
                t = time.perf_counter()
                while time.perf_counter() - t < 3:
                    worker.stdin.write(bytes(1))
                    worker.stdin.flush()
                    if len(worker.stdout.read(80)) != 80:
                        raise RuntimeError("pipeline")
                finish("pipeline", t)
        sys.exit(0)
    if "--project" in sys.argv:
        import socket

        from run import SHAPES, projection

        for name in ("qkv", "out", "ehdiag"):
            cols, widths = SHAPES["eh" if name == "ehdiag" else name]
            n = 16 * (5 if name == "ehdiag" else 1)
            x = bytes(n * cols * 4)
            size = n * sum(widths) * 4
            with projection(d, 8, name) as worker:
                t = time.perf_counter()
                while time.perf_counter() - t < 2:
                    worker.sendall(x)
                    y = worker.recv(size, socket.MSG_WAITALL)
                    if len(y) != size:
                        raise RuntimeError(name)
                finish(name, t)
        sys.exit(0)
    for b in (4, 8, 16):
        worker = subprocess.Popen(
            [d / "head", d / f"draft-{b}.aimodel", str(b), "32768"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        x = bytes(b * 2048 * 4)
        t = time.perf_counter()
        while time.perf_counter() - t < 2:
            worker.stdin.write(x)
            worker.stdin.flush()
            assert len(worker.stdout.read(4 * b)) == 4 * b
        finish(f"draft-{b}", t)
        worker.stdin.close()
        assert worker.wait() == 0
    for tag, base, n in [
        ("ple", d, 2300),
        ("image", d, 120),
        ("image", d / "i8", 95),
        ("image", d / "explicit", 95),
    ]:
        t = time.perf_counter()
        subprocess.run(
            [d / "tower", base, tag, str(n)], check=True, stdout=subprocess.DEVNULL
        )
        finish(
            "explicit" if base.name == "explicit" else "image8" if base != d else tag, t
        )
finally:
    mon.terminate()
    mon.wait()
