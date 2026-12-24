"""One local shared allocation and a private control socket per run."""

import mmap
import socket
import subprocess
import tempfile
from contextlib import contextmanager


@contextmanager
def ple_worker(d, kind):
    if kind not in ("pair", "int4"):
        raise ValueError(kind)
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as mem:
        mem.truncate(48 << 20)
        with subprocess.Popen(
            [d / "ple-worker", d / f"ple-{kind}.aimodel", str(mem.fileno())],
            stdin=child,
            stdout=child,
            pass_fds=(mem.fileno(),),
        ) as worker:
            child.close()
            try:
                parent.sendall(b"\x01")
                if len(parent.recv(24, socket.MSG_WAITALL)) != 24:
                    raise RuntimeError("PLE warmup")
                yield parent, mem
            finally:
                parent.close()
                if worker.wait(timeout=30):
                    raise RuntimeError("PLE worker failed")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import numpy as np

    d = Path(sys.argv[1])
    w = (
        (np.fromfile(d / "suffix.bf16", dtype="<u2").astype("<u4") << 16)
        .view("<f4")
        .reshape(10240, 2048)
    )
    # Current Q4_K-Routed-BF16 bundle, as in probes.py.
    model = Path(sys.argv[2])
    if model.stat().st_size != 66253568128:
        raise ValueError("unexpected GGUF bundle")
    table = np.memmap(
        model, dtype="<u2", offset=24389828608, shape=(160003584, 128), mode="r"
    )
    ids = np.random.default_rng(9).integers(0, len(table), 4096)
    x = (
        (table[ids].astype("<u4") << 16)
        .view("<f4")
        .reshape(256, 2048)
        .astype("<f2")
        .astype("<f4")
    )
    ref = x @ w.T
    for kind in ["int4", "pair"]:
        with ple_worker(d, kind) as (sock, mem), mmap.mmap(mem.fileno(), 0) as buf:
            buf[: x.nbytes] = x.tobytes()
            sock.sendall(b"\x02")
            assert len(sock.recv(24, socket.MSG_WAITALL)) == 24
            a = np.frombuffer(buf, dtype="<f4")
            y = np.hstack(
                [
                    a[2097152:4194304].reshape(256, -1),
                    a[10485760:11010048].reshape(256, -1),
                ]
            )
            del a
            assert np.isfinite(y).all()
            print(kind, np.linalg.norm(y - ref) / np.linalg.norm(ref))
