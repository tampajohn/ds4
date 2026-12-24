"""Run DS4 cohorts with the optional Core AI draft-head subprocess on macOS."""

import argparse
import json
import socket
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

SHAPES = {
    "qkv": (2048, [8192, 512, 512, 512, 128]),
    "out": (4096, [2048]),
    "eh": (4096, [2048]),
}


@contextmanager
def projection(d, batch, name):
    cols, widths = SHAPES["eh" if name == "ehdiag" else name]
    n = batch * 2 * (5 if name.startswith("eh") else 1)
    parent, child = socket.socketpair()
    with (
        parent,
        child,
        subprocess.Popen(
            [
                d / "project",
                d / f"{name}-{batch}.aimodel",
                str(n),
                str(cols),
                ",".join(map(str, widths)),
            ],
            stdin=child,
            stdout=child,
        ) as worker,
    ):
        child.close()
        try:
            parent.sendall(bytes(n * cols * 4))
            size = n * sum(widths) * 4
            if parent.recv(size, socket.MSG_WAITALL) != bytes(size):
                raise RuntimeError("projection warmup failed")
            yield parent
        finally:
            parent.close()
            if worker.wait(timeout=20):
                raise RuntimeError("projection failed")


def run(args):
    d = args.dir
    mode = args.mode
    rows = args.rows
    batch = args.width
    c = batch * args.groups
    if mode == "ane" and rows != 32768:
        raise ValueError("use the validated 32768-row graphs")
    worker = None
    parent, child = socket.socketpair()
    with parent, child, ExitStack() as stack:
        fds = [
            stack.enter_context(
                projection(
                    d,
                    batch,
                    "ehdiag"
                    if name == "eh" and args.project in ("corrected", "ehdiag")
                    else name,
                )
            ).fileno()
            if args.project in ("all", "corrected", name)
            or (args.project == "ehdiag" and name == "eh")
            else -1
            for name in SHAPES
        ]
        if mode == "ane":
            worker = subprocess.Popen(
                [d / "head", d / f"draft-{batch}.aimodel", str(batch), str(rows)],
                stdin=child,
                stdout=child,
            )
        child.close()
        try:
            if worker:
                # Compile and warm up before launching the target.
                parent.sendall(bytes(batch * 2048 * 4))
                if len(parent.recv(batch * 4, socket.MSG_WAITALL)) != batch * 4:
                    raise RuntimeError("Core AI failed to initialize")
            fd = parent.fileno() if worker else -1
            cmd = [
                d / "bench",
                args.model,
                args.prompt,
                mode,
                str(args.groups),
                str(batch),
                str(args.cycles),
                str(rows),
                str(fd),
                *map(str, fds),
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                pass_fds=tuple(f for f in [fd, *fds] if f >= 0),
                check=True,
                timeout=600,
            )
            result = json.loads(proc.stdout.splitlines()[-1])
            assert (
                result["c"] == c
                and result["tokens"] == args.cycles * c + result["accepted"]
            )
            result["project"] = args.project
            assert result["projection_calls"] == result["calls"] * sum(
                f >= 0 for f in fds
            )
            if args.output:
                args.output.write_bytes(json.dumps(result).encode() + b"\n")
            result.pop("outputs")
            print(json.dumps(result), flush=True)
        finally:
            parent.close()
            if worker and worker.wait(timeout=20):
                raise RuntimeError("Core AI worker failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("../ane-ds4"))
    p.add_argument("--model", type=Path, default=Path("ds4flash.gguf"))
    p.add_argument("--prompt", type=Path, default=Path("ds4.c"))
    p.add_argument(
        "--mode", choices=("plain", "auto", "metal", "profile", "ane"), required=True
    )
    p.add_argument("--width", type=int, choices=(4, 8, 16), default=8)
    p.add_argument("--groups", type=int, choices=(1, 2), default=2)
    p.add_argument("--cycles", type=int, choices=range(1, 257), metavar="N", default=32)
    p.add_argument("--rows", type=int, choices=(32768, 98304, 248320), default=32768)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--project",
        choices=["none", "all", "corrected", "ehdiag", *SHAPES],
        default="none",
    )
    run(p.parse_args())
