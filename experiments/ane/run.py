"""Run DS4 cohorts with the optional Core AI draft-head subprocess on macOS."""

import argparse
import json
import os
import socket
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ple_worker import ple_worker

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
        shared_fd = -1
        if args.pipeline:
            if mode != "ane" or args.project != "none" or args.cycles > 30:
                raise ValueError(
                    "pipeline requires --mode ane, no --project and <=30 cycles"
                )
            shared = stack.enter_context(tempfile.TemporaryFile())
            shared.truncate(16 << 20)
            shared_fd = shared.fileno()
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
        if args.pipeline:
            worker = subprocess.Popen(
                [d / "pipeline", d, str(batch), str(shared_fd)],
                stdin=child,
                stdout=child,
                pass_fds=(shared_fd,),
            )
        elif mode == "ane":
            worker = subprocess.Popen(
                [d / "head", d / f"draft-{batch}.aimodel", str(batch), str(rows)],
                stdin=child,
                stdout=child,
            )
        child.close()
        try:
            if worker:
                # Compile and warm up before launching the target.
                parent.sendall(bytes(1 if args.pipeline else batch * 2048 * 4))
                size = batch * 4 + (16 if args.pipeline else 0)
                if len(parent.recv(size, socket.MSG_WAITALL)) != size:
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
                str(shared_fd),
            ]
            extra = []
            env = os.environ.copy()
            kind = env.get("DS4_PLE_KIND")
            if kind:
                if (
                    mode != "plain"
                    or not env.get("DS4_LIVE")
                    or not env.get("DS4_FLOW_BULK")
                ):
                    raise ValueError("PLE requires ordinary live bulk scheduling")
                sock, mem = stack.enter_context(ple_worker(d, kind))
                extra = [sock.fileno(), mem.fileno()]
                env["DS4_PLE_SOCKET"], env["DS4_PLE_MAP"] = map(str, extra)
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                pass_fds=tuple(f for f in [fd, *fds, shared_fd, *extra] if f >= 0),
                check=True,
                timeout=600,
            )
            result = json.loads(proc.stdout.splitlines()[-1])
            if env.get("DS4_PLE_MATCH"):
                assert result["c"] == c and len(result["pairs"]) == 22
                if args.output:
                    args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(result))
                return
            assert (
                result["c"] == c
                and result["tokens"]
                == result.get("rounds", args.cycles) * c + result["accepted"]
            )
            result["project"] = "pipeline" if args.pipeline else args.project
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
    p.add_argument("--cycles", type=int, choices=range(1, 257), metavar="N")
    p.add_argument("--rows", type=int, choices=(32768, 98304, 248320), default=32768)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--project",
        choices=["none", "all", "corrected", "ehdiag", *SHAPES],
        default="none",
    )
    p.add_argument("--pipeline", action="store_true")
    args = p.parse_args()
    if args.cycles is None:
        args.cycles = 24 if args.pipeline else 32
    run(args)
