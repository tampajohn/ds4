"""Run DS4 cohorts with the optional Core AI draft-head subprocess on macOS."""

import argparse
import json
import socket
import subprocess
from pathlib import Path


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
    with parent, child:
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
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                pass_fds=(fd,) if worker else (),
                check=True,
                timeout=600,
            )
            result = json.loads(proc.stdout.splitlines()[-1])
            assert (
                result["c"] == c
                and result["tokens"] == args.cycles * c + result["accepted"]
            )
            if args.output:
                args.output.write_bytes(proc.stdout.splitlines()[-1] + b"\n")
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
    run(p.parse_args())
