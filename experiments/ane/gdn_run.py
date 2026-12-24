"""Launch the GDN worker alongside the benchmark. Local synthetic inputs only."""

import os
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def worker(d, branch="gdn"):
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as mem:
        mem.truncate(24 << 20)
        with subprocess.Popen(
            [
                d / "gdn-worker",
                d / branch,
                str(mem.fileno()),
                *(["expert"] if branch == "shared" else []),
            ],
            stdin=child,
            stdout=child,
            pass_fds=(mem.fileno(),),
        ) as proc:
            child.close()
            try:
                if parent.recv(1) != bytes([40 if branch == "shared" else 30]):
                    raise RuntimeError("GDN warmup")
                yield parent, mem
            finally:
                parent.close()
                if proc.wait(timeout=30):
                    raise RuntimeError("GDN worker failed")


def run(d, mode, size, branch="gdn"):
    assert branch in ("gdn", "shared")
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
    if branch == "shared":
        env["DS4_SHARED_EXPERT"] = "1"
    model = ["ds4flash.gguf", d / "repository.txt"]
    if mode == "timeline":
        log = d / f"{branch}-timeline.log"
        log.write_bytes(b"")
        env.update(DS4_PACK_PROFILE="1", DS4_METAL_ENCODER_TIMELINE=str(log))
        cmd = [d / "schedule", *model, str(size)]
        name = f"{branch}-timeline.json"
    elif mode == "match":
        env.update(DS4_GDN_MATCH="1")
        cmd = [d / "schedule", *model, str(size)]
        name = f"{branch}-{size}.jsonl"
    else:
        assert mode in ("gpu", "gate") and size in (4, 8, 16)
        env.update(
            DS4_JOB_CONTEXT="8192",
            DS4_JOB_FILE=str(d / "jobs.txt"),
            DS4_PACK="8",
            DS4_LIVE="1",
            DS4_FLOW_BULK="1",
            DS4_AHEAD="1",
            DS4_KEEP=str(size - 2),
        )
        cmd = [
            d / "bench",
            *model,
            "plain",
            "2",
            str(size),
            "24",
            "32768",
            *(["-1"] * 5),
        ]
        name = f"{branch}-{size}-{mode}.json"
    with (d / name).open("wb") as out:
        if mode == "gpu":
            subprocess.run(cmd, env=env, stdout=out, check=True)
        else:
            with worker(d, branch) as (sock, mem):
                fds = (sock.fileno(), mem.fileno())
                env.update(DS4_GDN_SOCKET=str(fds[0]), DS4_GDN_MAP=str(fds[1]))
                subprocess.run(cmd, env=env, pass_fds=fds, stdout=out, check=True)


if __name__ == "__main__":
    run(Path("../ane-ds4"), sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
