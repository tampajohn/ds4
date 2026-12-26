"""Run from checkout root with the same MLX installation as build.sh."""

import json
import random
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import triad as t


def prepare(d):
    t.X.tofile(d / "x")
    t.X.astype("f").tofile(d / "xf")
    t.packed(t.X).tofile(d / "xp")
    with (
        (d / "w").open("wb") as w,
        (d / "wp").open("wb") as wp,
        (d / "res").open("wb") as res,
    ):
        for i in t.LAYERS:
            a = t.weights(i).astype("e")
            a.tofile(w)
            t.packed(a).tofile(wp)
            t.packed(np.fromfile(t.D / "single" / f"{i}.residual", "e")).tofile(res)


def validate(d):
    ys = {
        k: np.memmap(d / f"{k}.out", "f", "r", shape=(30, 128, 4096)) for k in "GQSACR"
    }
    errors = {k: [] for k in ys}
    for j, i in enumerate(t.LAYERS):
        ref = t.X.astype("f") @ t.weights(i).T
        for k, y in ys.items():
            errors[k].append(float(np.linalg.norm(y[j] - ref) / np.linalg.norm(ref)))
    for a, b in ("GQ", "AC"):
        np.testing.assert_array_equal(ys[a], ys[b])
    return errors


def start(stack, args, cwd=None):
    p = stack.enter_context(
        subprocess.Popen(
            args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
    )

    def finish():
        p.stdin.close()
        try:
            if p.wait(timeout=20):
                raise RuntimeError("worker failed")
        except subprocess.TimeoutExpired:
            p.kill()
            raise

    stack.callback(finish)
    return p


def send(p, msg):
    p.stdin.write(msg + "\n")
    p.stdin.flush()


def main(reps, seconds):
    data = {"seconds": seconds, "runs": [], "python": {}, "rust": {}}
    rng = random.Random(41)
    with ExitStack() as stack:
        d = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=t.D)))
        prepare(d)
        rs = start(stack, ["../triad-rs"], d)
        hello = rs.stdout.readline().split()
        assert hello[0] == "ready" and abs(float(hello[1]) - time.monotonic()) < 1, (
            hello
        )
        data["rust"] = validate(d)
        print(
            "validated",
            {k: float(np.median(v)) for k, v in data["rust"].items()},
            flush=True,
        )
        workers = {}
        for k in "GSAR":
            p = start(stack, [sys.executable, t.__file__, k, "16"])
            workers[k] = p
            data["python"][k] = json.loads(p.stdout.readline())
            np.testing.assert_allclose(
                data["python"][k], data["rust"][k], rtol=1e-4, atol=1e-8
            )
        workers["Q"] = workers["G"]
        for rep in range(reps):
            modes = ["G", "Q", "S", "A", "GA", "QA", "GSA", "QSA", "R", "QR", "C"]
            rng.shuffle(modes)
            for mode in modes:
                order = ["rust"] if mode == "C" else ["rust", "python"]
                rng.shuffle(order)
                for engine in order:
                    begin = time.monotonic() + 0.05
                    end = begin + seconds
                    perf = {}
                    if engine == "rust":
                        send(rs, f"{mode} {begin} {end}")
                        for _ in mode:
                            k, n, elapsed, late, calls, core = (
                                rs.stdout.readline().split()
                            )
                            perf[k] = {
                                "n": int(n),
                                "elapsed": float(elapsed),
                                "late": float(late),
                                "calls": float(calls),
                                "core": float(core),
                            }
                    else:
                        for k in mode:
                            send(workers[k], json.dumps([k, begin, end]))
                        for k in mode:
                            perf[k] = json.loads(workers[k].stdout.readline())
                    assert set(perf) == set(mode) and all(
                        0 <= v["late"] < 0.05 and v["n"] > 0 for v in perf.values()
                    ), perf
                    data["runs"].append(
                        {"rep": rep, "mode": mode, "engine": engine, "perf": perf}
                    )
                    (t.D / "compare.json").write_text(
                        json.dumps(data, indent=2, allow_nan=False) + "\n"
                    )
                    print(
                        rep,
                        mode,
                        engine,
                        {k: round(v["n"] / v["elapsed"]) for k, v in perf.items()},
                        flush=True,
                    )


if __name__ == "__main__":
    main(3, 1.5)
