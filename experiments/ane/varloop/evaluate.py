"""Oracle, frozen policy and held-out comparisons. Contains no prompt text."""

import json
import statistics
import subprocess
import threading
import time

import numpy as np
import torch
from policy import Engine, decide, unpack
from tasks import ROOT
from torch import nn
from train import read


def compare(y, choices):
    assert y.shape == (len(choices), 5) and np.all((1 <= choices) & (choices <= 5))
    solved = y[np.arange(len(y)), choices - 1]
    return {
        "correct": int(solved.sum()),
        "n": len(y),
        "mean_passes": float(choices.mean()),
        "visits": float(12 * (1 + choices.mean())),
        "counts": np.bincount(choices, minlength=6)[1:].tolist(),
    }


def summary(y, choices):
    best = np.where(y.any(1), y.argmax(1) + 1, 3)
    return {
        "fixed": [int(c) for c in y.sum(0)],
        "oracle": compare(y, best),
        "student": compare(y, choices),
        "solved_all": int(y.all(1).sum()),
        "solved_none": int((~y.any(1)).sum()),
    }


def measure(worker, x):
    samples = []

    def collect():
        for line in monitor.stdout:
            samples.append((time.monotonic(), json.loads(line)["ane_power"]))

    with subprocess.Popen(
        ["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE
    ) as monitor:
        reader = threading.Thread(target=collect, daemon=True)
        reader.start()
        stats = {}
        try:
            for key in ("idle", "active", "cooldown"):
                start = time.monotonic()
                durations = []
                while time.monotonic() - start < 3:
                    if key == "active":
                        a = time.monotonic()
                        worker(x)
                        durations.append((time.monotonic() - a) * 1000)
                    else:
                        time.sleep(0.05)
                watts = [v for t, v in list(samples) if t > start + 0.6]
                assert len(watts) >= 8
                stats[key] = {"ane_w": statistics.mean(watts), "samples": len(watts)}
                if durations:
                    stats[key].update(
                        ms_p50=float(np.median(durations)),
                        ms_p95=float(np.percentile(durations, 95)),
                        calls=len(durations),
                    )
        finally:
            monitor.terminate()
            reader.join(timeout=3)
    return stats


def main():
    x, _, y, length = read(160)
    net = nn.Sequential(nn.Linear(9216, 64), nn.ReLU(), nn.Linear(64, 192))
    net.load_state_dict(torch.load(ROOT / "student.pt", weights_only=True))
    ref = net(torch.from_numpy(x)).detach().numpy()
    worker = Engine()
    try:
        out = np.concatenate([worker(rows) for rows in np.split(x, 5)])
        assert np.isfinite(out).all()
        hardware = measure(worker, x[-32:])
    finally:
        worker.close()
    decisions = decide(unpack(out))
    report = {
        "energy_probe": hardware,
        "max_delta": float(np.max(abs(unpack(ref) - unpack(out)))),
        "changed": int(np.sum(decide(unpack(ref)) != decisions)),
        "at_token_limit": (length == 32).sum(0).tolist(),
    }
    for name, sl in {
        "train": slice(96),
        "validation": slice(96, 128),
        "test": slice(128, 160),
        "crux_test": slice(128, 160, 2),
        "lcb_test": slice(129, 160, 2),
    }.items():
        report[name] = summary(y[sl], decisions[sl])
    report.update(outcomes=y.tolist(), depths=decisions.tolist())
    (ROOT / "oracle.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    print(report["test"], hardware, report["changed"])


if __name__ == "__main__":
    main()
