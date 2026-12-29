"""Lightweight runtime for the fixed-shape predictor. Costs in accuracy per extra pass."""

import os
import subprocess
from pathlib import Path

import numpy as np
from tasks import ROOT

PRICE = 0.025
BATCH = 32


def unpack(raw):
    heads = raw.reshape(-1, 4, 48)
    gate = heads[:, :, 0]
    w = np.exp(gate - gate.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return (w[:, :, None] * heads[:, :, 1:6]).sum(1)


def decide(logits):
    prob = 1 / (1 + np.exp(-np.clip(logits, -20, 20)))
    return (prob - PRICE * np.arange(5)).argmax(1) + 1


class Engine:
    def __init__(self, asset="student.aimodel", unit="ane"):
        if unit not in ("ane", "gpu", "cpu"):
            raise ValueError(unit)
        command = [ROOT / "project", ROOT / asset, str(BATCH), "9216", "192", unit]
        if unit == "cpu":
            if asset != "safety/model.aimodel":
                raise ValueError(asset)
            command = [os.environ["CONVERT"], Path(__file__).with_name("safety_cpu.py")]
        self.worker = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def __call__(self, x):
        assert x.shape == (len(x), 9216) and 0 < len(x) <= BATCH
        data = np.zeros((BATCH, 9216), np.float32)
        data[: len(x)] = x
        self.worker.stdin.write(data.tobytes())
        self.worker.stdin.flush()
        reply = self.worker.stdout.read(BATCH * 192 * 4)
        if len(reply) != BATCH * 192 * 4:
            raise RuntimeError("short Core AI output")
        return np.frombuffer(reply, np.float32).reshape(BATCH, 192)[: len(x)]

    def close(self):
        self.worker.stdin.close()
        self.worker.stdout.close()
        assert self.worker.wait(timeout=15) == 0
