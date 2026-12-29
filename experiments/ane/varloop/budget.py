"""Six-bit convergence gate with a measured GPU slowdown signal."""

import math
from statistics import median


def threshold(slowdown, *, strict=False):
    if not math.isfinite(slowdown) or slowdown <= 0:
        raise ValueError("invalid probe")
    low, high = (0.985, 0.995) if strict else (0.96, 0.985)
    return high - (high - low) * min(1, max(0, (slowdown - 1.2) / 0.35))


def depths(confidence, cutoff):
    return [2 if cutoff <= p <= 1 else 3 for p in confidence]


def baseline(probe):
    probe.sample(45)
    return median(probe.sample() for _ in range(7))


class Budget:
    def __init__(self, probe, idle, *, strict=False):
        self.strict = strict
        if not math.isfinite(idle) or idle <= 0:
            raise ValueError("invalid idle baseline")
        self.probe = probe
        self.idle = idle

    def __call__(self, raw):
        sample = self.probe.sample(27)
        cutoff = threshold(sample / self.idle, strict=self.strict)
        self.stats = {"idle_ms": self.idle, "sample_ms": sample, "cutoff": cutoff}
        return depths(raw[:, 3].tolist(), cutoff)
