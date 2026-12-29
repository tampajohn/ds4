"""Choose a compatible partition by maximizing expected extra solves."""

PRICE = 0.05
FRAGMENT = 0.5
MIN_GROUP = 8


def schedule(gain, mode):
    if mode not in ("free", "packed"):
        raise ValueError(mode)
    n = len(gain)
    order = sorted(range(n), key=lambda i: -gain[i])
    k = 0
    best = total = 0.0
    for size, i in enumerate(order, 1):
        total += gain[i] - PRICE
        score = total
        if mode == "packed" and size < n:
            if min(size, n - size) < MIN_GROUP:
                continue
            score -= FRAGMENT
        if score > best:
            best, k = score, size
    choices = [2] * n
    for i in order[:k]:
        choices[i] = 3
    return choices


def gains(raw):
    import numpy as np

    logits = raw[:, :3]
    e = np.exp(logits - logits.max(1, keepdims=True))
    return ((e[:, 2] - e[:, 0]) / e.sum(1)).tolist()


def route(raw, mode):
    return schedule(gains(raw), mode)
