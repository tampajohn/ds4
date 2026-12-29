"""Score each partition by expected solves net of extra visits and fragmentation."""

import math


def gain(row):
    a, b, c = map(math.exp, row)
    return (c - a) / (a + b + c)


def choose(logits, price=0.065, penalty=0.25):
    values = [gain(row) - price for row in logits]
    n = len(values)
    order = sorted(range(n), key=lambda i: -values[i])
    total = best = 0
    count = 0
    for k, i in enumerate(order, 1):
        total += values[i]
        if k < n and min(k, n - k) < max(2, n // 4):
            continue
        utility = total - (penalty if k < n else 0)
        if utility > best:
            best, count = utility, k
    chosen = set(order[:count])
    return [3 if i in chosen else 2 for i in range(n)]
