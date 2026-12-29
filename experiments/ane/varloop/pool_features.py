"""Load only the requested split, masking lookahead from finished rows."""

import numpy as np
from pool_data import STORE, read
from tasks import digest


def summary(t, length):
    _n, width = t.shape[:2]
    keep = np.arange(width)[None, :] < (length[:, None] - 1)
    # At least one actual decode step for normal answers. A response that
    # immediately closes has no decode input, so its target is zero.
    h = t[:, :, 2].astype(np.float32)
    mean = (h * keep[:, :, None]).sum(1) / np.maximum(1, length[:, None] - 1)
    norm = h / np.maximum(np.linalg.norm(h, axis=2, keepdims=True), 1e-6)
    movement = ((1 - (norm[:, 1:] * norm[:, :-1]).sum(-1)) * keep[:, 1:]).sum(
        1
    ) / np.maximum(1, length - 2)
    return np.column_stack([mean, np.log1p(length), movement]).astype(np.float32)


def load(start, end, bits=4):
    assert bits in (4, 6)
    store = STORE if bits == 4 else STORE.parent / "pool6"
    assert start % 32 == end % 32 == 0
    tasks = read()
    data = []
    for i in range(start, end, 32):
        key = digest("|".join(r["id"] for r in tasks[i : i + 32]))
        with np.load(store / f"batch{i // 32:03d}.npz") as z:
            assert int(z.get("dense_bits", 4)) == bits
            assert str(z["task_hash"]) == key
            h, y, length = z["h"], z["y"], z["length"]
            assert h.shape == (32, 4, 16, 192) and y.shape == length.shape == (32, 2)
            assert length.min() >= 1 and length.max() <= 64
            aux = np.stack(
                [summary(z[f"trace{p}"], length[:, p - 2]) for p in (2, 3)], axis=1
            )
            assert np.isfinite(aux).all() and np.isfinite(h).all()
            data.append((h, y, length, aux))
    return tuple(np.concatenate(x) for x in zip(*data))
