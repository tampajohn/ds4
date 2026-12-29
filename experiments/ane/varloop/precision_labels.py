"""Compare label changes for aligned paired teacher generations."""

import json

import numpy as np
from pool_data import TRAIN
from tasks import ROOT


def compare():
    counts = np.zeros((3, 3), dtype=int)
    differences = np.zeros(2, dtype=int)
    for i in range(TRAIN // 32):
        with (
            np.load(ROOT / "pool1" / f"batch{i:03d}.npz") as a,
            np.load(ROOT / "pool6" / f"batch{i:03d}.npz") as b,
        ):
            assert a["task_hash"] == b["task_hash"] and np.array_equal(
                a["prompt"], b["prompt"]
            )
            assert int(a.get("dense_bits", 4)) == 4 and int(b["dense_bits"]) == 6
            x, y = a["y"], b["y"]
            differences += (x != y).sum(0)
            np.add.at(
                counts,
                (x[:, 1].astype(int) - x[:, 0] + 1, y[:, 1].astype(int) - y[:, 0] + 1),
                1,
            )
    return {
        "changed_correct": differences.tolist(),
        "transition_counts": counts.tolist(),
    }


if __name__ == "__main__":
    (ROOT / "specialist6").mkdir(exist_ok=True)
    (ROOT / "specialist6" / "labels.json").write_text(json.dumps(compare()) + "\n")
