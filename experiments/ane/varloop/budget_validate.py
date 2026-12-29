"""Choose gate cutoffs from existing six-bit validation trajectories only."""

import json

import numpy as np
from policy import Engine
from pool_features import load
from tasks import ROOT


def main():
    h, y, *_ = load(4096, 4352, 6)
    engine = Engine("specialist6/model.aimodel")
    try:
        z = np.concatenate(
            [engine(a)[:, :4] for a in np.split(h[:, :3].reshape(-1, 9216), 8)]
        )
    finally:
        engine.close()
    rows = []
    for cutoff in (0.995, 0.985, 0.98, 0.975, 0.97, 0.965, 0.96, 0.95, 0.9):
        skip = z[:, 3].astype(float) >= cutoff
        a, b = y.T
        rows.append(
            {
                "cutoff": cutoff,
                "skips": int(skip.sum()),
                "wins": int((skip & a & ~b).sum()),
                "losses": int((skip & ~a & b).sum()),
            }
        )
    folder = ROOT / "adaptive"
    folder.mkdir(exist_ok=True)
    (folder / "validation.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
