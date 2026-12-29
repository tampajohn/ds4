"""Learn a conservative two-loop exit on paired six-bit trajectories."""

import json

import numpy as np
import torch
from policy import Engine
from specialist_train import ROOT, TRAIN, VAL, Arbiter, export, fit, labels, load


class Safety(Arbiter):
    def forward(self, x):
        z = x.reshape(-1, 3, 16, 192).transpose(1, 2).reshape(-1, 576)
        correct, fix, stable = [torch.sigmoid(head(z)) for head in self.heads]
        return self.pad(
            torch.cat([correct * (1 - fix) * stable, correct, fix, stable], 1)
        )


def main():
    folder = ROOT / "safety"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    h, y, length, aux = load(0, TRAIN + VAL, 6)
    target = labels(y, length, aux)
    features = h[:, :3].reshape(-1, 9216)
    x = (
        torch.from_numpy(features)
        .reshape(-1, 3, 16, 192)
        .transpose(1, 2)
        .reshape(-1, 16, 576)
    )
    heads = []
    stats = {}
    for j, (name, t) in enumerate(
        [("correct2", y[:, 0]), ("fix", target[:, 0]), ("stable", target[:, 2])]
    ):
        head, stats[name] = fit(x, torch.tensor(t, dtype=torch.float32), 301 + j)
        print(name, stats[name])
        heads.append(head)
    net = Safety(heads).eval()
    torch.save(net.state_dict(), folder / "model.pt")
    export(net, "safety/model.aimodel")
    engine = Engine("safety/model.aimodel")
    try:
        scores = np.concatenate([engine(a) for a in np.split(features[TRAIN:], 8)])[
            :, 0
        ].astype(float)
    finally:
        engine.close()
    a, b = y[TRAIN:].T
    stats["validation"] = []
    for cutoff in [
        0.99,
        0.975,
        0.95,
        0.925,
        0.9,
        0.875,
        0.85,
        0.825,
        0.8,
        0.775,
        0.75,
        0.725,
        0.7,
        0.65,
        0.6,
        0.55,
        0.5,
        0.45,
        0.4,
    ]:
        skip = scores >= cutoff
        stats["validation"].append(
            [
                cutoff,
                int(skip.sum()),
                int((skip & a & ~b).sum()),
                int((skip & ~a & b).sum()),
            ]
        )
    print(stats["validation"])
    (folder / "fit.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
