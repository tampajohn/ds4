"""Export a score and a residual for each of 16 sampled positions."""

import json

import numpy as np
import torch
from latent_ablation import ROOT, fit, load
from policy import Engine
from torch import nn
from train import export


class Live(nn.Module):
    def __init__(self, nets, mean, std):
        super().__init__()
        self.nets = nn.ModuleList(nets)
        self.register_buffer("center", mean)
        self.register_buffer("scale", std)
        self.pad = nn.Linear(1, 192, bias=False)
        with torch.no_grad():
            self.pad.weight.zero_()
            self.pad.weight[0] = 1

    def forward(self, x):
        z = (
            ((x.reshape(32, 3, 16, 192) - self.center) / self.scale)
            .transpose(1, 2)
            .reshape(32, 16, 576)
        )
        preds = [net(z) for net in self.nets]
        score = sum(torch.sigmoid(p[1]) for p in preds) / len(preds)
        delta = (sum(p[0] for p in preds) / len(preds) - z[:, :, -192:]) * self.scale
        return torch.cat([self.pad(score.reshape(32, 1)), delta.reshape(32, -1)], dim=1)


def main():
    torch.set_num_threads(3)
    folder = ROOT / "latent"
    folder.mkdir(exist_ok=True)
    h, y, *_ = load(0, 4352, 6)
    h = torch.from_numpy(h).float()
    mean = h[:3584, 3].mean((0, 1))
    std = h[:3584, 3].std((0, 1)).clamp_min(0.0001)
    z = (h - mean) / std
    x = z[:, :3].transpose(1, 2).reshape(-1, 16, 576)
    stats = {}
    for name, alpha in [("latent", 1.0), ("decision", 0.0)]:
        nets = [
            fit(x, z[:, 3], torch.from_numpy(y), seed, alpha, return_model=True)
            for seed in (113, 211, 307)
        ]
        net = Live(nets, mean, std).eval()
        a = h[4096:, :3].reshape(-1, 9216)
        with torch.no_grad():
            ref = torch.cat([net(t) for t in a.split(32)]).numpy()
        asset = f"latent/{name}.aimodel"
        export(net, asset)
        engine = Engine(asset, width=3264)
        try:
            raw = np.concatenate([engine(t.numpy()) for t in a.split(32)])
        finally:
            engine.close()
        assert np.isfinite(raw).all()
        err = np.max(np.abs(raw[:, 0] - ref[:, 0]))
        assert err < 0.02
        delta = raw[:, 192:].reshape(-1, 16, 192) / std.numpy()
        truth = (z[4096:, 3] - z[4096:, 2]).numpy()
        stats[name] = {
            "max_score_error": float(err),
            "delta_rmse": float(
                np.mean(
                    ((raw[:, 192:] - ref[:, 192:]).reshape(-1, 16, 192) / std.numpy())
                    ** 2
                )
                ** 0.5
            ),
            "mse_by_scale": {
                str(k): float(np.mean((truth - k * delta) ** 2))
                for k in [0, 0.25, 0.5, 0.75, 1]
            },
        }
        print(name, stats[name])
    (folder / "fit.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
