"""Frozen-teacher third-loop latent prediction versus decision-only training."""

import copy
import json

import torch
from pool_features import load
from tasks import ROOT
from torch import nn
from torch.nn import functional as F


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(nn.Linear(576, 64), nn.ReLU(), nn.Linear(64, 192))
        self.score = nn.Sequential(
            nn.Linear(192, 16), nn.ReLU(), nn.Flatten(), nn.Linear(256, 1)
        )

    def forward(self, x):
        future = x[:, :, -192:] + self.predict(x)
        return future, self.score(future).flatten()


def fit(x, target, y, seed, alpha, *, return_model=False):
    torch.manual_seed(seed)
    net = Predictor()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    train = 3584
    valid = slice(train, 4096)
    best = float("inf")
    for epoch in range(15):
        net.train()
        for idx in torch.randperm(train).split(128):
            z, logit = net(x[idx])
            loss = F.binary_cross_entropy_with_logits(
                logit, y[idx, 0].float()
            ) + alpha * F.mse_loss(z, target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            _, logit = net(x[valid])
            err = F.binary_cross_entropy_with_logits(logit, y[valid, 0].float()).item()
            if err < best:
                best = err
                state = copy.deepcopy(net.state_dict())
                selected = epoch + 1
    net.load_state_dict(state)
    if return_model:
        return net.eval()
    with torch.no_grad():
        z, logit = net(x[4096:])
        a, b = y[4096:].T
        picks = logit.topk(48).indices
        return {
            "seed": seed,
            "weight": alpha,
            "epoch": selected,
            "mse": F.mse_loss(z, target[4096:]).item(),
            "loss": F.binary_cross_entropy_with_logits(logit, a.float()).item(),
            "wins": int((a & ~b)[picks].sum()),
            "losses": int((~a & b)[picks].sum()),
        }


def main():
    torch.set_num_threads(2)
    h, y, *_ = load(0, 4352, 6)
    h = torch.from_numpy(h).float()
    mean = h[:3584, 3].mean((0, 1))
    std = h[:3584, 3].std((0, 1)).clamp_min(0.0001)
    h = (h - mean) / std
    x = h[:, :3].transpose(1, 2).reshape(len(h), 16, 576)
    target = h[:, 3]
    results = {
        "copy_mse": F.mse_loss(x[4096:, :, -192:], target[4096:]).item(),
        "runs": [],
    }
    for seed in [113, 211, 307]:
        for alpha in [0.0, 1.0]:
            run = fit(x, target, torch.from_numpy(y), seed, alpha)
            results["runs"].append(run)
            print(run)
    (ROOT / "safety/latent.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
