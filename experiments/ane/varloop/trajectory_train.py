"""Distill a frozen third-loop trajectory and predict the effect on correctness."""

import copy
import json

import numpy as np
import torch
from evaluate import measure
from policy import Engine
from tasks import ROOT
from torch import nn
from torch.nn import functional as F
from train import export


class Coach(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(576, 64)
        self.forecast = nn.Linear(64, 9)
        self.judge = nn.Sequential(nn.Linear(73, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x):
        z = x.reshape(-1, 3, 16, 192).transpose(1, 2).reshape(-1, 576)
        h = F.relu(self.encode(z))
        delta = self.forecast(h)
        score = self.judge(torch.cat([h, delta], 1))
        return torch.cat([score, delta], 1).reshape(-1, 192)


def data():
    blocks = []
    for i in range(0, 256, 16):
        with np.load(ROOT / f"traj{i}.npz") as f:
            blocks.append((f["h"], f["y"]))
    return [np.concatenate(z) for z in zip(*blocks)]


def fit(h, y, aux):
    torch.manual_seed(420)
    torch.set_num_threads(4)
    split = 192
    x = torch.from_numpy(h[:, :3].reshape(-1, 9216))
    dy = h[:, 3] - h[:, 2]
    w, b = axes(dy[:split].reshape(-1, 192))
    target = F.linear(torch.from_numpy(dy), w, b)
    label = torch.from_numpy(y[:, 1].astype("int64") - y[:, 0] + 1)
    net = Coach()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.1)
    best = float("inf")
    for epoch in range(80):
        order = torch.randperm(split)
        for ids in order.split(64):
            pred = net(F.dropout(x[ids], p=0.15)).reshape(-1, 16, 12)
            loss = F.cross_entropy(pred[:, :, :3].mean(1), label[ids])
            if aux:
                loss += F.mse_loss(pred[:, :, 3:], target[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = net(x[split:]).reshape(-1, 16, 12)
            err = F.cross_entropy(v[:, :, :3].mean(1), label[split:])
            if aux:
                err += 0.25 * F.mse_loss(v[:, :, 3:], target[split:])
            if err.item() < best:
                best = err.item()
                ckpt = copy.deepcopy(net)
                step = epoch + 1
    with torch.no_grad():
        raw = ckpt(x).reshape(-1, 16, 12)
        v = raw[split:]
        stats = {
            "epoch": step,
            "ce": float(F.cross_entropy(v[:, :, :3].mean(1), label[split:])),
            "forecast_mse": float(F.mse_loss(v[:, :, 3:], target[split:])),
            "mean_delta_mse": float(target[split:].square().mean()),
            "persistence_mse": float((target[split:] - b).square().mean()),
        }
    return ckpt.eval(), raw.reshape(-1, 192).numpy(), stats


def axes(d):
    mu = d.mean(0)
    val, vec = np.linalg.eigh(np.cov(d.T))
    w = vec[:, -9:].T / np.sqrt(val[-9:, None])
    return torch.Tensor(w), torch.Tensor(-w @ mu)


def main():
    h, y = data()
    x = h[:, :3].reshape(-1, 9216)
    summary = {
        "train_counts": np.bincount(
            y[:192, 1].astype(int) - y[:192, 0] + 1, minlength=3
        ).tolist(),
        "validation": y[192:].tolist(),
    }
    for key, aux in [("control", False), ("coach", True)]:
        net, ref, stats = fit(h, y, aux)
        torch.save(net.state_dict(), ROOT / f"{key}.pt")
        export(net, key + ".aimodel")
        engine = Engine(key + ".aimodel")
        try:
            raw = np.concatenate([engine(batch) for batch in np.split(x, 8)])
            if aux:
                summary["probe"] = measure(engine, x[:32])
        finally:
            engine.close()
        stats["max_delta"] = float(np.abs(raw - ref).max())
        assert stats["max_delta"] < 0.05
        stats["logits"] = raw[192:].reshape(-1, 16, 12)[:, :, :3].mean(1).tolist()
        stats["changed"] = int(
            (
                raw.reshape(-1, 16, 12)[:, :, :3].mean(1).argmax(1)
                != ref.reshape(-1, 16, 12)[:, :, :3].mean(1).argmax(1)
            ).sum()
        )
        summary[key] = stats
        print(key, {k: v for k, v in stats.items() if k != "logits"}, flush=True)
    (ROOT / "trajectory_fit.json").write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
