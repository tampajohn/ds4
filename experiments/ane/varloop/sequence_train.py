"""Use the ordered prompt trajectory and emphasize rare changes in correctness."""

import copy
import json

import numpy as np
import torch
from policy import Engine
from tasks import ROOT
from torch import nn
from torch.nn import functional as F
from train import export
from trajectory_train import axes, data


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(576, 64), nn.ReLU())
        self.delta = nn.Linear(64, 9)
        # An ordered bottleneck gives the classifier access to the whole
        # trajectory rather than averaging independent local verdicts.
        self.bottleneck = nn.Linear(64, 7)
        self.judge = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 48))

    def forward(self, x):
        h = self.encode(x.reshape(-1, 3, 16, 192).transpose(1, 2).reshape(-1, 576))
        d = self.delta(h)
        slots = torch.cat([self.bottleneck(h), d], 1).reshape(-1, 256)
        logits = self.judge(slots).reshape(-1, 3)
        return torch.cat([logits, d], 1).reshape(-1, 192)


def train():
    h, y = data()
    torch.manual_seed(482)
    torch.set_num_threads(4)
    x = torch.from_numpy(h[:, :3].reshape(-1, 9216))
    dy = h[:, 3] - h[:, 2]
    w, b = axes(dy[:192].reshape(-1, 192))
    target = F.linear(torch.from_numpy(dy), w, b)
    label = torch.from_numpy(y[:, 1].astype("int64") - y[:, 0] + 1)
    weights = torch.bincount(label[:192]).float().rsqrt()
    net = Sequence()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.08)
    best = float("inf")
    for epoch in range(100):
        for ids in torch.randperm(192).split(48):
            pred = net(F.dropout(x[ids], p=0.2)).view(-1, 16, 12)
            ce = F.cross_entropy(pred[:, :, :3].mean(1), label[ids], weight=weights)
            loss = ce + F.mse_loss(pred[:, :, 3:], target[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = net(x[192:]).view(-1, 16, 12)
            val = F.cross_entropy(
                v[:, :, :3].mean(1), label[192:], weight=weights
            ) + 0.25 * F.mse_loss(v[:, :, 3:], target[192:])
            if val.item() < best:
                best = val.item()
                checkpoint = copy.deepcopy(net)
                step = epoch + 1
    with torch.no_grad():
        # Undo training prior shift in the logits before deployment.
        checkpoint.judge[-1].bias.sub_(weights.log().repeat(16))
        ref = checkpoint(x).numpy()
    torch.save(checkpoint.state_dict(), ROOT / "sequence.pt")
    export(checkpoint.eval(), "sequence.aimodel")
    engine = Engine("sequence.aimodel")
    try:
        raw = np.concatenate([engine(batch) for batch in np.split(x.numpy(), 8)])
    finally:
        engine.close()
    err = float(np.abs(raw - ref).max())
    assert err < 0.05
    scores = raw.reshape(-1, 16, 12)[:, :, :3].mean(1)
    changes = int(
        (scores.argmax(1) != ref.reshape(-1, 16, 12)[:, :, :3].mean(1).argmax(1)).sum()
    )
    stats = {
        "epoch": step,
        "max_delta": err,
        "changed": changes,
        "validation_ce": float(
            F.cross_entropy(torch.Tensor(scores[192:]), label[192:])
        ),
        "validation_forecast_mse": float(
            F.mse_loss(
                torch.Tensor(raw[192:]).reshape(-1, 16, 12)[:, :, 3:], target[192:]
            )
        ),
    }
    (ROOT / "sequence_fit.json").write_text(json.dumps(stats) + "\n")
    print(stats)


if __name__ == "__main__":
    train()
