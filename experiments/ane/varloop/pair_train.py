"""Predict the transition between second and third loop outputs."""

import copy
import json

import numpy as np
import torch
from pair_policy import gains, route
from policy import Engine
from tasks import ROOT
from torch import nn
from torch.nn import functional as F
from train import export, projection


def data():
    xs, ys, targets = [], [], []
    for stem, count in [("t", 128), ("extra", 128)]:
        for j in range(0, count, 16):
            pair = []
            for depth in (2, 3):
                with np.load(ROOT / f"{stem}{j}-{depth}.npz") as f:
                    pair.append((f["features"], f["correct"]))
            assert np.array_equal(pair[0][0][:, :2], pair[1][0][:, :2])
            xs.append(pair[0][0][:, :2].reshape(16, -1))
            ys.append(np.stack([r[1] for r in pair], 1))
            targets.append(np.stack([r[0][:, 2:].reshape(16, -1) for r in pair], 1))
    return tuple(np.concatenate(rows) for rows in (xs, ys, targets))


def fit():
    torch.manual_seed(139)
    torch.set_num_threads(4)
    x, y, future = data()
    train = np.r_[0:96, 128:256]
    val = np.arange(96, 128)
    w, b = projection(x[train], 48)
    v, c = projection(future[train].reshape(-1, 9216), 16)
    z = F.linear(torch.from_numpy(x), w, b)
    teacher = F.linear(torch.from_numpy(future), v, c)
    labels = torch.from_numpy(y.astype("int64") @ np.array([-1, 1]) + 1)
    # The predicted depth-two state is the only input to the transition.
    encoder = nn.Sequential(nn.Linear(48, 64), nn.ReLU(), nn.Linear(64, 32))
    transition = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
    judge = nn.Linear(64, 3)
    modules = nn.ModuleList([encoder, transition, judge])
    opt = torch.optim.AdamW(modules.parameters(), lr=0.003, weight_decay=0.05)
    best = float("inf")
    for epoch in range(100):
        a = encoder(F.dropout(z, p=0.2, training=True))
        delta = transition(a)
        both = torch.cat([a, delta], 1)
        latent = torch.stack([a[:, :16], (a + delta)[:, :16]], 1)
        loss = F.cross_entropy(judge(both[train]), labels[train])
        loss += 0.35 * F.smooth_l1_loss(latent[train], teacher[train])
        loss += 0.35 * F.smooth_l1_loss(
            delta[train, :16], teacher[train, 1] - teacher[train, 0]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            a = encoder(z[val])
            err = F.cross_entropy(
                judge(torch.cat([a, transition(a)], 1)), labels[val]
            ).item()
            if err < best:
                best = err
                checkpoint = copy.deepcopy(modules)
                step = epoch + 1
    encoder, transition, judge = checkpoint
    first = nn.Linear(9216, 64)
    with torch.no_grad():
        first.weight.copy_(encoder[0].weight @ w)
        first.bias.copy_(encoder[0].bias + encoder[0].weight @ b)
    encoder[0] = first

    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.transition = transition
            self.head = nn.Linear(64, 192)
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.bias.zero_()
                self.head.weight[:3].copy_(judge.weight)
                self.head.bias[:3].copy_(judge.bias)

        def forward(self, x):
            a = self.encoder(x)
            return self.head(torch.cat([a, self.transition(a)], 1))

    model = Pair().eval()
    ref = model(torch.from_numpy(x)).detach().numpy()
    torch.save(model.state_dict(), ROOT / "pair.pt")
    export(model, "pair.aimodel")
    engine = Engine("pair.aimodel")
    try:
        raw = np.concatenate([engine(batch) for batch in np.split(x, 8)])
    finally:
        engine.close()
    delta = float(np.abs(raw - ref).max())
    changed = sum(
        a != b
        for block, refblock in zip(np.split(raw, 8), np.split(ref, 8))
        for a, b in zip(route(block, "free"), route(refblock, "free"))
    )
    assert delta < 0.05
    summary = {
        "train": len(train),
        "validation": len(val),
        "epoch": step,
        "validation_ce": best,
        "max_delta": delta,
        "changed": changed,
        "validation_gains": gains(raw[val]),
        "validation_labels": y[val].tolist(),
    }
    print(step, best, delta, changed)
    (ROOT / "pair_fit.json").write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    fit()
