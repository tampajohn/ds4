"""Train independent binary heads and export their combined score to Core AI."""

import copy
import json

import numpy as np
import torch
from evaluate import measure
from policy import Engine
from pool_data import TRAIN, VAL
from pool_features import load
from tasks import ROOT
from torch import nn
from torch.nn import functional as F
from train import export


def labels(y, length, aux):
    # Convergence is a proxy for unchanged behavior, including stable mistakes.
    z = aux[:, :, :192]
    z = z / np.maximum(np.linalg.norm(z, axis=2, keepdims=True), 1e-6)
    similarity = (z[:, 0] * z[:, 1]).sum(1)
    stable = (
        (y[:, 0] == y[:, 1]) & (length[:, 0] == length[:, 1]) & (similarity >= 0.99)
    )
    return np.stack([~y[:, 0] & y[:, 1], y[:, 0] & ~y[:, 1], stable], 1).astype(
        "float32"
    )


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(576, 48), nn.ReLU(), nn.Linear(48, 8))
        self.global_head = nn.Sequential(
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.global_head(self.local(x).reshape(-1, 128))


class Arbiter(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.pad = nn.Linear(4, 192, bias=False)
        with torch.no_grad():
            self.pad.weight.zero_()
            self.pad.weight[:4].copy_(torch.eye(4))

    def forward(self, x):
        z = x.reshape(-1, 3, 16, 192).transpose(1, 2).reshape(-1, 576)
        a, b, c = [torch.sigmoid(head(z)) for head in self.heads]
        score = (a - b) * (1 - c)
        return self.pad(torch.cat([score, a, b, c], 1))


def fit(x, y, seed):
    torch.manual_seed(seed)
    net = Expert()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.08)
    # Balance the binary loss, then correct the deployment log odds.
    rate = y[:TRAIN].mean()
    weight = ((1 - rate) / rate).sqrt()
    best = float("inf")
    for epoch in range(30):
        for idx in torch.randperm(TRAIN).split(128):
            z = net(F.dropout(x[idx].reshape(-1, 576), p=0.25)).flatten()
            loss = F.binary_cross_entropy_with_logits(z, y[idx], pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = net(x[TRAIN:].reshape(-1, 576)).flatten() - weight.log()
            err = F.binary_cross_entropy_with_logits(logits, y[TRAIN:]).item()
            if err < best:
                best = err
                step = epoch + 1
                state = copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    with torch.no_grad():
        net.global_head[-1].bias.sub_(weight.log())
    base = F.binary_cross_entropy(rate.expand(VAL), y[TRAIN:]).item()
    return net.eval(), {
        "epoch": step,
        "val_loss": best,
        "constant_loss": base,
        "train_positive": int(y[:TRAIN].sum()),
        "val_positive": int(y[TRAIN:].sum()),
    }


def main(bits=4):
    assert bits in (4, 6)
    folder = "specialist" if bits == 4 else "specialist6"
    (ROOT / folder).mkdir(exist_ok=True)
    torch.set_num_threads(4)
    h, y, length, aux = load(0, TRAIN + VAL, bits)
    targets = torch.from_numpy(labels(y, length, aux))
    inputs = h[:, :3].reshape(-1, 9216)
    x = (
        torch.from_numpy(inputs)
        .view(-1, 3, 16, 192)
        .transpose(1, 2)
        .reshape(-1, 16, 576)
    )
    heads = []
    result = {
        "dense_bits": bits,
        "training_correct": y[:TRAIN].sum(0).tolist(),
        "validation_correct": y[TRAIN:].sum(0).tolist(),
        "training_tokens": length[:TRAIN].sum(0).tolist(),
    }
    for j, name in enumerate(("improvement", "regression", "convergence")):
        net, stats = fit(x, targets[:, j], 163 + j)
        heads.append(net)
        print(name, stats, flush=True)
        result[name] = stats
    arbiter = Arbiter(heads).eval()
    val = inputs[TRAIN:]
    ref = arbiter(torch.from_numpy(val)).detach().numpy()
    torch.save(arbiter.state_dict(), ROOT / folder / "model.pt")
    export(arbiter, f"{folder}/model.aimodel")
    worker = Engine(f"{folder}/model.aimodel")
    try:
        raw = np.concatenate([worker(a) for a in np.split(val, 8)])
        result["probe"] = measure(worker, val[:32])
    finally:
        worker.close()
    result["max_error"] = float(np.abs(raw - ref).max())
    assert result["max_error"] < 0.02

    def picked(out):
        return (
            np.argsort(-out[:, 0].reshape(-1, 32), kind="stable").argsort(axis=1) < 16
        )

    result["changed"] = int((picked(raw) != picked(ref)).sum())
    print(result, flush=True)
    (ROOT / folder / "fit.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(4, 6), default=4)
    main(parser.parse_args().bits)
