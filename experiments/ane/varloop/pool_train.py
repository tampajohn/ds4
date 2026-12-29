"""Scale the ordered controller, with an optional training-only decoder forecast."""

import copy
import json

import numpy as np
import torch
from policy import Engine
from pool_data import STORE, TRAIN, VAL
from pool_features import load
from sequence_train import Sequence
from torch import nn
from torch.nn import functional as F
from train import export
from trajectory_train import axes


def temporal_targets(aux, train):
    # Fit to training rows only. Project the mean late-loop hidden state and
    # standardize log length and cosine movement along the generated sequence.
    h = aux[:, :, :192]
    w, b = axes(h[:train].reshape(-1, 192))
    z = F.linear(torch.from_numpy(h), w, b)
    a = aux[:, :, 192:]
    calibrated = (a - a[:train].mean((0, 1))) / a[:train].std((0, 1)).clip(1e-5)
    return torch.cat([z, torch.from_numpy(calibrated)], 2).flatten(1)


def train(data, n, temporal, epochs=100):
    torch.manual_seed(482)
    torch.set_num_threads(4)
    h, y, _, aux = [a[np.r_[:n, len(a) - VAL : len(a)]] for a in data]
    x = torch.from_numpy(h[:, :3].reshape(-1, 9216))
    dy = h[:, 3] - h[:, 2]
    w, b = axes(dy[:n].reshape(-1, 192))
    target = F.linear(torch.from_numpy(dy), w, b)
    label = torch.from_numpy(y[:, 1].astype("int64") - y[:, 0] + 1)
    weights = torch.bincount(label[:n], minlength=3).float().clamp_min(1).rsqrt()
    net = Sequence()
    modules = [net]
    slots = []
    if temporal:
        trace = temporal_targets(aux, n)
        teacher = nn.Linear(256, trace.shape[1] + 2)
        modules.append(teacher)
        hook = net.judge.register_forward_pre_hook(
            lambda _, inputs: slots.append(inputs[0])
        )
    opt = torch.optim.AdamW(
        nn.ModuleList(modules).parameters(), lr=0.0015, weight_decay=0.08
    )
    best = float("inf")
    for epoch in range(epochs):
        for ids in torch.randperm(n).split(48):
            pred = net(F.dropout(x[ids], p=0.2)).view(-1, 16, 12)
            ce = F.cross_entropy(pred[:, :, :3].mean(1), label[ids], weight=weights)
            loss = ce + F.mse_loss(pred[:, :, 3:], target[ids])
            if temporal:
                future = teacher(slots.pop())
                loss += 0.25 * F.smooth_l1_loss(future[:, :-2], trace[ids])
                loss += 0.25 * F.binary_cross_entropy_with_logits(
                    future[:, -2:], torch.Tensor(y[ids.numpy()])
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = net(x[n:]).reshape(-1, 16, 12)
            if temporal:
                slots.clear()
            val = F.cross_entropy(
                v[:, :, :3].mean(1), label[n:], weight=weights
            ) + 0.25 * F.mse_loss(v[:, :, 3:], target[n:])
            if val.item() < best:
                best = val.item()
                state = copy.deepcopy(net.state_dict())
                step = epoch + 1
    if temporal:
        hook.remove()
    net.load_state_dict(state)
    with torch.no_grad():
        net.judge[-1].bias.sub_(weights.log().repeat(16))
        ref = net(x[n:]).numpy()
    return net.eval(), ref, step


def run():
    data = load(0, TRAIN + VAL)
    h, y, length, _ = data
    x = h[TRAIN:, :3].reshape(-1, 9216)
    label = torch.from_numpy(y[TRAIN:, 1].astype("int64") - y[TRAIN:, 0] + 1)
    results = {}
    for name, n, temporal in [
        ("small", 192, False),
        ("scaled", TRAIN, False),
        ("temporal", TRAIN, True),
    ]:
        net, ref, step = train(data, n, temporal)
        torch.save(net.state_dict(), STORE / f"{name}.pt")
        export(net, f"pool1/{name}.aimodel")
        worker = Engine(f"pool1/{name}.aimodel")
        try:
            out = np.concatenate([worker(batch) for batch in np.split(x, VAL // 32)])
        finally:
            worker.close()
        assert np.isfinite(out).all()
        logits = out.reshape(-1, 16, 12)[:, :, :3].mean(1)
        original = ref.reshape(-1, 16, 12)[:, :, :3].mean(1)
        stats = {
            "n": n,
            "epoch": step,
            "class_changes": int((original.argmax(1) != logits.argmax(1)).sum()),
            "max_delta": float(np.abs(out - ref).max()),
            "val_ce": float(F.cross_entropy(torch.Tensor(logits), label)),
        }
        assert stats["max_delta"] < 0.05
        results[name] = stats
        print(name, stats, flush=True)
    record = {
        "models": results,
        "training_labels": y[:TRAIN].tolist(),
        "validation_labels": y[TRAIN:].tolist(),
        "num_tokens": length[:TRAIN].sum(0).tolist(),
        "at_cap": (length[:TRAIN] == 64).sum(0).tolist(),
    }
    (STORE / "fit.json").write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    run()
