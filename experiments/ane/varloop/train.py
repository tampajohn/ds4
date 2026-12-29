"""Train only the predictor. The target representations are frozen."""

import numpy as np
import torch
from policy import BATCH, decide, unpack
from tasks import ROOT
from torch import nn


def read(n):
    result = []
    for j in range(0, n, 16):
        depths = []
        for p in range(1, 6):
            with np.load(ROOT / f"t{j}-{p}.npz") as f:
                depths.append((f["features"], f["correct"], f["length"]))
        result.append([np.stack(rows, axis=1) for rows in zip(*depths)])
    h, y, length = [np.concatenate(x) for x in zip(*result)]
    assert np.array_equal(h[:, :, :2], np.broadcast_to(h[:, :1, :2], h[:, :, :2].shape))
    return h[:, 0, :2].reshape(n, -1), h[:, :, 2:].reshape(n * 5, -1), y, length


def projection(x, k):
    # Fit on training rows only, via the smaller Gram matrix.
    a = x.astype(np.float64)
    mu = a.mean(0)
    z = (a - mu) / a.std(0).clip(0.01)
    ev, u = np.linalg.eigh(z @ z.T)
    w = (u[:, -k:].T @ z) / np.maximum(ev[-k:, None], 1e-8) * len(x) ** 0.5
    w /= a.std(0).clip(0.01)
    return torch.tensor(w, dtype=torch.float32), torch.tensor(
        -w @ mu, dtype=torch.float32
    )


def fit(x, future, y):
    torch.manual_seed(83)
    torch.set_num_threads(4)
    w, b = projection(x, 32)
    v, c = projection(future, 8)
    z = nn.functional.linear(torch.from_numpy(x), w, b)
    target = nn.functional.linear(torch.from_numpy(future), v, c).reshape(-1, 5, 8)
    labels = torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 192))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.05)
    for _ in range(60):
        raw = net(nn.functional.dropout(z, p=0.2)).view(-1, 4, 48)
        gate = raw[:, :, 0].softmax(1)
        pred = (raw[:, :, 1:] * gate[:, :, None]).sum(1)
        loss = nn.functional.binary_cross_entropy_with_logits(pred[:, :5], labels)
        loss += 0.35 * nn.functional.smooth_l1_loss(
            pred[:, 5:45].reshape_as(target), target
        )
        loss += 0.1 * (gate.mean(0) - 0.25).square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), net[-1])
    with torch.no_grad():
        model[0].weight.copy_(net[0].weight @ w)
        model[0].bias.copy_(net[0].bias + net[0].weight @ b)
    return model.eval()


def export(model):
    from coreai_torch import TorchConverter, get_decomp_table

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = model.half()

        def forward(self, x):
            return self.layers(x)

    ep = torch.export.export(
        Student().eval(), (torch.zeros(BATCH, 9216, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(
        ROOT / "student.aimodel"
    )


def main():
    x, future, y, _ = read(96)
    model = fit(x, future, y)
    torch.save(model.state_dict(), ROOT / "student.pt")
    raw = model(torch.from_numpy(x)).detach().numpy()
    np.save(ROOT / "raw.npy", raw)
    print("training histogram", np.bincount(decide(unpack(raw)), minlength=6))
    export(model)


if __name__ == "__main__":
    main()
