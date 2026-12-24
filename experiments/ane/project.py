"""Export Qwen4 layer 40 static MTP projections. Run after assets.py."""

import sys
from pathlib import Path

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai_torch._compression.custom_layers import constexpr_blockwise_shift_scale
from export import Slice


class Projection(Slice):
    def __init__(self, w, correct):
        if correct:
            w = w.clone()
            diag = w[:, 2048:].diagonal()
            saved = diag.clone().half()
            diag.zero_()
        super().__init__(w)
        self.register_buffer("diag", saved if correct else None)

    def forward(self, x):
        w = constexpr_blockwise_shift_scale(
            self.codes, self.scale, None, None, torch.int4
        )
        y = torch.nn.functional.linear(x, w)
        if self.diag is not None:
            y = y + x[:, 2048:] * self.diag
        return y


src = Path(sys.argv[1])
d = Path(sys.argv[2])
if src.stat().st_size != 66253568128:
    raise ValueError("wrong bundle")


def matrix(offset, rows, cols):
    a = np.memmap(src, dtype="<u2", mode="c", offset=offset, shape=(rows, cols))
    return torch.from_numpy(a).view(torch.bfloat16).float()


for name, w in [
    (
        "qkv",
        torch.cat(
            [
                matrix(o, n, 2048)
                for o, n in [
                    (22273228800, 8192),
                    (22271131648, 512),
                    (22306783232, 512),
                    (22268510208, 512),
                    (22270607360, 128),
                ]
            ]
        ),
    ),
    ("out", matrix(24373002240, 2048, 4096)),
    ("eh", matrix(22243213312, 2048, 4096)),
]:
    assert torch.isfinite(w).all() and w.abs().max() < 100
    if "--diag-only" in sys.argv and name != "eh":
        continue
    mod = Projection(w, False).eval()
    if name == "eh":
        name = "ehdiag"
        mod = Projection(w, True).eval()
    variants = [(name, mod)]
    if name == "ehdiag" and "--diag-only" not in sys.argv:
        variants.append(("eh", Projection(w, False).eval()))
    for name, mod in variants:
        for width in (4, 8, 16):
            b = 2 * width * (5 if name.startswith("eh") else 1)
            ep = torch.export.export(
                mod, (torch.zeros(b, w.shape[1], dtype=torch.float16),)
            ).run_decompositions(get_decomp_table())
            TorchConverter().add_exported_program(ep).to_coreai().save_asset(
                d / f"{name}-{width}.aimodel"
            )
