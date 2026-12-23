"""Convert just the Qwen4 MTP prefix head to signed per-channel INT4."""

import argparse
from pathlib import Path

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai_torch._compression.custom_layers import constexpr_blockwise_shift_scale
from torch import nn


class Slice(nn.Module):
    def __init__(self, w):
        super().__init__()
        s = (w.abs().amax(1, keepdim=True) / 7).clamp(min=1e-7).half()
        codes = (w / s.float()).round().clamp(-7, 7).to(torch.int8)
        self.register_buffer("codes", codes)
        self.register_buffer("scale", s)

    def forward(self, x):
        w = constexpr_blockwise_shift_scale(
            self.codes, self.scale, None, None, torch.int4
        )
        z = nn.functional.linear(x, w).reshape(x.shape[0], -1, 128)
        # Indices within a group are exact in FP16.
        v = z.amax(-1)
        index = torch.arange(128, dtype=torch.float16)
        i = torch.where(z == v.unsqueeze(-1), index, 0.0).amax(-1)
        return torch.stack([v, i.half()], -1)


class Head(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.slices = nn.ModuleList(Slice(block) for block in w.split(16384))

    def forward(self, x):
        return torch.cat([s(x) for s in self.slices], 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=8)
    p.add_argument(
        "--rows", type=int, choices=(16384, 32768, 65536, 98304), default=98304
    )
    args = p.parse_args()
    raw = np.memmap(args.weights, dtype="<u2", mode="c", shape=(args.rows, 2048))
    w = torch.from_numpy(raw).view(torch.bfloat16).float()
    assert torch.isfinite(w).all() and w.abs().max() < 100 and w.abs().amax(1).min() > 0
    head = Head(w).eval()
    ep = torch.export.export(
        head, (torch.zeros(args.batch, 2048, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(args.output)
