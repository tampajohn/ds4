"""Extract the two PLE projections, then export fixed 128-row Core AI assets."""

import sys
from pathlib import Path

mode, src, dst = sys.argv[1:]
if mode == "extract":
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(src).tensors}
    with open(src, "rb") as f, open(dst, "xb") as out:
        for name, n in [("key", 8192), ("value", 2048)]:
            t = tensors[f"blk.1.ple_{name}.weight"]
            assert list(t.shape) == [2048, n] and t.tensor_type.name == "BF16"
            f.seek(t.data_offset)
            out.write(f.read(n * 2048 * 2))
    sys.exit()
if mode != "export":
    raise ValueError(mode)

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai_torch._compression.custom_layers import constexpr_blockwise_shift_scale
from export import Slice


class Linear(Slice):
    def forward(self, x):
        w = constexpr_blockwise_shift_scale(
            self.codes, self.scale, None, None, torch.int4
        )
        return torch.nn.functional.linear(x, w)


class Pair(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.a = Linear(w)
        self.b = Linear(w - self.a.codes.float() * self.a.scale.float())

    def forward(self, x):
        return self.a(x) + self.b(x)


w = (
    torch.from_numpy(np.fromfile(src, dtype="<u2"))
    .view(torch.bfloat16)
    .reshape(10240, 2048)
    .float()
)
assert torch.isfinite(w).all()
for name, model in [("int4", Linear(w)), ("pair", Pair(w))]:
    ep = torch.export.export(
        model.eval(), (torch.zeros(128, 2048, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(
        Path(dst) / f"ple-{name}.aimodel"
    )
