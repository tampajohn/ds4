"""Export the shared SwiGLU path for each of the 40 trunk layers."""

import sys
from pathlib import Path

mode, src, d = sys.argv[1:]
d = Path(d)
d.mkdir(exist_ok=True)
if mode == "extract":
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(src).tensors}
    with open(src, "rb") as f:
        for i in range(40):
            with (d / f"{i}.bf16").open("wb") as out:
                for k in ("gate", "up", "down"):
                    t = tensors[f"blk.{i}.ffn_{k}_shexp.weight"]
                    shape = [512, 2048] if k == "down" else [2048, 512]
                    assert list(t.shape) == shape and t.tensor_type.name == "BF16"
                    f.seek(t.data_offset)
                    out.write(f.read(512 * 2048 * 2))
    sys.exit()
if mode != "export":
    raise ValueError(mode)
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from quant_pair import Pair


class Shared(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.mid = Pair(w[:2].reshape(1024, 2048))
        self.down = Pair(w[2].reshape(2048, 512))

    def forward(self, x):
        g, u = self.mid(x).chunk(2, dim=-1)
        return self.down(torch.nn.functional.silu(g) * u)


torch.set_num_threads(1)
for i in range(40):
    w = (
        torch.from_numpy(np.fromfile(Path(src) / f"{i}.bf16", dtype="<u2"))
        .view(torch.bfloat16)
        .reshape(3, -1)
        .float()
    )
    assert torch.isfinite(w).all()
    ep = torch.export.export(
        Shared(w).eval(), (torch.zeros(512, 2048, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(d / f"{i}.aimodel")
