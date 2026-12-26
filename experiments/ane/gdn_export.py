"""Extract 30 independent Gated DeltaNet gates and export residual INT4."""

import sys
from pathlib import Path

mode, src, d = sys.argv[1:]
d = Path(d)
d.mkdir(exist_ok=True)
layers = [i for i in range(40) if i % 4 != 3]
if mode == "extract":
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(src).tensors}
    with open(src, "rb") as f:
        for i in layers:
            t = tensors[f"blk.{i}.attn_qkv_gate.weight"]
            assert list(t.shape) == [2048, 12288] and t.tensor_type.name == "BF16"
            f.seek(t.data_offset + 8192 * 2048 * 2)
            (d / f"{i}.bf16").write_bytes(f.read(4096 * 2048 * 2))
    sys.exit()
if mode not in ("export", "single"):
    raise ValueError(mode)
import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from quant_pair import Linear, Pair

for i in layers:
    w = (
        torch.from_numpy(np.fromfile(Path(src) / f"{i}.bf16", dtype="<u2"))
        .view(torch.bfloat16)
        .reshape(4096, 2048)
        .float()
    )
    assert torch.isfinite(w).all()
    if mode == "single":
        mod = Linear(w)
        residual = w - mod.codes.float() * mod.scale.float()
        residual.half().numpy().tofile(d / f"{i}.residual")
    else:
        mod = Pair(w)
    ep = torch.export.export(
        mod.eval(), (torch.zeros(128, 2048, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(d / f"{i}.aimodel")
