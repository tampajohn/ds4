"""Static halves of Qwen4 block zero. One 128-token suffix at a time."""

import sys
from pathlib import Path

mode, src, dst = sys.argv[1:]
d = Path(dst)
d.mkdir(exist_ok=True)
shapes = {
    "hc_attn_norm": (8192,),
    "hc_attn_down_inject": (260, 8192),
    "hc_attn_up": (8192, 256),
    "attn_qkv_gate": (12288, 2048),
    "ssm_beta_alpha": (64, 2048),
    "ssm_out": (2048, 4096),
    "hc_ffn_norm": (8192,),
    "hc_ffn_down_inject": (260, 8192),
    "hc_ffn_up": (8192, 256),
    "ffn_gate_shexp": (512, 2048),
    "ffn_up_shexp": (512, 2048),
    "ffn_down_shexp": (2048, 512),
}
if mode == "extract":
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(src).tensors}
    for key, shape in shapes.items():
        t = tensors[f"blk.0.{key}.weight"]
        assert tuple(reversed(t.shape)) == shape and t.tensor_type.name == (
            "F32" if len(shape) == 1 else "BF16"
        )
        t.data.tofile(d / key)
    sys.exit()
if mode not in ("pair", "half"):
    raise ValueError(mode)

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from quant_pair import Pair
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)


def weight(key):
    shape = shapes[key]
    a = np.fromfile(Path(src) / key, dtype="<f4" if len(shape) == 1 else "<u2")
    if len(shape) > 1:
        a = (a.astype("<u4") << 16).view("<f4")
    return torch.from_numpy(a).reshape(shape)


def dense(w):
    if mode == "pair":
        return Pair(w)
    layer = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.float16)
    layer.weight.data.copy_(w)
    return layer


class Mix(nn.Module):
    def __init__(self, kind):
        super().__init__()
        prefix = "hc_" + kind
        self.register_buffer(
            "gamma", weight(prefix + "_norm").half().reshape(1, 4, 2048)
        )
        down = weight(prefix + "_down_inject")
        self.down = dense(down[:256])
        self.register_buffer("inject", down[256:].half())
        self.up = dense(weight(prefix + "_up"))

    def forward(self, r):
        # Scaling both terms protects small embedding squares in FP16.
        a = r * 16
        xn = (a * torch.rsqrt((a * a).mean(-1, keepdim=True) + 0.000256)) * self.gamma
        flat = xn.reshape(128, 8192)
        gates = self.up(F.silu(self.down(flat) * 0.25)).reshape(128, 4, 2048)
        return (xn * torch.sigmoid(gates)).mean(1), F.linear(flat, self.inject)


class Front(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = Mix("attn")
        self.qkvz = dense(weight("attn_qkv_gate"))
        self.register_buffer("ba", weight("ssm_beta_alpha").half())

    def forward(self, x):
        mixed, inj = self.mix(torch.stack([x, x, x, x], dim=1))
        return torch.cat([self.qkvz(mixed), F.linear(mixed, self.ba), inj], dim=1)


class Tail(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = dense(weight("ssm_out"))
        self.mix = Mix("ffn")
        self.mid = dense(torch.cat([weight("ffn_gate_shexp"), weight("ffn_up_shexp")]))
        self.down = dense(weight("ffn_down_shexp"))

    def forward(self, x):
        emb = x[:, :2048].reshape(128, 1, 2048)
        y = self.out(x[:, 2048:6144]).reshape(128, 1, 2048)
        r = emb + y * (2 * torch.sigmoid(x[:, 6144:].reshape(128, 4, 1) * 0.25))
        mixed, inj = self.mix(r)
        gate, up = self.mid(mixed).chunk(2, dim=-1)
        shared = self.down(F.silu(gate) * up)
        return torch.cat([r.reshape(128, 8192), mixed, shared, inj], dim=1)


for name, model, width in [("front", Front(), 2048), ("tail", Tail(), 6148)]:
    ep = torch.export.export(
        model.eval(), (torch.zeros(128, width, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(
        d / f"{name}.aimodel"
    )
    print(name, flush=True)
