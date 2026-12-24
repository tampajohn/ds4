"""Fixed 16x16 patch Qwen4 vision encoder, and one batched PLE projection probe."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai_torch._compression.custom_layers import constexpr_blockwise_shift_scale
from export import Slice
from torch import nn
from torch.nn import functional as F

d = Path(sys.argv[1])
int8 = "--int8" in sys.argv
explicit = "--explicit" in sys.argv
meta = json.loads((d / "vision.json").read_text())


def tensor(name):
    shape, kind, offset = meta[name]
    assert kind in ("F32", "BF16")
    buf = np.memmap(
        d / "vision.gguf",
        dtype="<f4" if kind == "F32" else "<u2",
        mode="c",
        shape=tuple(reversed(shape)),
        offset=offset,
    )
    t = torch.from_numpy(buf)
    return t if kind == "F32" else t.view(torch.bfloat16).float()


class Linear(Slice):
    def __init__(self, name):
        w = tensor(name + ".weight")
        if int8:
            nn.Module.__init__(self)
            s = (w.abs().amax(1, keepdim=True) / 127).clamp(min=1e-7).half()
            self.register_buffer("scale", s)
            self.register_buffer(
                "codes", (w / s.float()).round().clamp(-127, 127).to(torch.int8)
            )
        else:
            super().__init__(w)
        self.register_buffer("bias", tensor(name + ".bias").half())

    def forward(self, x):
        weight = constexpr_blockwise_shift_scale(
            self.codes, self.scale, None, None, torch.int8 if int8 else torch.int4
        )
        return F.linear(x, weight) + self.bias


class Norm(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.register_buffer("w", tensor(name + ".weight").half())
        self.register_buffer("b", tensor(name + ".bias").half())

    def forward(self, x):
        if explicit:
            z = x - x.mean(-1, keepdim=True)
            return (
                z * torch.rsqrt((z * z).mean(-1, keepdim=True) + 1e-6) * self.w + self.b
            )
        return F.layer_norm(x, (1152,), self.w, self.b, 1e-6)


def ordered(x):
    return x.reshape(8, 2, 8, 2, -1).transpose(1, 2).reshape(256, -1)


class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        w = tensor("v.patch_embd.weight") + tensor("v.patch_embd.weight.1")
        self.register_buffer("w", w.reshape(1152, 768).half())
        pos = tensor("v.position_embd.weight").T.reshape(1, 1152, 48, 48)
        pos = (
            F.interpolate(pos, (16, 16), mode="bilinear", align_corners=True)
            .squeeze(0)
            .permute(1, 2, 0)
        )
        self.register_buffer(
            "bias", (ordered(pos) + tensor("v.patch_embd.bias")).half()
        )

    def forward(self, x):
        return F.linear(x, self.w) + self.bias


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        name = f"v.blk.{i}."
        self.n1 = Norm(name + "ln1")
        self.n2 = Norm(name + "ln2")
        self.qkv = Linear(name + "attn_qkv")
        self.out = Linear(name + "attn_out")
        self.up = Linear(name + "ffn_up")
        self.down = Linear(name + "ffn_down")
        y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
        inv = 10000 ** (-torch.arange(18) / 18)
        angle = torch.cat([ordered(y) * inv, ordered(x) * inv], -1)
        self.register_buffer("co", angle.cos().half())
        self.register_buffer("si", angle.sin().half())

    def forward(self, x):
        def rotate(z):
            a, b = z.chunk(2, -1)
            return torch.cat([a * self.co - b * self.si, b * self.co + a * self.si], -1)

        if explicit:
            q, k, v = (
                a.reshape(1, 256, 16, 72).transpose(1, 2)
                for a in self.qkv(self.n1(x)).chunk(3, -1)
            )
            att = torch.softmax(
                (rotate(q) * (72**-0.5)) @ rotate(k).transpose(-1, -2), -1
            )
            h = x + self.out((att @ v).transpose(1, 2).reshape(256, 1152))
            up = self.up(self.n2(h))
            return h + self.down(
                0.5
                * up
                * (1 + torch.tanh((0.79788456 * up) * (1 + 0.044715 * up * up)))
            )
        q, k, v = (
            self.qkv(self.n1(x)).reshape(256, 3, 16, 72).permute(1, 2, 0, 3).unbind(0)
        )
        att = torch.softmax((rotate(q) * (72**-0.5)) @ rotate(k).transpose(1, 2), -1)
        h = x + self.out((att @ v).transpose(0, 1).reshape(256, 1152))
        return h + self.down(F.gelu(self.up(self.n2(h)), approximate="tanh"))


class Merge(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = Norm("v.post_ln")
        self.up = Linear("mm.0")
        self.down = Linear("mm.2")

    def forward(self, x):
        return self.down(F.gelu(self.up(self.norm(x).reshape(64, 4608))))


class PLE(Slice):
    def forward(self, x):
        weight = constexpr_blockwise_shift_scale(
            self.codes, self.scale, None, None, torch.int4
        )
        return F.linear(x, weight)


def export(mod, name, width):
    ep = torch.export.export(
        mod.eval(), (torch.zeros(256, width, dtype=torch.float16),)
    ).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(
        d / (name + ".aimodel")
    )
    print(name, flush=True)


if "--ple" not in sys.argv:
    export(Patch(), "image0", 768)
    for i in range(27):
        export(Block(i), f"image{i + 1}", 1152)
    export(Merge(), "image28", 1152)
w = (
    torch.from_numpy(
        np.memmap(d / "ple.bf16", dtype="<u2", mode="c", shape=(10240, 2048))
    )
    .view(torch.bfloat16)
    .float()
)
assert torch.isfinite(w).all() and w.abs().max() < 100
export(PLE(w), "ple", 2048)
