"""Build the independent short-context, text-only Qwen4 predictor."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from coreai_torch import TorchConverter, get_decomp_table
from coreai_torch._compression.custom_layers import constexpr_blockwise_shift_scale
from export import Slice
from torch import nn

import gguf

torch.set_num_threads(4)
D = Path(sys.argv[2])
B = 16
T = 192
ts = {
    t.name[7:-7]: t
    for t in gguf.GGUFReader(sys.argv[1]).tensors
    if t.name.startswith("blk.40.")
}


def weight(name, start=None):
    t = ts[name]
    raw = t.data if start is None else t.data[start : start + 16]
    a = gguf.quants.dequantize(raw, t.tensor_type)
    return torch.from_numpy(np.array(a, dtype="f", copy=True))


class Linear(Slice):
    def __init__(self, w, bank=False):
        super().__init__(w)
        self.refine = "residual" in sys.argv and not bank
        if self.refine:
            extra = Slice(w - self.codes.float() * self.scale.float())
            self.codes = torch.cat((self.codes, extra.codes))
            self.scale = torch.cat((self.scale, extra.scale))

    def forward(self, x):
        w = constexpr_blockwise_shift_scale(
            self.codes, self.scale, None, None, torch.int4
        )
        y = F.linear(x, w)
        if self.refine:
            main, delta = y.chunk(2, -1)
            return main + delta
        return y


class Experts(nn.Module):
    def __init__(self, i):
        super().__init__()
        gu = torch.cat(
            [
                weight("ffn_" + p + "_exps", i).reshape(8192, 2048)
                for p in ("gate", "up")
            ]
        )
        self.gu = Linear(gu, bank=True)
        self.down = Linear(
            weight("ffn_down_exps", i).permute(1, 0, 2).reshape(2048, 8192), bank=True
        )
        self.i = i

    def forward(self, x):
        h, p, acc = x.split([2048, 256, 2048], 1)
        g, u = self.gu(h).chunk(2, 1)
        mid = (F.silu(g) * u).reshape(B, 16, 512) * p[:, self.i : self.i + 16, None]
        return torch.cat((h, p, acc + self.down(mid.reshape(B, 8192))), 1)


def save(tag, mod, shapes):
    print(tag, flush=True)
    args = tuple(torch.zeros(*s, dtype=torch.float16) for s in shapes)
    ep = torch.export.export(mod.eval(), args).run_decompositions(get_decomp_table())
    TorchConverter().add_exported_program(ep).to_coreai().save_asset(
        D / (tag + ".aimodel")
    )


if "experts" in sys.argv:
    for i in range(0, 256, 16):
        save(f"bank{i}", Experts(i), [(B, 4352)])


def rms(x, w):
    return (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)) * w


class Mix(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.register_buffer("norm", weight(name + "_norm").half().reshape(1, 4, 2048))
        self.up = Linear(weight(name + "_up"))
        self.head = name.startswith("nextn")
        down = weight(name + ("_down" if self.head else "_down_inject"))
        self.down = Linear(down[:256])
        if not self.head:
            self.register_buffer("inject", down[256:].half())

    def forward(self, r):
        x = rms(r.reshape(-1, 4, 2048), self.norm)
        xn = x.flatten(1)
        gate = self.up(F.silu(self.down(xn) * 0.25)).reshape(-1, 4, 2048)
        h = (x * gate.sigmoid()).mean(1)
        if self.head:
            return h
        return h, 2 * (F.linear(xn, self.inject) * 0.25).sigmoid()


class Pre(nn.Module):
    def __init__(self):
        super().__init__()
        for n, key in [
            ("en", "nextn.enorm"),
            ("hn", "nextn.hnorm"),
            ("qn", "attn_q_norm"),
            ("kn", "attn_k_norm"),
        ]:
            self.register_buffer(n, weight(key).half())
        w = weight("nextn.eh_proj")
        diag = w[:, 2048:].diagonal()
        self.register_buffer("diag", diag.clone().half())
        diag.zero_()
        self.eh = Linear(w)
        self.mix = Mix("hc_attn")
        self.qkv = Linear(torch.cat([weight("attn_" + s) for s in "qkv"]))

    def forward(self, x):
        e, h, c, s = x.split([2048, 8192, 32, 32], 1)
        e = rms(e, self.en).unsqueeze(1).expand(-1, 4, -1)
        h = rms(h, self.hn).reshape(-1, 4, 2048)
        r = (
            self.eh(torch.cat((e, h), 2).reshape(-1, 4096)).reshape(-1, 4, 2048)
            + h * self.diag
        )
        m, inj = self.mix(r)
        qg, k, v = self.qkv(m).split([8192, 512, 512], 1)
        q, g = qg.reshape(-1, 16, 512).chunk(2, 2)

        def rotate(a):
            u, b, t = a.split([32, 32, 192], 2)
            return torch.cat(
                (
                    u * c[:, None, :] - b * s[:, None, :],
                    b * c[:, None, :] + u * s[:, None, :],
                    t,
                ),
                2,
            ).flatten(1)

        q = rotate(rms(q, self.qn))
        k = rotate(rms(k.reshape(-1, 2, 256), self.kn))
        return torch.cat((r.flatten(1), inj, q, g.flatten(1), k, v), 1)


class Attention(nn.Module):
    def forward(self, q, kv, mask):
        k, v = kv.reshape(B, T, 2, 2, 256).unbind(2)
        q = q.reshape(B, 2, 8, 256)
        logits = torch.matmul(q, k.permute(0, 2, 3, 1)) * 0.0625
        a = F.softmax(logits + mask.reshape(B, 1, 1, T), -1)
        return torch.matmul(a, v.transpose(1, 2)).reshape(B, 4096)


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = Linear(weight("attn_output"))
        self.mix = Mix("hc_ffn")
        self.register_buffer("router", weight("ffn_gate_inp").half())
        self.register_buffer("sg", weight("ffn_gate_inp_shexp").half())
        self.gu = Linear(
            torch.cat([weight("ffn_" + s + "_shexp") for s in ("gate", "up")])
        )
        self.down = Linear(weight("ffn_down_shexp"))

    def forward(self, x, o):
        r, inj, _q, gate, _kv = x.split([8192, 4, 4096, 4096, 1024], 1)
        r = r.reshape(B, 4, 2048) + inj.unsqueeze(2) * self.out(
            o * gate.sigmoid()
        ).unsqueeze(1)
        h, j = self.mix(r)
        logits = F.linear(h, self.router)
        work = logits
        ids = torch.arange(256, dtype=torch.float16)
        for _ in range(8):
            best = work.amax(1, keepdim=True)
            winner = torch.where(work == best, ids, 256.0).amin(1, keepdim=True)
            work = torch.where(ids == winner, -60000.0, work)
        p = F.softmax(torch.where(work == -60000.0, logits, -60000.0), 1)
        g, u = self.gu(h).chunk(2, 1)
        shared = self.down(F.silu(g) * u) * F.linear(h, self.sg).sigmoid()
        return torch.cat((h, p, shared, r.flatten(1), j), 1)


class Post(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = Mix("nextn.hc_head")

    def forward(self, x, z):
        r, j = x.split([8192, 4], 1)
        return self.mix(r.reshape(B, 4, 2048) + j.unsqueeze(2) * z[:, None, 2304:])


if "core" in sys.argv:
    save("pre", Pre(), [(2 * B, 10304)])
    save("att", Attention(), [(B, 4096), (B, T, 1024), (B, T)])
    save("route", Route(), [(B, 17412), (B, 4096)])
    save("post", Post(), [(B, 8196), (B, 4352)])
