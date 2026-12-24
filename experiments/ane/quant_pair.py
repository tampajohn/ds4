import torch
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
