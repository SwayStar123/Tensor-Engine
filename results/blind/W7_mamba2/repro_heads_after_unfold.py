"""Repro: splitting channels into (heads, headdim) after a causal conv written with unfold (Mamba-2's x after its short
conv, before the per-head dt scaling) is refused: the tensor's recorded physical layout has no redistribution rule."""
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import trace

HEADS, K = 2, 4


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.taps = nn.Parameter(torch.randn(width, K) / 2)
        self.dt = nn.Linear(3, HEADS, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        x = (F.pad(self.inp(u), (0, 0, K - 1, 0)).unfold(1, K, 1) * self.taps).sum(-1)
        x = x.reshape(x.shape[0], x.shape[1], HEADS, x.shape[2] // HEADS)
        y = torch.sigmoid(self.dt(u)).unsqueeze(-1) * x
        return self.out(y.reshape(y.shape[0], y.shape[1], -1))


trace(Model, lambda m: (torch.randn(2, 6, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
