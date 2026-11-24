"""Repro: Mamba-2's fused in_proj, one Linear to (z, xBC, dt) split by sizes, has an output size 2 e n + 2 N + e n / P
that is no power law of width, and is refused."""
import torch
from torch import nn

from tensor_engine import trace

N = 8


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.width = width
        self.inp = nn.Linear(3, width, bias=False)
        self.in_proj = nn.Linear(width, 2 * width + N, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        z, x, b = torch.split(self.in_proj(self.inp(x)), [self.width, self.width, N], dim=-1)
        return self.out(z * x + b.sum(-1, keepdim=True))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (32, 64)})
print("traced")
