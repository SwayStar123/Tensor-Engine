"""Repro: Mamba-2's per-head A = -exp(A_log) with A_log = log(Uniform(1, 16)) is refused: exp of a parameter needs a
fixed O(1) initial constant."""
import torch
from torch import nn

from tensor_engine import trace

HEADDIM = 8


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.heads = width // HEADDIM
        self.inp = nn.Linear(3, width, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.heads).uniform_(1.0, 16.0)))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.inp(x)
        h = h.reshape(*h.shape[:2], self.heads, HEADDIM) * -torch.exp(self.A_log).unsqueeze(-1)
        return self.out(h.flatten(2))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (32, 64)})
print("traced")
