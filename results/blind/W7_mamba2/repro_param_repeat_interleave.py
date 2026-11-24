"""Repro: Mamba-2's per-head skip D broadcast to the head's channels, x * D.repeat_interleave(headdim), is refused:
repeat_interleave of a parameter is not an elementwise map."""
import torch
from torch import nn

from tensor_engine import trace

HEADDIM = 8


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.D = nn.Parameter(torch.ones(width // HEADDIM))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        return self.out(self.inp(u) * self.D.repeat_interleave(HEADDIM))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
