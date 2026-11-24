"""Repro: ssd_minimal's multi-operand einsum (C, B, L, X in one call) is not lowered."""
import torch
from torch import nn

from tensor_engine import trace


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.c = nn.Linear(3, 4, bias=False)
        self.b = nn.Linear(3, 4, bias=False)
        self.x = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        return self.out(torch.einsum("bln,bsn,bsp->blp", self.c(u), self.b(u), self.x(u)))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
