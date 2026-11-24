"""Repro: a module-level constant tensor (a causal mask) used inside a depth-stacked block: the builds trace
differently at the captured constant."""
import torch
from torch import nn

from tensor_engine import trace

T = 4
MASK = torch.tril(torch.ones(T, T))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)

    def forward(self, h):
        scores = torch.einsum("bld,bsd->bls", self.a(h), self.b(h)) * MASK
        return h + torch.einsum("bls,bsd->bld", scores, h)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


trace(Model, lambda m: (torch.randn(2, T, 3),), None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)})
print("traced")
