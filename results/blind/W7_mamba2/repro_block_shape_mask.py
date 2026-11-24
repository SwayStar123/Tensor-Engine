"""Repro: a residual block building its causal mask from its input's runtime length (Mamba-2's ssd_minimal:
torch.tril(torch.ones(T, T))) is refused by the depth-stack check, which traces the block symbolically."""
import torch
from torch import nn

from tensor_engine import trace


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, h):
        t = h.shape[1]
        mask = torch.tril(torch.ones(t, t))
        return h + torch.einsum("ls,bsd->bld", mask, self.lin(h))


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


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)})
print("traced")
