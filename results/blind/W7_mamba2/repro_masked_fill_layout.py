"""Repro: ssd_minimal's segment-sum mask, masked_fill(~tril, -inf) on a (batch, heads, T, T) tensor built from a
transposed cumsum, is refused on its physical layout."""
import torch
from torch import nn

from tensor_engine import trace

T = 4
MASK = torch.tril(torch.ones(T, T, dtype=torch.bool))


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.a = nn.Linear(3, 2, bias=False)
        self.x = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        cs = torch.cumsum(torch.sigmoid(self.a(u)), dim=1).transpose(1, 2)
        L = torch.exp((cs.unsqueeze(-1) - cs.unsqueeze(-2)).masked_fill(~MASK, -torch.inf))
        return self.out(torch.einsum("bls,bsp->blp", L.mean(1), self.x(u)))


trace(Model, lambda m: (torch.randn(2, T, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
