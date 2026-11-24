"""Repro: SSD's quadratic form needs exp of a segment sum of decay logs; with each log bounded (here
-sigmoid(.) in (-1, 0)) and a fixed number of positions, exp of the prefix sum is still refused."""
import torch
from torch import nn

from tensor_engine import trace

T = 4


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.a = nn.Linear(3, 1, bias=False)
        self.x = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        decay = torch.exp(torch.cumsum(-torch.sigmoid(self.a(u)), dim=1))
        return self.out(self.x(u) * decay)


trace(Model, lambda m: (torch.randn(2, T, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
