"""Repro: Mamba's decay exp(dt A) with dt = softplus(.) >= 0 and A < 0 lies in (0, 1], but exp of a nonpositive input
is refused (here A = -1: exp(-softplus(W h)), which equals sigmoid(-W h), h an RMSNorm output)."""
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import trace


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.gate = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.norm(self.inp(x))
        return self.out(h * torch.exp(-F.softplus(self.gate(h))))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (32, 64)})
print("traced")
