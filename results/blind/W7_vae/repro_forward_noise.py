"""Reparameterisation noise drawn inside forward (torch.randn_like) is refused as a hand-written random mask."""
import torch
from torch import nn

from tensor_engine import trace


class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(16, width)
        self.b = nn.Linear(width, 16)

    def forward(self, x):
        h = self.a(x)
        return self.b(h + torch.randn_like(h))


trace(M, lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"})
