"""exp of a linear map of a LayerNorm output (a VAE's exp(logvar / 2)) is refused; exp of a linear map of data traces."""
import torch
from torch import nn

from tensor_engine import trace


class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(16, width)
        self.norm = nn.LayerNorm(width)
        self.b = nn.Linear(width, 4)
        self.c = nn.Linear(4, 16)

    def forward(self, x):
        return self.c(torch.exp(self.b(self.norm(self.a(x)))))


trace(M, lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"})
