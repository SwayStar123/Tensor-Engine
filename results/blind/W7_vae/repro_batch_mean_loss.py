"""A forward returning the batch-mean loss (a scalar) is refused: mean over the batch axis."""
import torch
from torch import nn

from tensor_engine import trace


class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(16, width)
        self.b = nn.Linear(width, 16)

    def forward(self, x):
        return ((self.b(torch.relu(self.a(x))) - x) ** 2).mean()


trace(M, lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"})
