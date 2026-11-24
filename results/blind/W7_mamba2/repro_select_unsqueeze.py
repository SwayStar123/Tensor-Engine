"""Repro: the recurrent scan's per-step write dt[:, t].unsqueeze(-1) * x[:, t] (a per-head scalar broadcast over the
head's channels, after selecting one position) is refused: the inserted axis is read as a position axis."""
import torch
from torch import nn

from tensor_engine import trace

HEADS = 2


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.x = nn.Linear(3, width, bias=False)
        self.dt = nn.Linear(3, HEADS, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        x = self.x(u)
        x = x.reshape(x.shape[0], x.shape[1], HEADS, x.shape[2] // HEADS)
        dt = torch.sigmoid(self.dt(u))
        y = dt[:, 0].unsqueeze(-1) * x[:, 0]
        return self.out(y.reshape(y.shape[0], -1))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
