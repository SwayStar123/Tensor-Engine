"""Repro: Mamba-2's per-head state write x_t (heads, headdim) outer B_t (state), B broadcast over two inserted axes
(B.unsqueeze(2).unsqueeze(2)), is refused: an inserted axis followed by another inserted axis is read as a position."""
import torch
from torch import nn

from tensor_engine import trace

HEADS, N = 2, 4


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.x = nn.Linear(3, width, bias=False)
        self.B = nn.Linear(3, N, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        x = self.x(u)
        x = x.reshape(x.shape[0], x.shape[1], HEADS, x.shape[2] // HEADS)
        state = x.unsqueeze(-1) * self.B(u).unsqueeze(2).unsqueeze(2)
        return self.out(state.sum(-1).reshape(x.shape[0], x.shape[1], -1))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
