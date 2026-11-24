"""Repro (internal error): the state write x_t outer B_t as x.unsqueeze(-1) * B.unsqueeze(2), both operands
broadcast, gives a duplicate engine tensor name (ValueError from graph._tensor, wrapped as a FrontendError)."""
import torch
from torch import nn

from tensor_engine import trace

N = 4


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.x = nn.Linear(3, width, bias=False)
        self.B = nn.Linear(3, N, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        state = self.x(u).unsqueeze(-1) * self.B(u).unsqueeze(2)
        return self.out(state.sum(-1))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"u": "BTF"}, axes={"width": (32, 64)})
print("traced")
