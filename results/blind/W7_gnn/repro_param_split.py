"""A Linear on a concatenation [a, b] written blockwise: its weight split along the input features."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, trace


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Linear(4, width)
        self.pair = nn.Linear(2 * width, width)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        h = self.enc(x)
        w_a, w_b = self.pair.weight.split(h.shape[-1], dim=1)
        return self.head(F.linear(h, w_a, self.pair.bias) + F.linear(torch.relu(h), w_b))


traced = trace(Net, lambda _m: (torch.randn(4, 6, 4),), (32, 64), {"x": "BTF"})
print(derive_for(traced.graph, ADAM))
