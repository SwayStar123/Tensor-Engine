"""ConvNeXt reference channels-first LayerNorm (mean / var over dim 1 of NCHW, written out) after a conv stem."""
import torch
import torch.nn as nn

from tensor_engine import LION, derive_for, trace


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 2, stride=2)
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        x = self.stem(x)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + 1e-6)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return self.head(x.mean([-2, -1]))


traced = trace(lambda width: Net(width), lambda m: (torch.randn(4, 3, 8, 8),), None, {"x": "BCHW"},
               axes={"width": (32, 64)})
derive_for(traced.graph, LION)
print("traced and derived")
