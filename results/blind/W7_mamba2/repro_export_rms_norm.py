"""Repro: a forward FX cannot trace symbolically (a reshape by *x.shape[:2]) falls back to torch.export, whose graph
holds torch.rms_norm from nn.RMSNorm, which the frontend does not support (FX traces the same module fine)."""
import torch
from torch import nn

from tensor_engine import trace


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.norm(self.inp(x))
        return self.out(h.reshape(*h.shape[:2], -1))


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (32, 64)})
print("traced")
