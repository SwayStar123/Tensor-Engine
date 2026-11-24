"""Repro: Mamba's depthwise causal nn.Conv1d on a token-layout tensor transposed to (B, C, T) (pad K-1, crop to T)
fails the graph-equals-model check: the executor runs the conv on the (B, T, C) layout."""
import torch
from torch import nn

from tensor_engine import trace


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.conv = nn.Conv1d(width, width, 4, groups=width, padding=3, bias=True)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.inp(x).transpose(1, 2)
        return self.out(self.conv(h)[:, :, :x.shape[1]].transpose(1, 2))


trace(Model, lambda m: (torch.randn(2, 6, 3),), None, {"x": "BTF"}, axes={"width": (32, 64)})
print("traced")
