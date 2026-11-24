"""Repro: F.layer_norm with normalized_shape read from the input (x.shape[-1:]), a common functional idiom.
Expected: traces like nn.LayerNorm, or a clean FrontendError; observed: TypeError (Python crash) inside the frontend."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Repro(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.q = nn.Linear(width, width)

    def forward(self, x):
        h = self.inp(x)
        return self.q(F.layer_norm(h, h.shape[-1:], eps=1e-6))


trace(Repro, lambda _m: (torch.randn(2, 4, 16),), (32, 64), {"x": "BTF"})
print("TRACED")
