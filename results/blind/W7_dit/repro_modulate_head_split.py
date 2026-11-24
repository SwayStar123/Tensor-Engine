"""Repro: adaLN modulation x * (1 + scale[:, None]) + shift[:, None] of a token tensor by a per-example vector, then a
Linear and a head split of its features (DiT's attention input). Expected: traces; observed: FrontendError at the
reshape (the broadcast product records a physical layout the head split then refuses)."""
import torch
import torch.nn as nn

from tensor_engine import trace


class Repro(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.ada = nn.Linear(8, width)
        self.q = nn.Linear(width, width)

    def forward(self, x, c):
        h = self.inp(x) * (1 + self.ada(c).unsqueeze(1))                  # per-example scale of every token
        b, n, ch = h.shape
        return self.q(h).reshape(b, n, 2, ch // 2).sum(-1)      # head split


trace(Repro, lambda _m: (torch.randn(2, 4, 16), torch.randn(2, 8)), (32, 64), {"x": "BTF", "c": "BF"})
print("TRACED")
