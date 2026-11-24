"""Repro: one attention block traced along two axes, width (model dim n) and heads (H), so head_dim = n / H.
Expected: derives (each axis alone does); observed: ValueError 'term 0 of 2 (expected 1)' in the scores contraction's
delta rule (rulelang/semantics.py), a Python crash inside derive_for."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, trace


class Repro(nn.Module):
    def __init__(self, width=32, heads=2):
        super().__init__()
        self.heads = heads
        self.inp = nn.Linear(16, width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.inp(x)
        b, n, c = h.shape
        q, k, v = (f(h).view(b, n, self.heads, c // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.out(h + self.o(y))


traced = trace(lambda **kw: Repro(**kw), lambda _m: (torch.randn(2, 8, 16),), None, {"x": "BTF"},
               axes={"width": (32, 64), "heads": (2, 4)})
derive_for(traced.graph, ADAM)
print("DERIVED")
