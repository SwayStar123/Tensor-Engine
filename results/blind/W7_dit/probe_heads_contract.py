"""Bisect the attention-scores delta crash: plain attention blocks under width / heads axes; trace + derive_for."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, trace


class MHA(nn.Module):
    def __init__(self, width=32, heads=2):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.mha = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.inp(x)
        return self.out(h + self.mha(h, h, h, need_weights=False)[0])


class SDPA(nn.Module):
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


RUNS = {
    "mha/width+heads": (MHA, {"width": (32, 64), "heads": (2, 4)}),
    "mha/width": (MHA, {"width": (32, 64)}),
    "mha/heads": (MHA, {"heads": (2, 4)}),
    "sdpa/width+heads": (SDPA, {"width": (32, 64), "heads": (2, 4)}),
    "sdpa/heads": (SDPA, {"heads": (2, 4)}),
}
for name, (cls, axes) in RUNS.items():
    try:
        traced = trace(lambda **kw: cls(**kw), lambda _m: (torch.randn(2, 8, 16),), None, {"x": "BTF"}, axes=axes)
        derive_for(traced.graph, ADAM)
        print(f"== {name}: DERIVED")
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}")
