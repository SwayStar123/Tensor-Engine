"""Attention whose per-head size is width / heads (the DiT case's block), and per-head maps without attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.primitives.grouped import grouped_linear

FEATURES, CLASSES = 16, 4


def example(_model):
    return (torch.randn(2, 8, FEATURES),)


class Scores(nn.Module):
    """Separate q / k / v projections split into heads by hand, `F.scaled_dot_product_attention`."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.inp = nn.Linear(FEATURES, width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))
        self.out = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = self.inp(x)
        b, n, c = h.shape
        q, k, v = (f(h).view(b, n, self.heads, c // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.out(h + self.o(y))


class Fused(nn.Module):
    """The DiT case's attention: `nn.MultiheadAttention` (fused q / k / v projection)."""

    def __init__(self, width, heads):
        super().__init__()
        self.inp = nn.Linear(FEATURES, width)
        self.mha = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = self.inp(x)
        return self.out(h + self.mha(h, h, h, need_weights=False)[0])


class Grouped(nn.Module):
    """No attention: one width / heads square matrix per head (a block-diagonal map)."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.inp = nn.Linear(FEATURES, width)
        self.block = nn.Parameter(torch.randn(heads, width // heads, width // heads))
        self.out = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = self.inp(x)
        b, n, c = h.shape
        y = grouped_linear(h.view(b, n, self.heads, c // self.heads), self.block, batched=True)
        return self.out(h + y.reshape(b, n, c))
