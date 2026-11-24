"""Bisect 2: conv tokens -> [extra] -> Linear -> head split, with nn.LayerNorm, modulate, a fused qkv split."""
import torch
import torch.nn as nn

import model as M
from tensor_engine import trace


class Base(nn.Module):
    EXTRA = ()

    def __init__(self, width):
        super().__init__()
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.cond = nn.Linear(8, 2 * width)
        self.q = nn.Linear(width, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn = M.Attention(width, 2)

    def forward(self, x, c):
        h = self.patch(x).flatten(2).transpose(1, 2)
        if "norm" in self.EXTRA:
            h = self.norm(h)
        if "modulate" in self.EXTRA:
            shift, scale = self.cond(c).chunk(2, dim=1)
            h = M.modulate(h, shift, scale)
        b, n, ch = h.shape
        if "attention" in self.EXTRA:
            return self.attn(h)
        if "qkv" in self.EXTRA:
            return self.qkv(h).reshape(b, n, 3, 2, ch // 2).sum((2, 3))
        return self.q(h).reshape(b, n, 2, ch // 2).sum(-1)


for extra in (("norm",), ("modulate",), ("qkv",), ("attention",), ("norm", "modulate"), ("norm", "attention"),
              ("modulate", "attention"), ("norm", "modulate", "attention")):
    cls = type("_".join(extra), (Base,), {"EXTRA": extra})
    try:
        trace(cls, lambda _m: (torch.randn(2, 4, 8, 8), torch.randn(2, 8)), (32, 64), {"x": "BCHW", "c": "BF"})
        print(f"== {extra}: TRACED")
    except Exception as error:
        print(f"== {extra}: {type(error).__name__}: {error}")
