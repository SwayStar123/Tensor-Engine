"""Bisect the attention-reshape refusal: conv tokens -> [extra op] -> Linear -> head split."""
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Base(nn.Module):
    EXTRA = "none"

    def __init__(self, width):
        super().__init__()
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.pos = nn.Parameter(torch.randn(1, 16, width), requires_grad=False)
        self.pos_trained = nn.Parameter(torch.randn(1, 16, width))
        self.cond = nn.Linear(8, 2 * width)
        self.q = nn.Linear(width, width)

    def forward(self, x, c):
        h = self.patch(x).flatten(2).transpose(1, 2)
        if self.EXTRA == "frozen_pos":
            h = h + self.pos
        if self.EXTRA == "trained_pos":
            h = h + self.pos_trained
        if self.EXTRA in ("layernorm", "modulate"):
            h = F.layer_norm(h, h.shape[-1:], eps=1e-6)
        if self.EXTRA == "modulate":
            shift, scale = self.cond(c).chunk(2, dim=1)
            h = h * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        if self.EXTRA == "gate":
            shift, scale = self.cond(c).chunk(2, dim=1)
            h = h + scale.unsqueeze(1) * h
        b, n, ch = h.shape
        return self.q(h).reshape(b, n, 2, ch // 2).sum(-1)


for extra in ("frozen_pos", "trained_pos", "layernorm", "modulate", "gate"):
    cls = type(extra, (Base,), {"EXTRA": extra})
    try:
        trace(cls, lambda _m: (torch.randn(2, 4, 8, 8), torch.randn(2, 8)), (32, 64), {"x": "BCHW", "c": "BF"})
        print(f"== {extra}: TRACED")
    except Exception as error:
        print(f"== {extra}: {type(error).__name__}: {error}")
