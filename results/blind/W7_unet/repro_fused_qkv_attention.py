import math

import torch
import torch.nn as nn

from tensor_engine import trace

HEADS = 2


class Attention(nn.Module):
    """improved-DDPM AttentionBlock (QKVAttentionLegacy): fused 1x1 Conv1d qkv, per-head reshape and split."""

    def __init__(self, width):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width)
        self.qkv = nn.Conv1d(width, 3 * width, 1)
        self.proj_out = nn.Conv1d(width, width, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        flat = x.reshape(b, c, height * width)
        qkv = self.qkv(self.norm(flat)).reshape(b * HEADS, 3 * c // HEADS, height * width)
        q, k, v = qkv.split(c // HEADS, dim=1)
        scale = 1.0 / math.sqrt(math.sqrt(c // HEADS))
        weight = torch.softmax(torch.einsum("bct,bcs->bts", q * scale, k * scale), dim=-1)
        a = torch.einsum("bts,bcs->bct", weight, v).reshape(b, c, height * width)
        return self.out((flat + self.proj_out(a)).reshape(b, c, height, width))


trace(Attention, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
print("TRACED")
