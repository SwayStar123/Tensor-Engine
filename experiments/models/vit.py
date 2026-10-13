"""A small Vision Transformer for 32x32 images (CIFAR-10).

Patch embedding by a strided convolution, a learned position table, pre-norm blocks (multi-head
self-attention, GELU MLP), final LayerNorm, mean pool over patches, linear head. Widening adds heads
at a fixed head size (as the GPT in tensor_engine/model_zoo/torch_models.py).

Written to trace through the frontend as it is today:
  * positions are embedded with nn.Embedding over arange(n_patches) (a learned table added as a raw
    nn.Parameter, ``x + self.pos``, is not supported by the frontend: see the report's proposed diff);
  * the patch grid is folded into one position axis with reshape (``flatten(2)`` of two position axes
    raises in the frontend);
  * mean pooling instead of a CLS token (concatenating along positions is not supported).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.n_head, self.head_dim, self.width = width // head_dim, head_dim, width
        self.ln_1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, mlp_ratio * width)
        self.fc2 = nn.Linear(mlp_ratio * width, width)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln_1(x)).split(self.width, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        return x + self.fc2(F.gelu(self.fc1(self.ln_2(x))))


class ViT(nn.Module):
    def __init__(self, width: int, n_layer: int = 4, head_dim: int = 32, patch: int = 4, image: int = 32,
                 channels: int = 3, classes: int = 10, mlp_ratio: int = 4):
        super().__init__()
        self.n_patches = (image // patch) ** 2
        self.patch_embed = nn.Conv2d(channels, width, patch, stride=patch)
        self.pos_embed = nn.Embedding(self.n_patches, width)
        self.blocks = nn.ModuleList([ViTBlock(width, head_dim, mlp_ratio) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        x = self.patch_embed(x)                                  # (B, width, h, w)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).transpose(1, 2)               # (B, patches, width)
        pos = torch.arange(0, H * W, device=x.device)
        x = x + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x).mean(dim=1))
