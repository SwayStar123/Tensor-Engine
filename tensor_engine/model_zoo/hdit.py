"""A small Hourglass Diffusion Transformer (HDiT, Crowson et al. 2024), after
k-diffusion's image_transformer_v2.py, written to be torch.fx-traceable (no einops).

Kept from the reference: token merge/split between levels of different width, AdaRMSNorm
conditioning from a mapping network (Fourier features -> GEGLU MLP), cosine-similarity
attention with a learned per-head scale, rotary embeddings on part of each head, GEGLU
feed-forwards, lerp skip connections with a learned factor, zero-initialised output
projections, separate depths for the outer (encoder/decoder) and middle levels. Simplified:
global attention at every level (the reference uses neighbourhood attention at high
resolution), no augmentation or class conditioning.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_models import rope_tables


def float32_linspace(start: float, end: float, steps: int) -> torch.Tensor:
    """`torch.linspace` in float32 by the scalar kernel's arithmetic (the vectorised kernel rounds differently, so the
    rope tables' bytes would depend on the CPU)."""
    first, last = torch.tensor([start, end], dtype=torch.float32, device="cpu")
    if steps == 1:
        return first.reshape(1)
    index = torch.arange(steps, dtype=torch.float32, device="cpu")
    step = (last - first) / (steps - 1)
    return torch.where(index < steps // 2, first + step * index, last - step * (steps - 1 - index))


def zero_init(layer):
    nn.init.zeros_(layer.weight)
    return layer


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class AdaRMSNorm(nn.Module):
    def __init__(self, features, cond_features):
        super().__init__()
        self.features = features
        self.linear = zero_init(nn.Linear(cond_features, features, bias=False))

    def forward(self, x, cond):
        return F.rms_norm(x, (self.features,)) * (self.linear(cond)[:, None, None, :] + 1)


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, d_head, cond_features, grid):
        super().__init__()
        self.d_head, self.n_heads, self.d_model = d_head, d_model // d_head, d_model
        self.norm = AdaRMSNorm(d_model, cond_features)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.scale = nn.Parameter(torch.full([self.n_heads], 10.0))
        self.out_proj = zero_init(nn.Linear(d_model, d_model, bias=False))
        rot = d_head // 2                                            # rotary on half of each head
        freqs = math.pi * float32_linspace(1.0, 10.0, rot // 2)
        pos = float32_linspace(-1, 1, grid)
        yy, xx = torch.meshgrid(pos, pos, indexing="ij")
        angles = torch.cat((yy.flatten()[:, None] * freqs[: rot // 4], xx.flatten()[:, None] * freqs[: rot // 4]), -1)
        cos, sin = rope_tables(torch.cat((angles, angles), dim=-1), self.qkv_proj.weight.device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def rope(self, x):
        rot = self.cos.shape[-1]
        x1, x2 = x[..., :rot], x[..., rot:]
        return torch.cat((x1 * self.cos + rotate_half(x1) * self.sin, x2), dim=-1)

    def forward(self, x, cond):
        B, H, W, C = x.shape
        skip = x
        q, k, v = self.qkv_proj(self.norm(x, cond)).chunk(3, dim=-1)
        q = q.reshape(B, H * W, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(B, H * W, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(B, H * W, self.n_heads, self.d_head).transpose(1, 2)
        sqrt_scale = self.scale.sqrt()[:, None, None]
        q = self.rope(F.normalize(q, dim=-1) * sqrt_scale)
        k = self.rope(F.normalize(k, dim=-1) * sqrt_scale)
        y = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        y = y.transpose(1, 2).reshape(B, H, W, self.d_model)
        return self.out_proj(y) + skip


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model, d_ff, cond_features):
        super().__init__()
        self.norm = AdaRMSNorm(d_model, cond_features)
        self.up_proj = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down_proj = zero_init(nn.Linear(d_ff, d_model, bias=False))

    def forward(self, x, cond):
        a, gate = self.up_proj(self.norm(x, cond)).chunk(2, dim=-1)
        return self.down_proj(a * F.gelu(gate)) + x


class Layer(nn.Module):
    def __init__(self, d_model, d_head, cond_features, grid):
        super().__init__()
        self.attn = SelfAttentionBlock(d_model, d_head, cond_features, grid)
        self.ff = FeedForwardBlock(d_model, 3 * d_model, cond_features)

    def forward(self, x, cond):
        return self.ff(self.attn(x, cond), cond)


class TokenMerge(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.proj = nn.Linear(4 * in_features, out_features, bias=False)

    def forward(self, x):
        B, H, W, C = x.shape
        x = x.reshape(B, H // 2, 2, W // 2, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H // 2, W // 2, 4 * C)
        return self.proj(x)


class TokenSplit(nn.Module):
    def __init__(self, in_features, out_features, skip=True):
        super().__init__()
        self.out_features = out_features
        self.proj = nn.Linear(in_features, 4 * out_features, bias=False)
        self.fac = nn.Parameter(torch.ones(1) * 0.5) if skip else None

    def forward(self, x, skip=None):
        x = self.proj(x)
        B, h, w, _ = x.shape
        x = x.reshape(B, h, w, 2, 2, self.out_features).permute(0, 1, 3, 2, 4, 5).reshape(B, 2 * h, 2 * w, self.out_features)
        return x if self.fac is None else torch.lerp(skip, x, self.fac.to(x.dtype))


class FourierFeatures(nn.Module):
    def __init__(self, out_features, std=1.0):
        super().__init__()
        self.register_buffer("weight", torch.randn(1, out_features // 2) * std)

    def forward(self, t):
        f = 2 * math.pi * t @ self.weight
        return torch.cat((f.cos(), f.sin()), dim=-1)


class MappingBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.up_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.down_proj = zero_init(nn.Linear(d_model, d_model, bias=False))

    def forward(self, x):
        a, gate = self.up_proj(self.norm(x)).chunk(2, dim=-1)
        return self.down_proj(a * F.gelu(gate)) + x


class HDiT(nn.Module):
    """Two levels at 16x16 and 8x8 tokens (32x32 images, patch 2). Widths: ``width`` gives w and 2w,
    or set ``width_outer`` and ``width_mid`` independently; the mapping network has the outer width."""

    def __init__(self, width: int | None = None, d_head: int = 16, image: int = 32, mapping_fixed: bool = False,
                 depth_outer: int = 1, depth_mid: int = 1, width_outer: int | None = None, width_mid: int | None = None):
        super().__init__()
        w0 = width_outer if width_outer is not None else width
        w1 = width_mid if width_mid is not None else 2 * width
        d_map = 64 if mapping_fixed else w0
        grid0, grid1 = image // 2, image // 4
        self.patch_in = TokenMerge(3, w0)
        self.fourier = FourierFeatures(d_map)
        self.time_in = nn.Linear(d_map, d_map, bias=False)
        self.mapping_in = nn.RMSNorm(d_map)
        self.mapping = MappingBlock(d_map)
        self.mapping_out = nn.RMSNorm(d_map)
        self.down = nn.ModuleList([Layer(w0, d_head, d_map, grid0) for _ in range(depth_outer)])
        self.merge = TokenMerge(w0, w1)
        self.mid = nn.ModuleList([Layer(w1, d_head, d_map, grid1) for _ in range(depth_mid)])
        self.split = TokenSplit(w1, w0)
        self.up = nn.ModuleList([Layer(w0, d_head, d_map, grid0) for _ in range(depth_outer)])
        self.out_norm = nn.RMSNorm(w0)
        self.patch_out = TokenSplit(w0, 3, skip=False)
        nn.init.zeros_(self.patch_out.proj.weight)

    def forward(self, x, c_noise):
        cond = self.mapping_out(self.mapping(self.mapping_in(self.time_in(self.fourier(c_noise)))))
        x = self.patch_in(x.movedim(1, -1))
        for layer in self.down:
            x = layer(x, cond)
        skip = x
        x = self.merge(x)
        for layer in self.mid:
            x = layer(x, cond)
        x = self.split(x, skip)
        for layer in self.up:
            x = layer(x, cond)
        return self.patch_out(self.out_norm(x)).movedim(-1, 1)
