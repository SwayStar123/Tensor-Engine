"""Building blocks shared by the frontier replicas (`deepseek_v4.py`, `deepseek_v41.py`, `kimi_k3.py`).

Plain PyTorch, written to trace through `tensor_engine.frontend` (fixed sequence length = the rotary tables' length;
torch.fx cannot slice a buffer by a traced length). Sizes that are fixed in the real models across model sizes stay
fixed here (head dims, the KV latent rank, RoPE dims); sizes that grow with the model grow with ``width`` (heads, the
query latent rank, FFN widths). See docs/research/frontier_*.md for the published shapes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Rotary(nn.Module):
    """Rotate-half RoPE over the last dim with fixed tables covering ``seq`` positions; ``inverse`` rotates back
    (DeepSeek-V4 applies the inverse rotation to the attention output's rope dims)."""

    def __init__(self, dim: int, seq: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        angles = torch.outer(torch.arange(seq).float(), inv)
        self.register_buffer("cos", torch.cat((angles, angles), dim=-1).cos()[:, None, :], persistent=False)
        self.register_buffer("sin", torch.cat((angles, angles), dim=-1).sin()[:, None, :], persistent=False)

    def forward(self, x, inverse: bool = False):          # x: (B, T, H, dim)
        if inverse:
            return x * self.cos - rotate_half(x) * self.sin
        return x * self.cos + rotate_half(x) * self.sin


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def situ_glu(a, b, beta1: float = 4.0, beta2: float = 25.0):
    """Kimi K3's SiTU-GLU: [beta1 tanh(a / beta1) sigmoid(a)] * [beta2 tanh(b / beta2)] (K3 Eq. 12)."""
    return (beta1 * torch.tanh(a / beta1) * torch.sigmoid(a)) * (beta2 * torch.tanh(b / beta2))


class SiTUGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(situ_glu(self.w1(x), self.w3(x)))


class GatedMLA(nn.Module):
    """Multi-head latent attention (DeepSeek-V2/V3, Kimi K2/K3): low-rank query latent (RMSNorm), a fixed-rank KV
    latent (RMSNorm) up-projected to per-head no-rope keys and values, a decoupled rope key shared by all heads, and
    (Kimi K3) a full-rank channel-wise sigmoid output gate. ``rope=0``: NoPE (K3 uses NoPE in every MLA layer)."""

    def __init__(self, d: int, heads: int, seq: int, nope: int = 16, rope: int = 8, vdim: int = 16,
                 q_rank: int | None = None, kv_rank: int = 32, gate: bool = True):
        super().__init__()
        self.h, self.nope, self.rope_dim, self.vdim, self.kv_rank = heads, nope, rope, vdim, kv_rank
        self.wq_a = nn.Linear(d, q_rank or d // 2, bias=False)
        self.q_norm = nn.RMSNorm(q_rank or d // 2)
        self.wq_b = nn.Linear(q_rank or d // 2, heads * (nope + rope), bias=False)
        self.wkv_a = nn.Linear(d, kv_rank + rope, bias=False)
        self.kv_norm = nn.RMSNorm(kv_rank)
        self.wkv_b = nn.Linear(kv_rank, heads * (nope + vdim), bias=False)
        self.wo = nn.Linear(heads * vdim, d, bias=False)
        self.gate = nn.Linear(d, heads * vdim, bias=False) if gate else None
        self.rotary = Rotary(rope, seq) if rope else None

    def forward(self, x):
        B, T, _ = x.shape
        q = self.wq_b(self.q_norm(self.wq_a(x))).view(B, T, self.h, self.nope + self.rope_dim)
        kv = self.wkv_a(x)
        if self.rope_dim:
            c, k_pe = kv.split([self.kv_rank, self.rope_dim], dim=-1)
        else:
            c = kv
        kvb = self.wkv_b(self.kv_norm(c)).view(B, T, self.h, self.nope + self.vdim)
        k_nope, v = kvb.split([self.nope, self.vdim], dim=-1)
        if self.rope_dim:
            q_nope, q_pe = q.split([self.nope, self.rope_dim], dim=-1)
            k_pe = self.rotary(k_pe.view(B, T, 1, self.rope_dim)).repeat_interleave(self.h, dim=2)
            q = torch.cat([q_nope, self.rotary(q_pe)], dim=-1)
            k = torch.cat([k_nope, k_pe], dim=-1)
        else:
            k = k_nope
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.h * self.vdim)
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(x))
        return self.wo(y)
