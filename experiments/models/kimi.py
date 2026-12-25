"""Miniature Kimi K3 replica (docs/research/frontier_kimi_k3.md), in plain PyTorch calling the engine's torch-level
primitives so it traces through `tensor_engine.frontend` along width, depth and experts.

Kept from the published model (scaled down; fixed sizes stay fixed: head dim, KV latent rank, short-conv kernel, top-k):
* the 3 : 1 hybrid: a block is 3 KDA layers and 1 Gated-MLA layer (K3: MLA every 4th layer);
* KDA (K3 Eq. 1-6): per-head q / k / v projections (`grouped_linear`: Per-Head Muon orthogonalises each head's block),
  short causal convolutions (`short_conv`) + SiLU, L2-normalised q / k, a sigmoid write strength, a low-rank decay
  logit plus a per-head bias scaled by e^A (A = 0 at init) through the bounded decay exp(-5 sigmoid(.)), the gated
  delta-rule scan (`delta_rule`), a head-wise RMSNorm and a full-rank sigmoid output gate;
* Gated MLA (K3 Eq. 7): low-rank query latent, a fixed-rank KV latent, NoPE, per-head query / key / value
  up-projections (`grouped_linear`), a full-rank channel-wise sigmoid output gate;
* Stable LatentMoE (K3 Eq. 11-14): a down-projection to a latent of half the width, sigmoid router scores on the full
  width renormalised over the top-k (route_scale 1), SiTU-GLU experts in the latent (`grouped_linear`, `route`), an
  RMSNorm on the routed sum, the up-projection, plus 2 shared full-width SiTU-GLU experts; a non-gradient bias buffer
  for the selection, which nothing here writes (it stays zero);
* SiTU-GLU everywhere (beta1 = 4, beta2 = 25);
* depth: Block Attention Residuals (``attnres=True``, `tensor_engine.primitives.depth_*`) or a plain pre-norm residual
  stream (``attnres=False``, for comparison).

Left out (stated): the dense first layer (a block is repeated; the one dense layer is a constant-level difference),
MTP, vision, QK-Clip (exponent-neutral under engine-derived rules, `score_clip`; whether K3 uses it is unknown), and
K3's router-bias balancing: docs/papers/kimi_k3.md anchors no rule for it (docs/research/frontier_kimi_k3.md's Quantile
Balancing note is unanchored), so the replica trains unbalanced and its experts' exposure B k / N is not established.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.activations import bounded_decay
from tensor_engine.torch_ops import delta_rule
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.depth_stack import depth_stack
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import route
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.primitives.rope import rotary

HEAD_DIM = 16
KV_RANK = 16
DECAY_RANK = 8
KERNEL = 4


def situ(a, b, beta1: float = 4.0, beta2: float = 25.0):
    """SiTU-GLU's gate and up combined (K3 Eq. 12)."""
    return (beta1 * torch.tanh(a / beta1) * torch.sigmoid(a)) * (beta2 * torch.tanh(b / beta2))


def per_head(d_in: int, heads: int, dim: int) -> nn.Parameter:
    """A stack of per-head (dim x d_in) matrices (Per-Head Muon: each orthogonalised on its own)."""
    return nn.Parameter(torch.randn(heads, dim, d_in) / d_in ** 0.5)


class KDA(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.heads = d // HEAD_DIM
        h = self.heads
        self.wq, self.wk, self.wv = per_head(d, h, HEAD_DIM), per_head(d, h, HEAD_DIM), per_head(d, h, HEAD_DIM)
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(h, HEAD_DIM, KERNEL) / KERNEL ** 0.5)
                                                 for _ in range(3))
        self.b_proj = nn.Linear(d, h, bias=False)
        self.f_down, self.f_up = nn.Linear(d, DECAY_RANK, bias=False), nn.Linear(DECAY_RANK, h * HEAD_DIM, bias=False)
        self.f_bias = nn.Parameter(torch.randn(h, HEAD_DIM))
        self.A = nn.Parameter(torch.ones(h, 1))                 # e^A at A = 0
        self.g_proj = nn.Linear(d, h * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(h * HEAD_DIM, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        shape = (B, T, self.heads, HEAD_DIM)
        q = F.normalize(F.silu(short_conv(grouped_linear(x, self.wq), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(grouped_linear(x, self.wk), self.k_conv)), dim=-1)
        v = F.silu(short_conv(grouped_linear(x, self.wv), self.v_conv))
        beta = torch.sigmoid(self.b_proj(x))
        decay = bounded_decay((self.f_up(self.f_down(x)).view(shape) + self.f_bias) * self.A)
        o = F.rms_norm(delta_rule(q, k, v, decay, beta), (HEAD_DIM,))
        gate = torch.sigmoid(self.g_proj(x)).view(shape)
        return self.o_proj((gate * o).reshape(B, T, self.heads * HEAD_DIM))


class GatedMLA(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.heads = d // HEAD_DIM
        latent = d // 2
        self.wq_a, self.q_norm = nn.Linear(d, latent, bias=False), nn.RMSNorm(latent)
        self.wq_b = per_head(latent, self.heads, HEAD_DIM)
        self.wkv_a, self.kv_norm = nn.Linear(d, KV_RANK, bias=False), nn.RMSNorm(KV_RANK)
        self.wk_b, self.wv_b = per_head(KV_RANK, self.heads, HEAD_DIM), per_head(KV_RANK, self.heads, HEAD_DIM)
        self.gate = nn.Linear(d, self.heads * HEAD_DIM, bias=False)
        self.wo = nn.Linear(self.heads * HEAD_DIM, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = grouped_linear(self.q_norm(self.wq_a(x)), self.wq_b)            # (B, T, H, hd)
        c = self.kv_norm(self.wkv_a(x))
        k, v = grouped_linear(c, self.wk_b), grouped_linear(c, self.wv_b)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.heads * HEAD_DIM)
        return self.wo(y * torch.sigmoid(self.gate(x)))


class KimiK2MLA(nn.Module):
    """Minimal decoupled-RoPE MLA replica."""

    def __init__(self, width: int = 32, vocab: int = 64, head_dim: int = 8, rope_dim: int = 4):
        super().__init__()
        self.heads = width // head_dim
        self.head_dim, self.rope_dim = head_dim, rope_dim
        self.embed = nn.Embedding(vocab, width)
        self.q_nope = nn.Linear(width, self.heads * head_dim, bias=False)
        self.q_rope = nn.Linear(width, self.heads * rope_dim, bias=False)
        self.k_nope = nn.Linear(width, self.heads * head_dim, bias=False)
        self.k_rope = nn.Linear(width, rope_dim, bias=False)
        self.value = nn.Linear(width, self.heads * (head_dim + rope_dim), bias=False)
        self.out = nn.Linear(self.heads * (head_dim + rope_dim), vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        B, T = x.shape[:2]
        q_nope = self.q_nope(x).view(B, T, self.heads, self.head_dim)
        q_rope = rotary(self.q_rope(x).view(B, T, self.heads, self.rope_dim))
        k_nope = self.k_nope(x).view(B, T, self.heads, self.head_dim)
        k_rope = rotary(self.k_rope(x)).unsqueeze(2).expand(B, T, self.heads, self.rope_dim)
        q = torch.cat((q_nope, q_rope), dim=-1).transpose(1, 2)
        k = torch.cat((k_nope, k_rope), dim=-1).transpose(1, 2)
        value = self.value(x).view(B, T, self.heads, self.head_dim + self.rope_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, value, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class SiTUGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1, self.w3 = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(situ(self.w1(x), self.w3(x)))


class LatentMoE(nn.Module):
    def __init__(self, d: int, experts: int, granularity: int = 1, k: int = 2):
        super().__init__()
        latent = d // 2
        if isinstance(granularity, bool) or not isinstance(granularity, int) or granularity <= 0:
            raise ValueError(f"Kimi LatentMoE: granularity must be a positive integer, got {granularity!r}")
        if latent == 0 or latent % granularity:
            raise ValueError(f"Kimi LatentMoE: granularity {granularity} must exactly divide latent width {latent}")
        ff = latent // granularity
        experts, k = experts * granularity, k * granularity
        self.w_down, self.w_up = nn.Linear(d, latent, bias=False), nn.Linear(latent, d, bias=False)
        self.router = nn.Linear(d, experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(experts, ff, latent) / latent ** 0.5)
        self.w_in = nn.Parameter(torch.randn(experts, ff, latent) / latent ** 0.5)
        self.w_out = nn.Parameter(torch.randn(experts, latent, ff) / ff ** 0.5)
        self.register_buffer("balance", torch.zeros(experts))
        self.norm = nn.RMSNorm(latent)
        self.shared = nn.ModuleList([SiTUGLU(d, d // 2) for _ in range(2)])
        self.k = k

    def forward(self, x):
        z = self.w_down(x)
        scores = torch.sigmoid(self.router(x))
        hidden = situ(grouped_linear(z, self.w_gate), grouped_linear(z, self.w_in))
        routed = route(scores, grouped_linear(hidden, self.w_out, batched=True), self.k, normalize=True, scale=1.0,
                       bias=self.balance)
        out = self.w_up(self.norm(routed))
        for expert in self.shared:
            out = out + expert(x)
        return out


class Layer(nn.Module):
    """A pre-norm layer: a token mixer and a LatentMoE, each with its own norm."""

    def __init__(self, d: int, mixer: nn.Module, experts: int, granularity: int):
        super().__init__()
        self.norm1, self.mixer, self.norm2 = nn.RMSNorm(d), mixer, nn.RMSNorm(d)
        self.moe = LatentMoE(d, experts, granularity)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.moe(self.norm2(x))


class K3Block(nn.Module):
    """``kda_layers`` KDA layers and a Gated-MLA layer (plain residual stream)."""

    def __init__(self, d: int, experts: int, granularity: int, kda_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([Layer(d, KDA(d), experts, granularity) for _ in range(kda_layers)]
                                    + [Layer(d, GatedMLA(d), experts, granularity)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class AttnResLayer(nn.Module):
    """A layer whose two sublayers each read the depth stack and the block's partial sum (Block AttnRes, K3 Eq. 8-10:
    a zero-initialised pseudo-query per read, softmax over RMSNorm'd sources, values the raw sums)."""

    def __init__(self, d: int, mixer: nn.Module, experts: int, granularity: int):
        super().__init__()
        self.q_mixer, self.q_moe = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.norm1, self.mixer, self.norm2 = nn.RMSNorm(d), mixer, nn.RMSNorm(d)
        self.moe = LatentMoE(d, experts, granularity)

    def forward(self, stack, partial):
        y = self.mixer(self.norm1(depth_read(stack, self.q_mixer, partial)))
        partial = y if partial is None else partial + y
        return partial + self.moe(self.norm2(depth_read(stack, self.q_moe, partial)))


class K3AttnResBlock(nn.Module):
    """One AttnRes block: ``kda_layers`` KDA layers and a Gated-MLA layer adding into the block's partial sum, pushed at
    the end."""

    def __init__(self, d: int, experts: int, granularity: int, kda_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([AttnResLayer(d, KDA(d), experts, granularity) for _ in range(kda_layers)]
                                    + [AttnResLayer(d, GatedMLA(d), experts, granularity)])

    def forward(self, stack):
        partial = None
        for layer in self.layers:
            partial = layer(stack, partial)
        return depth_push(stack, partial)


class KimiK3(nn.Module):
    """``attnres``: Block Attention Residuals (K3); else a plain pre-norm residual stream. ``kda_layers``: delta-rule
    layers per block (K3: 3; the reduced replica: 1)."""

    def __init__(self, width: int = 64, depth: int = 1, experts: int = 4, vocab: int = 256, attnres: bool = True,
                 granularity: int = 1, kda_layers: int = 3):
        super().__init__()
        self.attnres = attnres
        self.embed = nn.Embedding(vocab, width)
        block = K3AttnResBlock if attnres else K3Block
        self.blocks = nn.ModuleList([block(width, experts, granularity, kda_layers) for _ in range(depth)])
        if attnres:
            self.q_out = nn.Parameter(torch.zeros(width))
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        if self.attnres:
            stack = depth_stack(x)
            for block in self.blocks:
                stack = block(stack)
            return self.head(self.norm(depth_read(stack, self.q_out, None)))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class KDALayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm, self.mixer = nn.RMSNorm(d), KDA(d)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class KDAOnly(nn.Module):
    """One K3 block reduced to its delta-rule layers: a plain residual stream of ``depth`` KDA layers (no MoE, no MLA).
    The smallest graph that has K3's per-head projections, the delta rule and its head-wise RMSNorm."""

    def __init__(self, width: int = 64, depth: int = 1, experts: int = 4, vocab: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList([KDALayer(width) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x))
