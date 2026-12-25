"""The kill tests' tiny MoE transformer: 2 pre-norm blocks (causal attention, then a top-k MoE of sigmoid scores,
normalised weights) on bytes. Experts grow at fixed width and k, so active parameters are fixed."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import route

VOCAB, SEQ, HEAD_DIM, K, LAYERS = 256, 64, 16, 2, 2


class MoE(nn.Module):
    """``balancer``: a routing configuration (`tensor_engine.torch_routing`); the traced dense path reads its bias
    buffer as the route's selection bias (zero at the trace: the frontend refuses a configured route). ``sparse`` runs
    only the selected experts and updates the balancer (the training executor), equal to the dense path at a held
    bias (`run.assert_sparse_matches`)."""

    def __init__(self, width: int, experts: int, balancer: nn.Module):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.w_up = nn.Parameter(torch.randn(experts, width, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(experts, width, width) / width ** 0.5)
        self.balancer = balancer
        self.sparse = False
        self.observed = None        # the last training selection's per-expert counts and scores (diagnostics)

    def forward(self, x):
        scores = torch.sigmoid(self.router(x))
        if self.sparse:
            return self.selected(x, scores)
        hidden = F.gelu(grouped_linear(x, self.w_up))
        return route(scores, grouped_linear(hidden, self.w_down, batched=True), K, normalize=True,
                     bias=self.balancer.bias)

    def selected(self, x, scores):
        index = self.balancer.selection(scores, K, None)
        if self.training:
            self.balancer.observe(index, scores, K)
        self.observed = (index.detach(), scores.detach())
        weights = scores.gather(-1, index)
        weights = (weights / weights.sum(-1, keepdim=True)).reshape(-1, K)
        flat, index = x.reshape(-1, x.shape[-1]), index.reshape(-1, K)
        out = torch.zeros_like(flat)
        w_up, w_down = self.w_up, self.w_down       # read once: a multiplier parametrization recomputes per access
        for expert in range(w_up.shape[0]):
            token, slot = torch.where(index == expert)
            member = flat.index_select(0, token)
            value = F.linear(F.gelu(F.linear(member, w_up[expert])), w_down[expert])
            out.index_add_(0, token, value * weights[token, slot, None])
        return out.view_as(x)


class Block(nn.Module):
    def __init__(self, width: int, experts: int, balancer):
        super().__init__()
        self.heads = width // HEAD_DIM
        self.ln_1 = nn.LayerNorm(width)
        self.c_attn = nn.Linear(width, 3 * width, bias=False)
        self.c_proj = nn.Linear(width, width, bias=False)
        self.ln_2 = nn.LayerNorm(width)
        self.moe = MoE(width, experts, balancer())
        self.width = width

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(self.width, dim=2)
        q = q.view(B, T, self.heads, HEAD_DIM).transpose(1, 2)
        k = k.view(B, T, self.heads, HEAD_DIM).transpose(1, 2)
        v = v.view(B, T, self.heads, HEAD_DIM).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.moe(self.ln_2(x))


class TinyMoE(nn.Module):
    def __init__(self, width: int, experts: int, balancer):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, width)
        self.wpe = nn.Embedding(SEQ, width)
        self.h = nn.ModuleList([Block(width, experts, balancer) for _ in range(LAYERS)])
        self.ln_f = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(0, idx.shape[1], device=idx.device))
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def moes(self):
        return [block.moe for block in self.h]
