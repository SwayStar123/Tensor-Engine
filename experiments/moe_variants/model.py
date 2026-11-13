"""Variants of task 131's Llama-MoE (`RoutedSwiGLU` at granularity g: N = 8g experts, k = 2g, expert hidden 11w/(8g)).

Options: router normalisation of the top-k weights ("sigmoid" renormalised, "softmax" renormalised, "none"
unnormalised sigmoid), a shared dense SwiGLU expert, expert kind ("swiglu" or a 2-layer "gelu"), and the
`route` primitive's `normalize` flag follows the router option. Attention, norms, embedding, head are task 131's.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.rope import rotary
from tensor_engine.primitives.route import route


class Attention(nn.Module):
    def __init__(self, width, head_dim, qk_norm):
        super().__init__()
        self.heads = width // head_dim
        self.kv_heads = max(1, self.heads // 4)
        self.head_dim, self.qk_norm = head_dim, qk_norm
        self.wq = nn.Linear(width, self.heads * head_dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(self.heads * head_dim, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        q = self.wq(z).view(batch, seq, self.heads, self.head_dim)
        k = self.wk(z).view(batch, seq, self.kv_heads, self.head_dim)
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = 11 * width // 4
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class Routed(nn.Module):
    def __init__(self, width, granularity, norm, expert, shared):
        super().__init__()
        experts, hidden = 8 * granularity, 11 * width // (8 * granularity)
        self.k, self.norm, self.expert = 2 * granularity, norm, expert
        self.router = nn.Linear(width, experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(experts, hidden, width) / width**0.5)
        if expert == "swiglu":
            self.w3 = nn.Parameter(torch.randn(experts, hidden, width) / width**0.5)
        self.w2 = nn.Parameter(torch.randn(experts, width, hidden) / hidden**0.5)
        self.shared = SwiGLU(width) if shared else None

    def forward(self, z):
        logits = self.router(z)
        scores = torch.softmax(logits, -1) if self.norm == "softmax" else torch.sigmoid(logits)
        if self.expert == "swiglu":
            hidden = F.silu(grouped_linear(z, self.w1)) * grouped_linear(z, self.w3)
        else:
            hidden = F.gelu(grouped_linear(z, self.w1))
        out = route(scores, grouped_linear(hidden, self.w2, batched=True), self.k, normalize=self.norm != "none")
        return out + self.shared(z) if self.shared is not None else out


class Block(nn.Module):
    def __init__(self, width, head_dim, granularity, norm, expert, shared):
        super().__init__()
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width), nn.RMSNorm(width)
        self.mixer = Attention(width, head_dim, True)
        self.mlp = Routed(width, granularity, norm, expert, shared)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class MoE(nn.Module):
    def __init__(self, width, depth, vocab, seq, head_dim, granularity, norm="sigmoid", expert="swiglu", shared=False):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width, head_dim, granularity, norm, expert, shared) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
