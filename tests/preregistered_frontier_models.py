"""Frozen replica definitions the 2026-10 propagation preregistration was derived from; never edit."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.frontier_check import Replica
from experiments.models.deepseek import (
    HEAD_DIM,
    STREAMS,
    WINDOW,
    Collapse,
    CompressedAttention,
    MoE,
    Sublayer,
)
from experiments.models.kimi import KimiK3
from tensor_engine.primitives.keymask import keymask
from tensor_engine.primitives.pool import pool
from tensor_engine.primitives.sink_softmax import sink_softmax


class FrozenCompressedAttention(CompressedAttention):
    def forward(self, x, kv_c=None):
        batch, tokens, _ = x.shape
        qr = self.q_norm(self.wq_a(x))
        q = F.rms_norm(self.wq_b(qr).view(batch, tokens, self.heads, HEAD_DIM),
                       (HEAD_DIM,)).transpose(1, 2)
        kv = self.kv_norm(self.wkv(x))
        if not self.external:
            kv_c = self.c_norm(pool(self.wkv_c(x), self.wgate_c(x), self.ratio, self.ape, overlap=self.overlap))
        scale = HEAD_DIM ** -0.5
        near = keymask(q @ kv[:, None].transpose(-1, -2) * scale, "window", count=WINDOW)
        far = q @ kv_c[:, None].transpose(-1, -2) * scale
        if self.indexer is not None:
            far = keymask(far, "topk", count=self.topk, selector=self.indexer(qr, x, kv_c))
        else:
            far = keymask(far, "blocks", block=self.ratio)
        probs = sink_softmax(torch.cat([near, far], dim=-1), self.sink)
        values = torch.cat([kv, kv_c], dim=1)[:, None]
        return self.out((probs @ values).transpose(1, 2).reshape(batch, tokens, self.heads * HEAD_DIM))


class FrozenV4Block(nn.Module):
    def __init__(self, width: int, experts: int):
        super().__init__()
        self.csa = Sublayer(width, FrozenCompressedAttention(width, ratio=4, topk=2, overlap=True, bias=True))
        self.moe1 = Sublayer(width, MoE(width, experts))
        self.hca = Sublayer(width, FrozenCompressedAttention(width, ratio=16, topk=None, bias=True))
        self.moe2 = Sublayer(width, MoE(width, experts))

    def forward(self, x):
        return self.moe2(self.hca(self.moe1(self.csa(x))))


class FrozenDeepSeekV4(nn.Module):
    def __init__(self, width: int, depth: int, experts: int, vocab: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([FrozenV4Block(width, experts) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(self.collapse(x)))


class FrozenV41EncoderBlock(nn.Module):
    def __init__(self, width: int, experts: int):
        super().__init__()
        self.attn = Sublayer(width, FrozenCompressedAttention(width, ratio=2, topk=4, index_own_keys=False))
        self.moe = Sublayer(width, MoE(width, experts))

    def forward(self, x):
        return self.moe(self.attn(x))


class FrozenV41DecoderBlock(nn.Module):
    def __init__(self, width: int, experts: int):
        super().__init__()
        self.attn = Sublayer(width, FrozenCompressedAttention(
            width, ratio=1, topk=8, index_own_keys=False, external_kv=True))
        self.moe = Sublayer(width, MoE(width, experts))

    def forward(self, x, kv_global):
        return self.moe(self.attn(x, kv_global))


class FrozenDeepSeekV41(nn.Module):
    def __init__(self, width: int, depth: int, experts: int, vocab: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.enc = nn.ModuleList([FrozenV41EncoderBlock(width, experts) for _ in range(depth)])
        self.enc_collapse, self.enc_norm = Collapse(width), nn.RMSNorm(width)
        self.wkv_global, self.kv_global_norm = nn.Linear(width, HEAD_DIM, bias=False), nn.RMSNorm(HEAD_DIM)
        self.dec = nn.ModuleList([FrozenV41DecoderBlock(width, experts) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.enc:
            x = block(x)
        kv_global = self.kv_global_norm(self.wkv_global(self.enc_norm(self.enc_collapse(x))))
        for block in self.dec:
            x = block(x, kv_global)
        return self.head(self.norm(self.collapse(x)))


AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8)}
DEFAULTS = {"width": 64, "depth": 2, "experts": 4}

REPLICAS = {
    "deepseek_v4": Replica(FrozenDeepSeekV4, 64, AXES, DEFAULTS),
    "deepseek_v41": Replica(FrozenDeepSeekV41, 64, AXES, DEFAULTS),
    "kimi_k3": Replica(KimiK3, 64, AXES, DEFAULTS),
    "kimi_k3_residual": Replica(
        lambda width, depth, experts: KimiK3(width, depth, experts, attnres=False), 64, AXES, DEFAULTS),
}
