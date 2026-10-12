"""Frozen frontier replica definitions used by the propagation preregistration.

These retain the replica graphs that were preregistered before fine-grained MoE and
DeepSeek's rotary transforms were added.  Current frontier tests use
``experiments.models.frontier`` instead.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from experiments.frontier_check import Replica
from experiments.models.deepseek import HEAD_DIM, WINDOW, CompressedAttention, DeepSeekV4, DeepSeekV41
from experiments.models.kimi import KimiK3
from tensor_engine.primitives.keymask import keymask
from tensor_engine.primitives.pool import pool
from tensor_engine.primitives.sink_softmax import sink_softmax


class PreregisteredCompressedAttention(CompressedAttention):
    """Compressed attention before the replica acquired rotary transforms."""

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
            index = self.indexer(qr, x, kv_c)
            far = keymask(far, "topk", count=self.topk, selector=index)
        else:
            far = keymask(far, "blocks", block=self.ratio)
        probs = sink_softmax(torch.cat([near, far], dim=-1), self.sink)
        values = torch.cat([kv, kv_c], dim=1)[:, None]
        return self.out((probs @ values).transpose(1, 2).reshape(batch, tokens, self.heads * HEAD_DIM))


def _freeze_attention(model):
    for module in model.modules():
        if type(module) is CompressedAttention:
            module.__class__ = PreregisteredCompressedAttention
    return model


AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8)}
DEFAULTS = {"width": 64, "depth": 2, "experts": 4}

REPLICAS = {
    "deepseek_v4": Replica(lambda width, depth, experts:
                            _freeze_attention(DeepSeekV4(width, depth, experts)), 64, AXES, DEFAULTS),
    "deepseek_v41": Replica(lambda width, depth, experts:
                             _freeze_attention(DeepSeekV41(width, depth, experts)), 64, AXES, DEFAULTS),
    "kimi_k3": Replica(lambda width, depth, experts: KimiK3(width, depth, experts), 64, AXES, DEFAULTS),
    "kimi_k3_residual": Replica(lambda width, depth, experts:
                                 KimiK3(width, depth, experts, attnres=False), 64, AXES, DEFAULTS),
}
