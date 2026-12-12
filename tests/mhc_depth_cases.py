"""The fused mHC module of the depth tests (DeepSeek V4's stream around an MLP body)."""
from __future__ import annotations

import torch
from torch import nn

from experiments.models.deepseek import STREAMS, Collapse, Sublayer


# the upper_only ATTAINS rows beside the Sinkhorn's that leave mHC gradients upper bounds: a gain's and a norm gain's own
# gradient (their coherent terms may cancel) and the stream sum's coherent backward into the block (training alignment)
class _Body(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.up, self.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class _Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.sub = Sublayer(d, _Body(d))

    def forward(self, X):
        return self.sub(X)


class _FusedMHC(nn.Module):
    """DeepSeek V4's mHC stream around an MLP body, built from the replica's own `Sublayer` and `Collapse`: each
    Sinkhorn's logits, the read gate and the write gate are slices of one projection (`HyperConnection.fn`)."""

    def __init__(self, width: int, depth: int, vocab: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([_Block(width) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))
