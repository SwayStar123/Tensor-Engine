"""The study's mHC stack: `research/attnres_depth`'s causal attention and dense SwiGLU MLP as the sublayers of
DeepSeek's mHC (`experiments/models/deepseek.py` `Sublayer` / `Collapse`, n = 4 streams, gates alpha = 0.01, zero
static biases), one attention and one MLP sublayer per block, the embedding copied into the streams."""
import sys
from pathlib import Path

import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "attnres_depth")]

from experiments.models.deepseek import STREAMS, Collapse, Sublayer  # noqa: E402
from models import MLP, VOCAB, Attention  # noqa: E402


class Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.attn, self.mlp = Sublayer(d, Attention(d)), Sublayer(d, MLP(d))

    def forward(self, X):
        return self.mlp(self.attn(X))


class Net(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))
