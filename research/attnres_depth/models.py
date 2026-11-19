"""The two stacks of the experiment, sharing their sublayers: Kimi K3's Block AttnRes wiring (`experiments/models/kimi.py`
`AttnResLayer` / `K3AttnResBlock` / `KimiK3`, one layer per block) with causal attention and a dense SwiGLU MLP in place
of KDA / MLA and the LatentMoE (too slow on CPU), and the same layers on a plain pre-norm residual stream."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.depth_stack import depth_stack
from tensor_engine.primitives.rope import rotary

HEAD_DIM = 16
VOCAB = 256


class Attention(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.heads = d // HEAD_DIM
        self.wq, self.wk, self.wv = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, z):
        b, t, _ = z.shape
        q, k, v = (w(z).view(b, t, self.heads, HEAD_DIM) for w in (self.wq, self.wk, self.wv))
        q, k = rotary(F.rms_norm(q, (HEAD_DIM,))), rotary(F.rms_norm(k, (HEAD_DIM,)))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        hidden = 11 * d // 4
        self.w1, self.w3, self.w2 = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False), nn.Linear(hidden, d, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class AttnResBlock(nn.Module):
    """One layer per block: both sublayers read the stack (the MLP also the block's partial sum); the sum is pushed."""

    def __init__(self, d: int):
        super().__init__()
        self.q_mixer, self.q_mlp = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.norm1, self.mixer, self.norm2, self.mlp = nn.RMSNorm(d), Attention(d), nn.RMSNorm(d), MLP(d)

    def forward(self, stack):
        partial = self.mixer(self.norm1(depth_read(stack, self.q_mixer, None)))
        partial = partial + self.mlp(self.norm2(depth_read(stack, self.q_mlp, partial)))
        return depth_push(stack, partial)


class PreNormBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm1, self.mixer, self.norm2, self.mlp = nn.RMSNorm(d), Attention(d), nn.RMSNorm(d), MLP(d)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Net(nn.Module):
    def __init__(self, width: int, depth: int, attnres: bool):
        super().__init__()
        self.attnres = attnres
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([(AttnResBlock if attnres else PreNormBlock)(width) for _ in range(depth)])
        if attnres:
            self.q_out = nn.Parameter(torch.zeros(width))
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        if not self.attnres:
            for block in self.blocks:
                x = block(x)
            return self.head(self.norm(x))
        stack = depth_stack(x)
        for block in self.blocks:
            stack = block(stack)
        return self.head(self.norm(depth_read(stack, self.q_out, None)))
