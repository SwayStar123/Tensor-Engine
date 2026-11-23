import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 8
BATCH = 4
HEADS = 2
MLP_RATIO = 4
NORM_EPS = 1e-12
INIT_STD = 0.02

ALPHA_INIT = 0.05
ALPHA_SCALE = 1.0
SQK_INIT = 1.0
SQK_SCALE = 1.0
SZ_INIT = 1.0
SZ_SCALE = 1.0
SCORE_SCALE = 0.25


def unit_rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=NORM_EPS)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.head_dim = width // HEADS
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.s_q = nn.Parameter(torch.full((self.head_dim,), SQK_SCALE))
        self.s_k = nn.Parameter(torch.full((self.head_dim,), SQK_SCALE))
        self.alpha_attn = nn.Parameter(torch.full((width,), ALPHA_SCALE))
        self.up = nn.Linear(width, MLP_RATIO * width, bias=False)
        self.down = nn.Linear(MLP_RATIO * width, width, bias=False)
        self.alpha_mlp = nn.Parameter(torch.full((width,), ALPHA_SCALE))
        self.score_scale = SCORE_SCALE
        for linear in (self.q, self.k, self.v, self.o, self.up, self.down):
            nn.init.normal_(linear.weight, std=INIT_STD)

    def forward(self, h):
        b, t, _ = h.shape
        q = self.q(h).view(b, t, HEADS, self.head_dim)
        k = self.k(h).view(b, t, HEADS, self.head_dim)
        v = self.v(h).view(b, t, HEADS, self.head_dim)
        q = unit_rms(q) * (self.s_q * (SQK_INIT / SQK_SCALE))
        k = unit_rms(k) * (self.s_k * (SQK_INIT / SQK_SCALE))
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * self.score_scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("bhqk,bkhd->bqhd", probs, v).reshape(b, t, self.width)
        branch = unit_rms(self.o(attn))
        h = unit_rms(h + self.alpha_attn * (ALPHA_INIT / ALPHA_SCALE) * (branch - h))
        branch = unit_rms(self.down(F.gelu(self.up(h))))
        return unit_rms(h + self.alpha_mlp * (ALPHA_INIT / ALPHA_SCALE) * (branch - h))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, VOCAB, bias=False)
        self.s_z = nn.Parameter(torch.full((VOCAB,), SZ_SCALE))
        nn.init.normal_(self.embed.weight, std=INIT_STD)
        nn.init.normal_(self.head.weight, std=INIT_STD)

    def forward(self, idx):
        h = unit_rms(self.embed(idx))
        for block in self.blocks:
            h = block(h)
        return self.head(h) * (self.s_z * (SZ_INIT / SZ_SCALE))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    idx = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item(), math.isfinite(loss.item()))
