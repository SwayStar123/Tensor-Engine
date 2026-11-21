"""Three small next-token models isolating an attention-score operation. Each embeds 256 token ids into width n (`tok`),
projects queries, keys and values (`q`, `k`, `v`, each n -> n, split into n/32 heads of 32 channels), attends over the
16 positions, merges the heads, projects back (`o`), and applies an untied output layer `out` to 256 logits.
ProbeScoreBias: written-out attention without a mask (every position sees every position) whose scores
q k^T / sqrt(32) get a learned table of 8 relative-position buckets x heads added (T5-style; bucket min(|t - s|, 7)).
ProbeSink: written-out causal attention (query t sees keys s <= t) whose softmax has one learned extra logit per head
in its denominator (an attention sink, init 0). ProbeRope: fused causal attention with rotary position embedding
(base 10000, rotate-half over each head's 32 channels) on the queries and keys."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
HEAD = 32                 # channels per head (fixed): heads grow with the width
BUCKETS = 8               # relative-position buckets of ProbeScoreBias (fixed)
ROPE_BASE = 10000.0


def sink_softmax(scores, sink, causal: bool = False):
    """Softmax over the last dim of ``scores`` (batch, heads, queries, keys) with ``sink`` (heads,) as one more logit in
    the denominator, whose weight is dropped; ``causal``: query t sees keys <= t."""
    if causal:
        Tq, Tk = scores.shape[-2:]
        allowed = torch.ones(Tq, Tk, dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))
    lead = scores.shape[1:-2]
    slot = sink.reshape((1,) + tuple(lead) + (1, 1)).expand(scores.shape[:-1] + (1,))
    return torch.softmax(torch.cat([scores, slot], dim=-1), dim=-1)[..., :-1]


def rotary(x):
    """Rotate-half RoPE over the last dim of x (B, T, heads, d)."""
    T, d = x.shape[1], x.shape[-1]
    inv = ROPE_BASE ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]
    shape = (1, T, 1, d // 2)
    cos, sin = angles.cos().view(shape), angles.sin().view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Heads(nn.Module):
    """Embedding, query / key / value / output projections and output layer shared by the probes."""

    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def split(self, t):
        """(B, T, n) -> (B, T, heads, 32)."""
        B, T, _ = t.shape
        return t.view(B, T, self.heads, HEAD)

    def merge(self, y):
        """(B, heads, T, 32) -> (B, T, n)."""
        B, _, T, _ = y.shape
        return y.transpose(1, 2).reshape(B, T, -1)


class ProbeScoreBias(Heads):
    def __init__(self, width: int):
        super().__init__(width)
        self.rel = nn.Embedding(BUCKETS, self.heads)

    def forward(self, idx):
        x = self.tok(idx)
        B, T, _ = x.shape
        q, k, v = (self.split(f(x)).transpose(1, 2) for f in (self.q, self.k, self.v))   # [t1] q, [t2] k, [t3] v
        pos = torch.arange(T)
        bucket = (pos[None, :] - pos[:, None]).abs().clamp(max=BUCKETS - 1)
        bias = self.rel(bucket).permute(2, 0, 1).unsqueeze(0)                          # (1, heads, T, T)
        scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)  # [t4]
        biased = scores + bias                              # [t5]
        y = biased.softmax(dim=-1) @ v                      # [t6]
        return self.out(self.o(self.merge(y)))


class ProbeSink(Heads):
    def __init__(self, width: int):
        super().__init__(width)
        self.sink = nn.Parameter(torch.zeros(self.heads))

    def forward(self, idx):
        x = self.tok(idx)
        q, k, v = (self.split(f(x)).transpose(1, 2) for f in (self.q, self.k, self.v))   # [t1] q, [t2] k, [t3] v
        scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)  # [t4]
        probs = sink_softmax(scores, self.sink, causal=True)    # [t5]
        y = probs @ v                                       # [t6]
        return self.out(self.o(self.merge(y)))


class ProbeRope(Heads):
    def forward(self, idx):
        x = self.tok(idx)
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))   # [t1] q, [t2] k
        q, k = rotary(q), rotary(k)                         # [t3] rotated q, [t4] rotated k
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.out(self.o(self.merge(y)))              # attention output (before merge): [t5]
