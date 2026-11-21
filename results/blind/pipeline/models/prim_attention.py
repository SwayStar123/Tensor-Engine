"""Three small next-token models isolating the attention core. Each embeds 256 token ids into width n (`tok`), projects
queries, keys and values (`q`, `k`, `v`, each n -> n, split into n/32 heads of 32 channels), attends over the 16
positions, merges the heads, projects back (`o`), and applies an untied output layer `out` to 256 logits.
ProbeAttention: written out, q k^T / sqrt(32), a softmax over all 16 keys (no mask: every position sees every
position), the weighted sum of the values. ProbeCausal: the same attention with a causal mask (query t sees keys
s <= t), fused. ProbeWindow: fused attention with a fixed sliding-window mask (query t sees the keys t-3 .. t)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
HEAD = 32                 # channels per head (fixed): heads grow with the width
SEQ = 16                  # positions per sequence
WINDOW = 4                # keys a query sees in ProbeWindow (fixed)


class Heads(nn.Module):
    """Embedding, query / key / value / output projections and output layer shared by the attention probes."""

    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def split(self, t):
        """(B, T, n) -> (B, heads, T, 32)."""
        B, T, _ = t.shape
        return t.view(B, T, self.heads, HEAD).transpose(1, 2)

    def merge(self, y):
        """(B, heads, T, 32) -> (B, T, n)."""
        B, _, T, _ = y.shape
        return y.transpose(1, 2).reshape(B, T, -1)


class ProbeAttention(Heads):
    def forward(self, idx):
        x = self.tok(idx)
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))   # [t1] q, [t2] k, [t3] v
        scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)  # [t4]
        probs = scores.softmax(dim=-1)                      # [t5]
        y = probs @ v                                       # [t6]
        return self.out(self.o(self.merge(y)))


class ProbeCausal(Heads):
    def forward(self, idx):
        x = self.tok(idx)
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))   # [t1] q, [t2] k, [t3] v
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)                    # [t4]
        return self.out(self.o(self.merge(y)))


class ProbeWindow(Heads):
    def __init__(self, width: int):
        super().__init__(width)
        pos = torch.arange(SEQ)
        self.register_buffer("visible", (pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < WINDOW))

    def forward(self, idx):
        x = self.tok(idx)
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))   # [t1] q, [t2] k, [t3] v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)            # [t4]
        return self.out(self.o(self.merge(y)))
