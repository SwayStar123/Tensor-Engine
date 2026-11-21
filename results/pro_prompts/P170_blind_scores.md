# Derive the hyperparameter scaling rules for this set of attention-score probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of three small probe networks, each isolating an attention-score operation (a learned relative-position score bias, an attention sink, rotary position embedding). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Three independent networks, `ProbeScoreBias(width=n)`, `ProbeSink(width=n)`, `ProbeRope(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n of
  `tok`, `q`, `k`, `v`, `o` (all n × n) and of the input of `out`; the number of heads n/32, so also the columns of
  `ProbeScoreBias`'s table `rel.weight` (8 buckets × n/32 heads, init N(0, 1)) and the length of `ProbeSink`'s
  `sink` (n/32, init 0). Fixed: the vocabulary 256, the 16 positions, the head dimension 32, the score scale 1/√32, the 8 buckets, the RoPE
  base 10000 and its 16 frequencies per head.
- **Masks.** `ProbeScoreBias` has no mask (every position attends to all 16 positions); `ProbeSink` and `ProbeRope` are
  causal (query t sees keys s ≤ t).
- **Init.** PyTorch's defaults unless the source sets one: `nn.Embedding` N(0, 1); `nn.Linear` and convolution weights and biases uniform on ±1/√fan_in.
- **Limit.** n → ∞. Batch size, sequence length (16), number of steps, vocabulary (256) and the data are fixed.
- **Training.** Next-token language modelling over the 256-token vocabulary: the cross-entropy of the logits `model(idx)` (shape (8, 16, 256)) against the next token at every position. A training step sees a batch of 8 sequences of 16 tokens.

## The optimizers
**Table 1 (report this first).** **AdamW** on every parameter: β1 = 0.9, β2 = 0.95, bias correction, and ε **added to √v̂, outside the square root**: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. Decoupled weight decay: every parameter has its own learning rate η and weight decay λ, W ← W − η·λ·W − η·U each step.

**Table 2.** **SGD with heavy-ball momentum** on every parameter: M ← β·M + G with β = 0.9, U = M (no normalisation, no ε). Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂) in Table 1; irrelevant in Table 2 (SGD has none);
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

**Table T (per network, Table 1's AdamW rules).** For every tensor marked `# [tN]` in the source (a line may mark
several), give the exponents of n of: (a) its typical entry RMS at init; (b) the typical entry RMS of the loss
gradient ∂ℓ/∂t at init (ℓ the training loss below); (c) the typical entry RMS of its change per training step during
training (from the first steps on) under your Table 1 rules. Name each row by its tag and the expression it marks.

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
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
```

End with the table(s), then the assumptions list.
