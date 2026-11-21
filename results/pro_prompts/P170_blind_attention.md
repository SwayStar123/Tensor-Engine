# Derive the hyperparameter scaling rules for this set of attention probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of three small probe networks, each isolating the attention core (written-out scores, softmax and weighted sum; fused causal attention; fused sliding-window attention). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Three independent networks, `ProbeAttention(width=n)`, `ProbeCausal(width=n)`, `ProbeWindow(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n of
  `tok`, `q`, `k`, `v`, `o` (all n × n) and of the input of `out`; the number of heads n/32. Fixed: the vocabulary 256, the 16 positions,
  the head dimension 32, the score scale 1/√32, the window of 4 keys in `ProbeWindow`.
- **Masks.** `ProbeAttention` has no mask (every position attends to all 16 positions); `ProbeCausal` is causal (query
  t sees keys s ≤ t); `ProbeWindow` lets query t see the keys max(0, t − 3) .. t.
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
```

End with the table(s), then the assumptions list.
