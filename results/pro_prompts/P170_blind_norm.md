# Derive the hyperparameter scaling rules for this set of normalisation probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of four small probe networks, each isolating a normalisation (RMSNorm, LayerNorm, a per-head RMSNorm) or a fixed mean over heads. Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Four independent networks, `ProbeRMSNorm(width=n)`, `ProbeLayerNorm(width=n)`, `ProbeHeadNorm(width=n)`, `ProbeFeatureMean(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.**
  Grows: the width n of `tok`, `a`, the input of `out`, the output of `b` (and its input, except in
  `ProbeFeatureMean`); the length n of the RMSNorm / LayerNorm gain (init 1) and LayerNorm bias (init 0); the number
  n/32 of heads in `ProbeHeadNorm` and `ProbeFeatureMean`. Fixed: the vocabulary 256, the 16 positions, the 32 channels per head, the
  per-head norm's gain (length 32, init 1, shared by every head), the 32 inputs of `b` in `ProbeFeatureMean` (its
  weight is n × 32). The norms' ε: PyTorch's defaults (RMSNorm: float32 machine ε added to the mean square; LayerNorm:
  1e-5 added to the variance), fixed.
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
"""Four small next-token models isolating a normalisation or a fixed feature reduction. Each embeds 256 token ids into
width n (`tok`), applies a hidden width-n layer `a`, the operation under study, a hidden layer `b`, and an untied output
layer `out` to 256 logits. ProbeRMSNorm: RMSNorm over the n channels with a learned gain. ProbeLayerNorm: LayerNorm over
the n channels with a learned gain and bias. ProbeHeadNorm: the n channels split into n/32 heads of 32, each head
RMS-normalised over its 32 channels, with one learned 32-entry gain shared by every head. ProbeFeatureMean: the n
channels split into n/32 heads of 32 and averaged over the heads, leaving 32 channels (so `b` maps 32 -> n)."""
import torch.nn as nn

VOCAB = 256
HEAD = 32                 # channels per head (fixed)


class ProbeRMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        z = self.norm(h)                                    # [t2]
        return self.out(self.b(z))


class ProbeLayerNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        z = self.norm(h)                                    # [t2]
        return self.out(self.b(z))


class ProbeHeadNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.norm = nn.RMSNorm(HEAD)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        h = self.a(self.tok(idx))                           # [t1]
        z = self.norm(h.view(B, T, self.heads, HEAD))       # [t2]
        return self.out(self.b(z.reshape(B, T, -1)))


class ProbeFeatureMean(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(HEAD, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        h = self.a(self.tok(idx))                           # [t1]
        m = h.view(B, T, self.heads, HEAD).mean(2)          # [t2]
        return self.out(self.b(m))                          # b's output: [t3]
```

End with the table(s), then the assumptions list.
