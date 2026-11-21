# Derive the hyperparameter scaling rules for this set of elementwise-affine probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of three small probe networks, each isolating an elementwise affine map (a learned gain, a fixed multiplier, a fixed offset). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Three independent networks, `ProbeGain(width=n)`, `ProbeScale(width=n)`, `ProbeOffset(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n of
  `tok`, `a`, `b`, the input of `out` and the gain vector `gain` (length n, init 1). Fixed: the vocabulary 256, the 16 positions. In
  `ProbeScale` the multiplier `scale` = (256 / n)^(1/2) is a fixed number (not trained) that scales as n^(-1/2) and
  equals 1 at the reference point; in `ProbeOffset` the added constant 1 is fixed.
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
"""Three small next-token models isolating an elementwise affine map. Each embeds 256 token ids into width n (`tok`),
applies a hidden width-n layer `a`, the map under study, a hidden width-n layer `b`, and an untied output layer `out` to
256 logits. ProbeGain: a learned per-channel gain (init 1). ProbeScale: a fixed multiplier (256 / n)^(1/2) after a ReLU
(equal to 1 at n = 256). ProbeOffset: a fixed constant 1 added to every entry."""
import torch
import torch.nn as nn

VOCAB = 256


class ProbeGain(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.gain = nn.Parameter(torch.ones(width))
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        g = h * self.gain                                   # [t2]
        return self.out(self.b(g))


class ProbeScale(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.scale = (256 / width) ** 0.5                   # a fixed number, not a parameter
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = torch.relu(self.a(self.tok(idx)))               # [t1]
        s = h * self.scale                                  # [t2]
        return self.out(self.b(s))


class ProbeOffset(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        o = h + 1.0                                         # [t2]
        return self.out(self.b(o))
```

End with the table(s), then the assumptions list.
