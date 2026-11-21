# Derive the hyperparameter scaling rules for this set of activation-combining probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of four small probe networks, each isolating an operation that combines activations (concatenation, dropout, a stopped gradient, a gated mixture of candidates). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Four independent networks, `ProbeConcat(width=n)`, `ProbeDropout(width=n)`, `ProbeDetach(width=n)`, `ProbeMix(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the
  width n of `tok`, `b`, the input of `out` and every hidden layer; the n/2 outputs each of `ProbeConcat`'s `a` and
  `c`; the 4n outputs of `ProbeMix`'s `v` (4 candidate vectors of n). Fixed: the vocabulary 256, the 16 positions, the 4 candidates (the 4
  outputs of `ProbeMix`'s `g`), the dropout rate 0.1.
- **Dropout.** `ProbeDropout` trains in training mode: every step draws a fresh independent mask per entry, keeping
  each entry with probability 0.9 and scaling the kept entries by 1/0.9.
- **Stopped gradient.** In `ProbeDetach`, `c` reads `a`'s output with its gradient stopped, so `a` and `tok` are
  trained only through `b`.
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
"""Four small next-token models isolating an operation that combines or routes activations. Each embeds 256 token ids
into width n (`tok`), applies hidden layers, the operation under study, a hidden width-n layer `b`, and an untied output
layer `out` to 256 logits. ProbeConcat: two hidden layers of width n/2 concatenated along the channels. ProbeDropout:
inverted dropout (rate 0.1, training mode) between `a` and `b`. ProbeDetach: the hidden layer's output read by `b` and,
with its gradient stopped, by `c`. ProbeMix: a data-dependent weighted sum of 4 candidate vectors, with sigmoid
weights."""
import torch
import torch.nn as nn

VOCAB = 256
CANDIDATES = 4            # candidate vectors mixed by ProbeMix (fixed)
RATE = 0.1                # dropout rate (fixed)


def mix(weights, values):
    """Weighted sum over the weights' last dim: weights (..., n), values (..., n, *rest) -> (..., *rest)."""
    extra = values.dim() - weights.dim()
    w = weights.reshape(*weights.shape, *([1] * extra))
    return (w * values).sum(dim=weights.dim() - 1)


class ProbeConcat(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width // 2, bias=False)
        self.c = nn.Linear(width, width // 2, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        u, v = self.a(x), self.c(x)                         # [t1] (a's output), [t2] (c's output)
        j = torch.cat([u, v], dim=-1)                       # [t3]
        return self.out(self.b(j))


class ProbeDropout(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(RATE)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        d = self.drop(h)                                    # [t2]
        return self.out(self.b(d))


class ProbeDetach(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.c = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        s = h.detach()                                      # [t2]
        y = self.b(h) + self.c(s)                           # [t3]
        return self.out(y)


class ProbeMix(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.v = nn.Linear(width, CANDIDATES * width, bias=False)
        self.g = nn.Linear(width, CANDIDATES, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx)
        values = self.v(x).view(B, T, CANDIDATES, -1)       # [t1]
        weights = torch.sigmoid(self.g(x))                  # [t2]
        m = mix(weights, values)                            # [t3]
        return self.out(self.b(m))
```

End with the table(s), then the assumptions list.
