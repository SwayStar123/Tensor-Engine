# Derive the hyperparameter scaling rules for this set of position-pooling probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of two small probe networks, each isolating a reduction over positions (a mean over the sequence; learned softmax pooling over blocks of positions). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Two independent networks, `ProbePositionMean(width=n)`, `ProbePool(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n of `tok`, `a`,
  `v`, `z`, `b` and of the input of `out`; the n columns of `ProbePool`'s positional bias `pos_bias` (4 × n, init 0).
  Fixed: the vocabulary 256, the 16 positions, the 4 positions per pooled block (so 4 blocks).
- **Init.** PyTorch's defaults unless the source sets one: `nn.Embedding` N(0, 1); `nn.Linear` and convolution weights and biases uniform on ±1/√fan_in.
- **Limit.** n → ∞. Batch size, sequence length (16), number of steps, vocabulary (256) and the data are fixed.
- **Training.** A batch of 8 sequences of 16 tokens per step, cross-entropy over the 256-token vocabulary. `ProbePositionMean` gives one row of logits per sequence (shape (8, 256)), trained against one target token per sequence; `ProbePool` gives one row per block of 4 positions (shape (8, 4, 256)), trained against one target token per block.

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
"""Two small token models isolating a reduction over positions. Each embeds 256 token ids into width n (`tok`), applies
hidden layers, the pooling under study, a hidden width-n layer `b`, and an untied output layer `out` to 256 logits.
ProbePositionMean: the mean over the 16 positions, so the model gives one set of logits per sequence, shape (B, 256).
ProbePool: learned softmax pooling over blocks of 4 consecutive positions, per channel: block i outputs
sum_j softmax_j(z_j + P_j) v_j over its 4 positions j, with values v and logits z two hidden layers of the embedding and
P a learned (4 x n) positional bias (init 0), so the model gives logits for each of the 4 blocks, shape (B, 4, 256)."""
import torch
import torch.nn as nn

VOCAB = 256
RATIO = 4                 # positions pooled per block (fixed)


def pool(values, logits, ratio: int, bias):
    """Softmax pooling over blocks of ``ratio`` positions, per channel: values, logits (batch, T, d) ->
    (batch, T // ratio, d); ``bias`` (ratio, d) added to the logits."""
    B, T = values.shape[:2]
    blocks = T // ratio
    shape = (B, blocks, ratio) + tuple(values.shape[2:])
    v = values[:, :blocks * ratio].reshape(shape)
    z = logits[:, :blocks * ratio].reshape(shape) + bias
    return (torch.softmax(z, dim=2) * v).sum(dim=2)


class ProbePositionMean(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        p = h.mean(dim=1)                                   # [t2]
        return self.out(self.b(p))


class ProbePool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.v = nn.Linear(width, width, bias=False)
        self.z = nn.Linear(width, width, bias=False)
        self.pos_bias = nn.Parameter(torch.zeros(RATIO, width))
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        v, z = self.v(x), self.z(x)                         # [t1] v, [t2] z
        p = pool(v, z, RATIO, bias=self.pos_bias)           # [t3]
        return self.out(self.b(p))
```

End with the table(s), then the assumptions list.
