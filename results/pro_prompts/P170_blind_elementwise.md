# Derive the hyperparameter scaling rules for this set of elementwise-operation probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of four small probe networks, each isolating an elementwise operation (activations, a gated product, a sum, a learned interpolation). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Four independent networks, `ProbeAct(width=n)`, `ProbeMul(width=n)`, `ProbeAdd(width=n)`, `ProbeLerp(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n
  of `tok`, of every hidden layer (all n × n) and of the input of `out`. `ProbeLerp`'s weight `w` is one learned
  scalar (init 1/2). Fixed: the vocabulary 256, the 16 positions. GELU is the exact (erf) GELU.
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
"""Four small next-token models isolating an elementwise operation. Each embeds 256 token ids into width n (`tok`),
applies hidden width-n layers, the operation under study, and an untied output layer `out` to 256 logits. ProbeAct: four
parallel branches b_f(f(a_f x)), one per activation f in (SiLU, GELU, ReLU, tanh), summed. ProbeMul: the product of two
hidden layers a(x) * c(x) (a gated unit). ProbeAdd: the sum a(x) + c(x). ProbeLerp: a(x) + w * (c(x) - a(x)) with a
learned scalar weight w (init 1/2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256


def hidden(width: int) -> nn.Linear:
    return nn.Linear(width, width, bias=False)


class ProbeAct(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a_silu, self.a_gelu, self.a_relu, self.a_tanh = (hidden(width) for _ in range(4))
        self.b_silu, self.b_gelu, self.b_relu, self.b_tanh = (hidden(width) for _ in range(4))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        y_silu = F.silu(self.a_silu(x))                     # [t1]
        y_gelu = F.gelu(self.a_gelu(x))                     # [t2]
        y_relu = F.relu(self.a_relu(x))                     # [t3]
        y_tanh = torch.tanh(self.a_tanh(x))                 # [t4]
        y = self.b_silu(y_silu) + self.b_gelu(y_gelu) + self.b_relu(y_relu) + self.b_tanh(y_tanh)   # [t5]
        return self.out(y)


class ProbeMul(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a, self.c, self.b = hidden(width), hidden(width), hidden(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        g = self.a(x)                                       # [t1]
        u = self.c(x)                                       # [t2]
        p = g * u                                           # [t3]
        return self.out(self.b(p))


class ProbeAdd(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a, self.c, self.b = hidden(width), hidden(width), hidden(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        s = self.a(x) + self.c(x)                           # [t1]
        return self.out(self.b(s))


class ProbeLerp(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a, self.c, self.b = hidden(width), hidden(width), hidden(width)
        self.w = nn.Parameter(torch.tensor(0.5))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        u, v = self.a(x), self.c(x)                         # [t1] (a's output), [t2] (c's output)
        m = torch.lerp(u, v, self.w)                        # [t3]
        return self.out(self.b(m))
```

End with the table(s), then the assumptions list.
