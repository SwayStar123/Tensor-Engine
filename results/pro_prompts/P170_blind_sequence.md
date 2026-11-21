# Derive the hyperparameter scaling rules for this set of sequence-mixer probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of three small probe networks, each isolating a causal sequence mixer (a prefix sum, a short causal convolution, a delta-rule recurrence). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Three independent networks, `ProbeScan(width=n)`, `ProbeShortConv(width=n)`, `ProbeDelta(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n of
  `tok`, `a`, `b`, `q`, `k`, `v`, `o` and of the input of `out`; the channels n of `ProbeShortConv`'s `taps` (n × 4,
  init N(0, 1/4)); the number of heads n/32 in `ProbeDelta`, so also the outputs of `beta` (n/32 × n). Fixed:
  the vocabulary 256, the 16 positions (the prefix sum and the recurrence run over 16 positions from a zero state), the 4 taps, the head
  dimension 32 of the delta rule's keys, queries and values (its state is 32 × 32 per head).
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
"""Three small next-token models isolating a causal sequence mixer. Each embeds 256 token ids into width n (`tok`),
applies hidden layers, the mixer under study, a hidden width-n layer, and an untied output layer `out` to 256 logits.
ProbeScan: a prefix sum over the 16 positions (position t holds the sum of positions 0 .. t). ProbeShortConv: a causal
depthwise convolution over positions with 4 learned taps per channel. ProbeDelta: a DeltaNet layer: queries and keys
per head (n/32 heads of 32 channels) L2-normalised, a sigmoid write strength per head, the delta-rule recurrence
S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T with readout o_t = S_t^T q_t, then an output projection."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
HEAD = 32                 # channels per head (fixed): heads grow with the width
KERNEL = 4                # convolution taps (fixed)


def short_conv(x, weight):
    """Causal depthwise convolution: y_t[c] = sum_{j<K} weight[c, j] x_{t-j}[c], zero padding before the first
    position. x (B, T, *C), weight (*C, K) (tap j multiplies the input j positions back). Returns (B, T, *C)."""
    B, T = x.shape[:2]
    channels, K = tuple(weight.shape[:-1]), weight.shape[-1]
    C = math.prod(channels)
    xf = x.reshape(B, T, C).transpose(1, 2)                                     # (B, C, T)
    y = F.conv1d(F.pad(xf, (K - 1, 0)), weight.reshape(C, 1, K).flip(-1), groups=C)
    return y.transpose(1, 2).reshape(B, T, *channels)


def delta_rule(q, k, v, beta):
    """The delta-rule scan, per head: S <- S - beta_t k_t (k_t^T S) + beta_t k_t v_t^T, output o_t = S^T q_t. q, k
    (B, T, H, dk), v (B, T, H, dv), beta (B, T, H). Computed in at least float32."""
    B, T, H, dk, dv = q.shape[0], q.shape[1], q.shape[2], q.shape[-1], v.shape[-1]
    dtype = torch.float32
    for x in (q, k, v, beta):
        dtype = torch.promote_types(dtype, x.dtype)
    qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
    bf = beta.reshape(B, T, H, 1, 1).to(dtype)
    state = torch.zeros(B, H, dk, dv, dtype=dtype, device=q.device)
    outs = []
    for t in range(T):
        write = bf[:, t] * kf[:, t].unsqueeze(-1)
        state = state - write * torch.einsum("bhk,bhkv->bhv", kf[:, t], state).unsqueeze(-2)
        state = state + write * vf[:, t].unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
    return torch.stack(outs, 1).to(v.dtype)


class ProbeScan(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        c = torch.cumsum(h, dim=1)                          # [t2]
        return self.out(self.b(c))


class ProbeShortConv(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.taps = nn.Parameter(torch.randn(width, KERNEL) / KERNEL ** 0.5)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        c = short_conv(h, self.taps)                        # [t2]
        return self.out(self.b(c))


class ProbeDelta(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.beta = nn.Linear(width, self.heads, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx)
        shape = (B, T, self.heads, HEAD)
        q = F.normalize(self.q(x).view(shape), dim=-1)      # [t1]
        k = F.normalize(self.k(x).view(shape), dim=-1)      # [t2]
        v = self.v(x).view(shape)                           # [t3]
        beta = torch.sigmoid(self.beta(x))                  # [t4]
        o = delta_rule(q, k, v, beta=beta)                  # [t5]
        return self.out(self.o(o.reshape(B, T, -1)))
```

End with the table(s), then the assumptions list.
