# Derive the hyperparameter scaling rules for this set of routing probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of two small probe networks, each isolating routing or a softmax over features (a top-2 mixture of 4 experts; a softmax within fixed-size groups of channels). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Two independent networks, `ProbeMoE(width=n)`, `ProbeGroupSoftmax(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256.
- **Width n.** Grows: the width n of `tok`, `a`,
  `b`, of the input of `out` and of the router's input (`router` is 4 × n); each expert's matrices `w_up[e]` and
  `w_down[e]` (n × n each, init N(0, 1/n)); the number n/8 of softmax groups in `ProbeGroupSoftmax`. Fixed:
  the vocabulary 256, the 16 positions, the 4 experts and the 2 kept per position (so each expert serves about half of the positions), the
  8 entries per softmax group.
- **Routing.** The choice of the 2 experts is a hard top-2 of the router probabilities: no gradient flows through the
  choice itself; it flows through the 2 kept probabilities (after renormalisation) and the kept experts' outputs.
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
"""Two small next-token models isolating routing and softmax-over-features. Each embeds 256 token ids into width n
(`tok`) and ends in an untied output layer `out` to 256 logits. ProbeMoE: a mixture of 4 experts with top-2 routing:
router probabilities p = softmax(router(x)) over the 4 experts; every expert e computes w_down[e] silu(w_up[e] x)
(hidden width n); per position the 2 experts with the largest p are kept and their outputs summed with weights
p_e / (sum of the 2 kept p). ProbeGroupSoftmax: a hidden width-n layer `a`, its channels split into n/8 groups of 8 and
a softmax taken within each group, then a hidden width-n layer `b`."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
EXPERTS, TOP = 4, 2       # experts and experts kept per position (fixed)
GROUP = 8                 # entries per softmax group (fixed)


def grouped_linear(x, weight, batched: bool = False):
    """A stack of independent matrices weight (G, out, in): y[..., g, :] = weight[g] @ x[..., :] (every member reads the
    same x) or, with ``batched``, weight[g] @ x[..., g, :] (each member reads its own input). Output (..., G, out)."""
    if batched:
        return torch.einsum("...gi,goi->...go", x, weight)
    return torch.einsum("...i,goi->...go", x, weight)


def route(scores, values, k: int):
    """Top-k routing: per position the k experts with the largest scores, weighted by their scores divided by the sum
    of the k kept scores; the weighted sum of their values. scores (..., N), values (..., N, d) -> (..., d)."""
    lead = scores.dim() - 1
    index = scores.detach().topk(k, dim=-1).indices                            # (..., k)
    weights = scores.gather(-1, index)
    weights = weights / weights.sum(-1, keepdim=True)
    chosen = values.gather(lead, index.unsqueeze(-1).expand(*index.shape, values.shape[-1]))   # (..., k, d)
    return (weights.unsqueeze(-1) * chosen).sum(lead)


class ProbeMoE(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.router = nn.Linear(width, EXPERTS, bias=False)
        self.w_up = nn.Parameter(torch.randn(EXPERTS, width, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(EXPERTS, width, width) / width ** 0.5)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        probs = torch.softmax(self.router(x), dim=-1)                   # [t1]
        hidden = F.silu(grouped_linear(x, self.w_up))                   # [t2]
        values = grouped_linear(hidden, self.w_down, batched=True)      # [t3]
        y = route(probs, values, TOP)                                   # [t4]
        return self.out(y)


class ProbeGroupSoftmax(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.groups = width // GROUP
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        h = self.a(self.tok(idx))                                       # [t1]
        s = h.view(B, T, self.groups, GROUP).softmax(dim=-1)            # [t2]
        return self.out(self.b(s.reshape(B, T, -1)))
```

End with the table(s), then the assumptions list.
