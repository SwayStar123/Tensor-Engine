# Derive the hyperparameter scaling rules for this set of residual-stream probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of three small probe networks, each isolating how a stack of blocks reads and writes a residual stream (a plain residual stream, 4 hyper-connected stream copies mixed by a Sinkhorn matrix, a learned softmax read over the list of block outputs). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Three independent networks, `ProbeResidual(width=n, depth=L)`, `ProbeHyper(width=n, depth=L)`, `ProbeDepthRead(width=n, depth=L)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 256, L = 1.
- **Width n.** Grows: the
  width n of `tok`, of every block's `mlp.a` and `mlp.b` (n × n), of the input of `out` and of every depth-read query
  (`query`, length n, init 0); the 4n inputs of `ProbeHyper`'s `read`, `write`, `mixing` and `collapse` (their
  outputs 4, 4, 16 and 4 are fixed). Fixed: the vocabulary 256, the 16 positions, the 4 stream copies, the 20 Sinkhorn iterations and their
  ε 1e-6, the RMS-normalisation ε (PyTorch's default for `F.rms_norm`; 1e-12 in the depth read).
- **Depth L.** The number of blocks in `blocks`; each block has one branch (its MLP), so the network has L branches.
  In `ProbeDepthRead` block l reads a mixture of l + 1 entries (the embedding and the l earlier blocks' outputs) and
  the output layer one of L + 1; with the queries at 0 at init every mixture is uniform.
- **Init.** PyTorch's defaults unless the source sets one: `nn.Embedding` N(0, 1); `nn.Linear` and convolution weights and biases uniform on ±1/√fan_in.
- **Limit.** n → ∞ and L → ∞, independently or together. Batch size, sequence length (16), number of steps, vocabulary (256) and the data are fixed.
- **Training.** Next-token language modelling over the 256-token vocabulary: the cross-entropy of the logits `model(idx)` (shape (8, 16, 256)) against the next token at every position. A training step sees a batch of 8 sequences of 16 tokens.

## The optimizers
**Table 1 (report this first).** **AdamW** on every parameter: β1 = 0.9, β2 = 0.95, bias correction, and ε **added to √v̂, outside the square root**: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. Decoupled weight decay: every parameter has its own learning rate η and weight decay λ, W ← W − η·λ·W − η·U each step.

**Table 2.** **SGD with heavy-ball momentum** on every parameter: M ← β·M + G with β = 0.9, U = M (no normalisation, no ε). Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n and L as exact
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
several), give the exponents of n and L of: (a) its typical entry RMS at init; (b) the typical entry RMS of the loss
gradient ∂ℓ/∂t at init (ℓ the training loss below); (c) the typical entry RMS of its change per training step during
training (from the first steps on) under your Table 1 rules. Name each row by its tag and the expression it marks.

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n and L, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""Three small next-token models isolating a residual stream over a stack of L blocks. Each embeds 256 token ids into
width n (`tok`), runs L blocks, and applies an untied output layer `out` to 256 logits. Every block's branch is the
same two-layer ReLU MLP b(relu(a(h))) (a, b: n -> n); only how the branch reads and writes the stream differs.
ProbeResidual: a plain residual stream, x <- x + b(relu(a(x))). ProbeHyper: 4 parallel copies of the stream (all equal
to the embedding at the start); each block reads a sigmoid-weighted sum of the copies, mixes the copies by a
doubly-stochastic matrix (Sinkhorn normalisation of logits computed from the RMS-normalised copies) and writes its
branch into every copy with a sigmoid weight; a final sigmoid-weighted sum of the copies feeds `out`. ProbeDepthRead:
the stream is the list of what was written (the embedding, then each block's output); each block, and the output
layer, reads a softmax mixture over the list with a learned query (init 0) scoring each RMS-normalised entry."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
STREAMS = 4               # copies of the stream in ProbeHyper (fixed)
SINKHORN_ITERS, SINKHORN_EPS = 20, 1e-6
KEY_EPS = 1e-12           # the depth read's RMS normalisation


def mix(weights, values):
    """Weighted sum over the weights' last dim: weights (..., n), values (..., n, *rest) -> (..., *rest)."""
    extra = values.dim() - weights.dim()
    w = weights.reshape(*weights.shape, *([1] * extra))
    return (w * values).sum(dim=weights.dim() - 1)


def sinkhorn(logits):
    """Alternate row and column normalisations of square logits (..., n, n), ending on the columns."""
    x = logits.softmax(dim=-1) + SINKHORN_EPS
    x = x / (x.sum(dim=-2, keepdim=True) + SINKHORN_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + SINKHORN_EPS)
        x = x / (x.sum(dim=-2, keepdim=True) + SINKHORN_EPS)
    return x


def hyper_residual(stream, mixing, write, branch):
    """out[..., k, :] = sum_j mixing[..., j, k] stream[..., j, :] + write[..., k] branch[..., :]: stream (B, T, n, d),
    mixing (B, T, n, n), write (B, T, n), branch (B, T, d)."""
    lead = mixing.dim() - 2
    extra = stream.dim() - lead - 1
    mixed = (mixing.reshape(*mixing.shape, *([1] * extra)) * stream.unsqueeze(lead + 1)).sum(lead)
    lead = write.dim() - 1
    return mixed + write.reshape(*write.shape, *([1] * (branch.dim() - lead))) * branch.unsqueeze(lead)


def depth_stack(x):
    """A list of entries holding x (batch, positions, features) as its first entry: (batch, positions, 1, features)."""
    return x.unsqueeze(2)


def depth_push(stack, entry):
    """Append ``entry`` (batch, positions, features) to ``stack`` (batch, positions, entries, features)."""
    return torch.cat([stack, entry.unsqueeze(2)], dim=2)


def depth_read(stack, query):
    """sum_s softmax_s(query . RMSNorm(v_s)) v_s over the entries v_s of ``stack``; ``query`` (features,)."""
    keys = stack * torch.rsqrt(stack.pow(2).mean((3,), keepdim=True) + KEY_EPS)
    logits = (keys * query).sum((3,))                                           # (batch, positions, entries)
    alpha = torch.softmax(logits, dim=2)
    return (alpha.reshape(*alpha.shape, 1) * stack).sum(2)


class MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)

    def forward(self, h):
        return self.b(F.relu(self.a(h)))


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mlp = MLP(width)

    def forward(self, x):
        return x + self.mlp(x)                              # [t2] (the stream after the block)


class ProbeResidual(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([ResidualBlock(width) for _ in range(depth)])
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)                                   # [t1]
        for block in self.blocks:
            x = block(x)
        return self.out(x)


class HyperBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.flat = STREAMS * width
        self.read = nn.Linear(self.flat, STREAMS, bias=False)
        self.write = nn.Linear(self.flat, STREAMS, bias=False)
        self.mixing = nn.Linear(self.flat, STREAMS * STREAMS, bias=False)
        self.mlp = MLP(width)

    def forward(self, X):
        B, T = X.shape[:2]
        z = F.rms_norm(X.flatten(-2), (self.flat,))
        pre = torch.sigmoid(self.read(z))
        post = torch.sigmoid(self.write(z))                 # [t3]
        res = sinkhorn(self.mixing(z).view(B, T, STREAMS, STREAMS))     # [t2]
        branch = self.mlp(mix(pre, X))                      # [t4]
        return hyper_residual(X, res, post, branch)         # [t5] (the copies after the block)


class ProbeHyper(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.flat = STREAMS * width
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([HyperBlock(width) for _ in range(depth)])
        self.collapse = nn.Linear(self.flat, STREAMS, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        X = self.tok(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)     # [t1] (B, T, 4, n)
        for block in self.blocks:
            X = block(X)
        weights = torch.sigmoid(self.collapse(F.rms_norm(X.flatten(-2), (self.flat,))))
        return self.out(mix(weights, X))


class DepthBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))
        self.mlp = MLP(width)

    def forward(self, stack):
        h = depth_read(stack, self.query)                   # [t2]
        return depth_push(stack, self.mlp(h))               # the block's output (pushed): [t3]


class ProbeDepthRead(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([DepthBlock(width) for _ in range(depth)])
        self.query = nn.Parameter(torch.zeros(width))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.tok(idx))                  # [t1]
        for block in self.blocks:
            stack = block(stack)
        return self.out(depth_read(stack, self.query))      # the final read: [t4]
```

End with the table(s), then the assumptions list.
