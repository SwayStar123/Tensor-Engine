# Derive the hyperparameter scaling rules for this mHC language model

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a small Llama-style language model on manifold-constrained hyper-connections (DeepSeek-V4 style mHC: 4 residual streams, Sinkhorn-projected stream mixing). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `MHC(width=n, depth=L)`, defaults otherwise: `vocab=256`, `head_dim=16`; 4 residual streams
  (`STREAMS`, called `n` inside `HyperConnection`). Reference point: n = 64, L = 1.
- **Width n.** Grows: the model width (every stream's width); the query heads n/16 and the key/value heads n/64
  (heads / 4); the SwiGLU hidden width 11n/4; the input of every `hc.fn` (the 4 streams flattened and
  RMS-normalised, 4n entries, mapped to 24 = (2 + 4) · 4 coefficient logits) and of `collapse.fn` (4n → 4). Fixed: the
  4 streams, head_dim 16, the vocabulary 256, the Sinkhorn's 20 rounds and its ε = 10⁻⁶, the gates `alpha_*` (one
  entry each) and the static biases `base_*` (4 entries and 4 × 4).
- **Depth L.** The number of blocks. Each block has two sublayers (attention, SwiGLU), each with its own
  hyper-connection, so 2L sublayers read from and write into the streams.
- **Batch B.** The number of sequences in a training step, each of 32 tokens (a step sees 32·B tokens).
  Reference point: B = 8.
- **Training duration D.** The total number of training tokens; the run takes S = D / (32·B) steps. Reference point:
  D = 2^20 tokens (4096 steps at B = 8).
- **Gradient-noise convention (use exactly this).** For any parameter entry, one sequence's gradient is the mean
  gradient A plus noise of standard deviation σ. σ (the per-sequence noise) is fixed: it does not change with B or D.
  Use independent Gaussian gradient noise across steps for this convention; the step noise is σ/√B. The mean gradient scales as A ∝ σ·D^(-1/2), and the total distance each
  parameter moves over the run is held fixed (order one in B and D). At the reference point a step's gradient noise
  dominates its mean (A ≪ σ/√B): the noise-dominated regime. Along n and L the init / feature-learning analysis is the
  usual one; this convention is about B and D.
- **Limit.** n, L, B, D → ∞, independently or together. Stream count (4), sequence length, vocabulary and the data distribution are
  fixed.
- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A training step sees a batch of B sequences of 32 tokens.

## The optimizers
**Table 1 (report this first).** **AdamW** on every parameter: β1 = 0.9, β2 = 0.95 at the reference point, bias correction, and ε added to √v̂, outside the square root: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. β1 and β2 are slow memories: each moving average is set to span a fixed fraction of the run, so its length in steps is proportional to the number of steps S. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n, L, B and D as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂);
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

**Batch and duration.** For every parameter give the exponents of B and D as well as those of n and L:
of η, ε, λ, 1 − β1 and 1 − β2 (or 1 − β of a momentum; say "fixed" where it does not scale), as exact rationals. Init
std and multipliers do not depend on B or D. Where a coefficient's B or D scaling cannot be fixed under this
convention, say "undetermined" and why.

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n, L, B and D, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""A Llama-style language model on manifold-constrained hyper-connections (mHC, DeepSeek-V4 style): the token embedding
copied into 4 residual streams (`STREAMS`); every sublayer (GQA attention with RoPE and RMS-normalised queries / keys,
or a SwiGLU feed-forward) reads a weighted mix A X of the streams, writes C (x) F into every stream and mixes the
streams by a Sinkhorn-projected (approximately doubly stochastic) matrix B; A, B, C come from one projection of the
normalised flattened streams, gated by learned scalars alpha, plus static learned biases. The streams are collapsed by a
sigmoid-weighted mix before the final norm and the untied head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

STREAMS = 4
ROPE_BASE = 10000.0


def rotary(x):
    """Rotate-half RoPE over the last dim of x (B, T, heads, d)."""
    T, d = x.shape[1], x.shape[-1]
    inv = ROPE_BASE ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]
    shape = (1, T, 1, d // 2)
    cos, sin = angles.cos().view(shape), angles.sin().view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def sinkhorn(logits, iters=20, eps=1e-6):
    """Project square logits (..., n, n): a softmax over the last axis (+ eps), a column normalisation, then 19 rounds
    of row and column normalisation, each denominator + eps."""
    x = logits.softmax(dim=-1) + eps
    x = x / (x.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + eps)
        x = x / (x.sum(dim=-2, keepdim=True) + eps)
    return x


class Attention(nn.Module):
    """Causal GQA attention (kv heads = heads / 4) with RoPE, RMS-normalising queries and keys per head."""

    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.heads = width // head_dim
        self.kv_heads = max(1, self.heads // 4)
        self.head_dim = head_dim
        self.wq = nn.Linear(width, self.heads * head_dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(self.heads * head_dim, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        q = F.rms_norm(self.wq(z).view(batch, seq, self.heads, self.head_dim), (self.head_dim,))
        k = F.rms_norm(self.wk(z).view(batch, seq, self.kv_heads, self.head_dim), (self.head_dim,))
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 11 * width // 4
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class HyperConnection(nn.Module):
    """One sublayer's read A = sigmoid(.) + 1e-6, write C = 2 sigmoid(.) and Sinkhorn mixing B."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre, self.base_post = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.base_res = nn.Parameter(torch.zeros(n, n))

    def forward(self, X):                       # X (B, T, n, d)
        B, T, n = X.shape[0], X.shape[1], self.n
        mixes = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))
        pre = torch.sigmoid(mixes[..., :n] * self.alpha_pre + self.base_pre) + 1e-6
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * self.alpha_post + self.base_post)
        res = mixes[..., 2 * n:].reshape(B, T, n, n) * self.alpha_res + self.base_res
        return pre, post, sinkhorn(res)


class Sublayer(nn.Module):
    """X'_k = sum_j B_jk X_j + C_k F(norm(sum_j A_j X_j))."""

    def __init__(self, d: int, body: nn.Module):
        super().__init__()
        self.hc, self.norm, self.body = HyperConnection(STREAMS, d), nn.RMSNorm(d), body

    def forward(self, X):
        pre, post, comb = self.hc(X)
        branch = self.body(self.norm(torch.einsum("btj,btjd->btd", pre, X)))
        return torch.einsum("btjk,btjd->btkd", comb, X) + post[..., None] * branch[..., None, :]


class Block(nn.Module):
    def __init__(self, d: int, head_dim: int):
        super().__init__()
        self.attn = Sublayer(d, Attention(d, head_dim))
        self.mlp = Sublayer(d, SwiGLU(d))

    def forward(self, X):
        return self.mlp(self.attn(X))


class Collapse(nn.Module):
    """The streams collapsed by a sigmoid-weighted mix."""

    def __init__(self, d: int):
        super().__init__()
        self.nd = STREAMS * d
        self.fn = nn.Linear(STREAMS * d, STREAMS, bias=False)
        self.alpha = nn.Parameter(torch.full((1,), 0.01))
        self.base = nn.Parameter(torch.zeros(STREAMS))

    def forward(self, X):
        pre = torch.sigmoid(self.fn(F.rms_norm(X.flatten(-2), (self.nd,))) * self.alpha + self.base) + 1e-6
        return torch.einsum("btj,btjd->btd", pre, X)


class MHC(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int = 256, head_dim: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width, head_dim) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))
```

End with the table(s), then the assumptions list.
