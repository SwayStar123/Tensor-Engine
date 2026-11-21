# Derive the hyperparameter scaling rules for this Llama language model

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a Llama-style decoder-only language model (pre-norm, GQA attention with QK-norm and RoPE, SwiGLU). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `Llama(width=n, depth=L)`, defaults otherwise: `vocab=50304`, `head_dim=64`, `qk_norm=True`.
  Reference point: n = 256, L = 1.
- **Width n.** Grows: the model width, the number of query heads n/64, the number of key/value heads n/256 (heads / 4),
  the SwiGLU hidden width 11n/4. Fixed: head_dim, the vocabulary.
- **Depth L.** The number of blocks; each block has two residual branches (attention, SwiGLU), so the network has 2L
  residual branches.
- **Batch B.** The number of sequences in a training step, each of 32 tokens (a step sees 32·B tokens).
  Reference point: B = 8.
- **Training duration D.** The total number of training tokens; the run takes S = D / (32·B) steps. Reference point:
  D = 2^20 tokens (4096 steps at B = 8).
- **Gradient-noise convention (use exactly this).** For any parameter entry, one sequence's gradient is the mean
  gradient A plus noise of standard deviation σ. σ (the per-sequence noise) is fixed: it does not change with B or D.
  A step's minibatch gradient has noise σ/√B. The mean gradient scales as A ∝ σ·D^(-1/2), and the total distance each
  parameter moves over the run is held fixed (order one in B and D). At the reference point a step's gradient noise
  dominates its mean (A ≪ σ/√B): the noise-dominated regime. Along n and L the init / feature-learning analysis is the
  usual one; this convention is about B and D.
- **Limit.** n, L, B, D → ∞, independently or together. Sequence length, vocabulary and the data distribution are
  fixed.
- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A training step sees a batch of B sequences of 32 tokens.

## The optimizers
**Table 1 (report this first).** **Muon** on `blocks.*.mixer.wk.weight`, `blocks.*.mixer.wo.weight`, `blocks.*.mixer.wq.weight`, `blocks.*.mixer.wv.weight`, `blocks.*.mlp.w1.weight`, `blocks.*.mlp.w2.weight`, `blocks.*.mlp.w3.weight` (the matrices whose two dimensions both grow with n). Nesterov momentum with β = 0.95: M ← β·M + G, N = G + β·M; then N is normalised as N / (‖N‖_F + ε) and orthogonalised by a fixed number of Newton–Schulz (quintic) iterations, O ≈ polar(N) (unit singular values); U = 0.2·√max(fan_out, fan_in)·O (update-RMS matching to 0.2 at full rank). Muon's momentum β = 0.95 is fixed: it does not change with B or D. **AdamW** on every other parameter: `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight`, `norm.weight`, `out.weight`, `tok.weight`; β1 = 0.9, β2 = 0.95 at the reference point, bias correction, U = m̂ / (√v̂ + ε) with ε added to √v̂; AdamW's β1 and β2 are slow memories: each moving average is set to span a fixed fraction of the run, so its length in steps is proportional to the number of steps S. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n, L, B and D as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂) for parameters on an Adam-type update; for other updates, the ε of their
  normalisation if you think it matters, else say "irrelevant";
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
"""A Llama-style decoder-only language model: pre-norm blocks of causal GQA attention (RoPE, RMS-normalised queries and
keys per head) and a SwiGLU feed-forward, a token embedding, a final RMSNorm and an untied output head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class Attention(nn.Module):
    """Causal GQA attention (kv heads = heads / 4) with RoPE, optionally RMS-normalising queries and keys per head."""

    def __init__(self, width: int, head_dim: int, qk_norm: bool):
        super().__init__()
        self.heads = width // head_dim
        self.kv_heads = max(1, self.heads // 4)
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.wq = nn.Linear(width, self.heads * head_dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(self.heads * head_dim, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        q = self.wq(z).view(batch, seq, self.heads, self.head_dim)
        k = self.wk(z).view(batch, seq, self.kv_heads, self.head_dim)
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=True,
        )
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 11 * width // 4      # ~Llama's 8/3, exactly proportional to width
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class LlamaBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, qk_norm: bool):
        super().__init__()
        if width // head_dim == 0 or width % head_dim or width % 4:
            raise ValueError(f"Llama width {width} must be divisible by head_dim {head_dim} and by 4")
        self.attn_norm = nn.RMSNorm(width)
        self.mixer = Attention(width, head_dim, qk_norm)
        self.mlp_norm = nn.RMSNorm(width)
        self.mlp = SwiGLU(width)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Llama(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int = 50304, head_dim: int = 64, qk_norm: bool = True):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([LlamaBlock(width, head_dim, qk_norm) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
```

End with the table(s), then the assumptions list.
