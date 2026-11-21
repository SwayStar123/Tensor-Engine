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
- **Limit.** n → ∞ and L → ∞, independently or together. Batch size (one sequence), sequence length (one token), number of steps, vocabulary
  and the data are fixed.
- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A training step sees **one sequence of one token** (`idx` of shape (1, 1)), so each weight's gradient in a step is a single outer product (rank one).

## The optimizers
**Table 1 (report this first).** **SOAP** on every 2-D weight (every `nn.Linear` weight, `tok.weight` and `out.weight`), viewing each as its stored (rows × columns) matrix G: L ← β2·L + (1 − β2)·G Gᵀ, R ← β2·R + (1 − β2)·Gᵀ G; at step 1 and every 10 steps after, Q_L and Q_R are refreshed to the eigenvectors of L + ε I and R + ε I (adding ε I moves no eigenvector); M ← β1·M + (1 − β1)·G (bias-corrected M̂); the rotated gradient G' = Q_Lᵀ G Q_R updates an entrywise second moment V ← β2·V + (1 − β2)·G'² (bias-corrected V̂; V is kept in the coordinates it was accumulated in, not rotated when the bases are refreshed); U = Q_L · [(Q_Lᵀ M̂ Q_R) / (√V̂ + ε)] · Q_Rᵀ (Adam in the rotated basis, rotated back). β1 = 0.9, β2 = 0.95. **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε)) on the RMSNorm gains. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step). **Given property of the gradient statistics (an input, not to be worked out):** each step's gradient is rank one, but L and R accumulate many steps, so in their eigenbases a step's rotated gradient Q_Lᵀ G Q_R is not concentrated: its Frobenius norm is spread evenly over about fan_out^(1/2) rotated coordinates on the left times fan_in^(1/2) rotated coordinates on the right (fan_out^(1/2)·fan_in^(1/2) entries of comparable size), the other entries negligible; the same holds for the rotated momentum.

**Table 2.** **SOAP** on every 2-D weight (every `nn.Linear` weight, `tok.weight` and `out.weight`), viewing each as its stored (rows × columns) matrix G: L ← β2·L + (1 − β2)·G Gᵀ, R ← β2·R + (1 − β2)·Gᵀ G; at step 1 and every 10 steps after, Q_L and Q_R are refreshed to the eigenvectors of L + ε I and R + ε I (adding ε I moves no eigenvector); M ← β1·M + (1 − β1)·G (bias-corrected M̂); the rotated gradient G' = Q_Lᵀ G Q_R updates an entrywise second moment V ← β2·V + (1 − β2)·G'² (bias-corrected V̂; V is kept in the coordinates it was accumulated in, not rotated when the bases are refreshed); U = Q_L · [(Q_Lᵀ M̂ Q_R) / (√V̂ + ε)] · Q_Rᵀ (Adam in the rotated basis, rotated back). β1 = 0.9, β2 = 0.95. **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε)) on the RMSNorm gains. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step). **Given property of the gradient statistics (an input, not to be worked out):** in the eigenbases of L and R each step's rotated gradient Q_Lᵀ G Q_R is concentrated on a single rotated coordinate on each side (one entry carries its Frobenius norm), as when L and R are dominated by the current gradient's own singular vectors; the same holds for the rotated momentum.

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n and L as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: SOAP's ε (added to √V̂ in the rotated basis) and, for the gains, Adam's ε (added to √v̂);
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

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
