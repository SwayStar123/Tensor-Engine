# Derive the hyperparameter scaling rules for this hybrid Gated DeltaNet / attention language model

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a hybrid Llama-style language model whose blocks cycle three Gated DeltaNet token mixers and one GQA attention mixer, each block followed by a SwiGLU feed-forward. Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `Llama(width=n, depth=4, mixers=("gdn", "gdn", "gdn", "attention"))`, defaults
  otherwise: `vocab=50304`, `head_dim=64`, `qk_norm=True`. So `blocks.0`–`blocks.2` are Gated DeltaNet blocks and `blocks.3`
  is an attention block. Reference point: n = 256.
- **Width n.** Grows: the model width; the number of heads n/64 in every mixer (attention and delta mixers); the
  attention's key/value heads n/256 (heads / 4); each delta mixer's inner width n (heads × 64), its gate `b_proj`
  (one output per head, n/64 × n) and its per-head short-convolution taps (n/64 × 64 × 4); the SwiGLU hidden width
  11n/4. Fixed: head_dim 64, the convolution length 4, the vocabulary.
  The GDN decay projection `a_proj` has one output per head (n/64 × n).
- **Depth.** Fixed at 4 blocks (not a scaling axis).
- **Batch B.** The number of sequences in a training step, each of 32 tokens (a step sees 32·B tokens).
  Reference point: B = 8.
- **Training duration D.** The total number of training tokens; the run takes S = D / (32·B) steps. Reference point:
  D = 2^20 tokens (4096 steps at B = 8).
- **Gradient-noise convention (use exactly this).** For any parameter entry, one sequence's gradient is the mean
  gradient A plus noise of standard deviation σ. σ (the per-sequence noise) is fixed: it does not change with B or D.
  Use independent Gaussian gradient noise across steps for this convention; the step noise is σ/√B. The mean gradient scales as A ∝ σ·D^(-1/2), and the total distance each
  parameter moves over the run is held fixed (order one in B and D). At the reference point a step's gradient noise
  dominates its mean (A ≪ σ/√B): the noise-dominated regime. Along n the init / feature-learning analysis is the
  usual one; this convention is about B and D.
- **Limit.** n, B, D → ∞, independently or together. Sequence length, vocabulary and the data distribution are
  fixed.
- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A training step sees a batch of B sequences of 32 tokens.

## The optimizers
**Table 1 (report this first).** **AdamW** on every parameter: β1 = 0.9, β2 = 0.95 at the reference point, bias correction, and ε added to √v̂, outside the square root: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. β1 and β2 are slow memories: each moving average is set to span a fixed fraction of the run, so its length in steps is proportional to the number of steps S. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n, B and D as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂);
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

**Batch and duration.** For every parameter give the exponents of B and D as well as those of n:
of η, ε, λ, 1 − β1 and 1 − β2 (or 1 − β of a momentum; say "fixed" where it does not scale), as exact rationals. Init
std and multipliers do not depend on B or D. Where a coefficient's B or D scaling cannot be fixed under this
convention, say "undetermined" and why.

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n, B and D, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""A hybrid Llama-style language model: pre-norm blocks whose token mixer follows a layer pattern (causal GQA attention,
Gated DeltaNet or Kimi Delta Attention, cycled over the depth), each followed by a SwiGLU feed-forward; a token
embedding, a final RMSNorm and an untied output head."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ROPE_BASE = 10000.0
MIXERS = ("attention", "gdn", "kda")
KERNEL = 4               # the delta mixers' short-convolution taps
DECAY_BIAS = -4.0        # the decay logit's constant init: retention exp(-5 sigmoid(-4)) ~ 0.91 per position
DECAY_LOG_FLOOR = -5.0   # the smallest log retention per position
DECAY_CAP = 1.0 - 2.0 ** -24    # the retention stays strictly below one in float32
# the delta mixers' output norm: a fixed eps, since o = beta (q.k) v can vanish (position 0)
OUTPUT_NORM_EPS = 1e-6


def rotary(x):
    """Rotate-half RoPE over the last dim of x (B, T, heads, d)."""
    T, d = x.shape[1], x.shape[-1]
    inv = ROPE_BASE ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]
    shape = (1, T, 1, d // 2)
    cos, sin = angles.cos().view(shape), angles.sin().view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def bounded_decay(x):
    """Per-position retention in [e^-5, 1): exp(-5 sigmoid(x)), capped just below one."""
    return torch.minimum(torch.exp(DECAY_LOG_FLOOR * torch.sigmoid(x)), torch.tensor(DECAY_CAP, dtype=x.dtype))


def short_conv(x, weight):
    """Causal depthwise convolution: y_t[c] = sum_{j<K} weight[c, j] x_{t-j}[c], zero padding before the first
    position. x (B, T, *C), weight (*C, K) (tap j multiplies the input j positions back). Returns (B, T, *C)."""
    B, T = x.shape[:2]
    channels, K = tuple(weight.shape[:-1]), weight.shape[-1]
    C = math.prod(channels)
    xf = x.reshape(B, T, C).transpose(1, 2)                                     # (B, C, T)
    y = F.conv1d(F.pad(xf, (K - 1, 0)), weight.reshape(C, 1, K).flip(-1), groups=C)
    return y.transpose(1, 2).reshape(B, T, *channels)


def delta_rule(q, k, v, decay, beta):
    """The gated delta-rule scan, per head: S <- a_t S (a_t per head, or per key channel), then
    S <- S - beta_t k_t (k_t^T S) + beta_t k_t v_t^T, output o_t = S^T q_t. q, k (B, T, H, dk), v (B, T, H, dv),
    decay (B, T, H) or (B, T, H, dk), beta (B, T, H). Computed in at least float32."""
    B, T, H, dk, dv = q.shape[0], q.shape[1], q.shape[2], q.shape[-1], v.shape[-1]
    dtype = torch.float32
    for x in (q, k, v, decay, beta):
        dtype = torch.promote_types(dtype, x.dtype)
    qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
    af = decay.reshape(B, T, H, -1).to(dtype)
    bf = beta.reshape(B, T, H, 1, 1).to(dtype)
    state = torch.zeros(B, H, dk, dv, dtype=dtype, device=q.device)
    outs = []
    for t in range(T):
        state = af[:, t].unsqueeze(-1) * state
        write = bf[:, t] * kf[:, t].unsqueeze(-1)
        state = state - write * torch.einsum("bhk,bhkv->bhv", kf[:, t], state).unsqueeze(-2)
        state = state + write * vf[:, t].unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
    return torch.stack(outs, 1).to(v.dtype)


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


class DeltaMixer(nn.Module):
    """Gated DeltaNet (``mixer="gdn"``: one decay per head) or Kimi Delta Attention (``"kda"``: a decay per key channel
    through a fixed rank-``head_dim`` bottleneck), otherwise identical."""

    def __init__(self, width: int, head_dim: int, mixer: str):
        super().__init__()
        self.heads, self.head_dim = width // head_dim, head_dim
        inner = self.heads * head_dim
        self.wq, self.wk, self.wv = (nn.Linear(width, inner, bias=False) for _ in range(3))
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(self.heads, head_dim, KERNEL) / KERNEL**0.5)
                                                 for _ in range(3))
        self.b_proj = nn.Linear(width, self.heads, bias=False)
        self.channel = mixer == "kda"
        if self.channel:
            self.f_down, self.f_up = nn.Linear(width, head_dim, bias=False), nn.Linear(head_dim, inner, bias=False)
        else:
            self.a_proj = nn.Linear(width, self.heads, bias=False)
        self.decay_bias = nn.Parameter(torch.full((inner if self.channel else self.heads,), DECAY_BIAS))
        self.g_proj = nn.Linear(width, inner, bias=False)
        self.wo = nn.Linear(inner, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        shape = (batch, seq, self.heads, self.head_dim)
        q = F.normalize(F.silu(short_conv(self.wq(z).view(shape), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(self.wk(z).view(shape), self.k_conv)), dim=-1)
        v = F.silu(short_conv(self.wv(z).view(shape), self.v_conv))
        beta = torch.sigmoid(self.b_proj(z))
        if self.channel:
            decay = bounded_decay(self.f_up(self.f_down(z)) + self.decay_bias).view(shape)
        else:
            decay = bounded_decay(self.a_proj(z) + self.decay_bias)
        o = F.rms_norm(delta_rule(q, k, v, decay, beta), (self.head_dim,), eps=OUTPUT_NORM_EPS)
        gate = torch.sigmoid(self.g_proj(z)).view(shape)
        return self.wo((gate * o).reshape(batch, seq, -1))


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
    """``qk_norm`` applies to an attention mixer (the delta mixers L2-normalise q and k)."""

    def __init__(self, width: int, head_dim: int, qk_norm: bool, mixer: str = "attention"):
        super().__init__()
        if width // head_dim == 0 or width % head_dim or width % 4:
            raise ValueError(f"Llama width {width} must be divisible by head_dim {head_dim} and by 4")
        if mixer not in MIXERS:
            raise ValueError(f"Llama mixer must be one of {MIXERS}, got {mixer!r}")
        self.attn_norm = nn.RMSNorm(width)
        self.mixer = (Attention(width, head_dim, qk_norm) if mixer == "attention"
                      else DeltaMixer(width, head_dim, mixer))
        self.mlp_norm = nn.RMSNorm(width)
        self.mlp = SwiGLU(width)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


def layer_mixers(mixers, depth):
    """Block i's mixer: the pattern ``mixers`` cycled over ``depth`` blocks, which must hold whole patterns."""
    if not mixers or depth % len(mixers):
        raise ValueError(f"Llama depth {depth} must be a positive multiple of the layer pattern {mixers!r}")
    return [mixers[i % len(mixers)] for i in range(depth)]


class Llama(nn.Module):
    """``mixers``: the layer pattern (`layer_mixers`)."""

    def __init__(self, width: int, depth: int, vocab: int = 50304, head_dim: int = 64, qk_norm: bool = True,
                 mixers: tuple = ("attention",)):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([LlamaBlock(width, head_dim, qk_norm, mixer)
                                     for mixer in layer_mixers(tuple(mixers), depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
```

End with the table(s), then the assumptions list.
