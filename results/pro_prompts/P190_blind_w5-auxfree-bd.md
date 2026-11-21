# Derive the hyperparameter scaling rules for this mixture-of-experts language model

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a small Llama-style mixture-of-experts language model (pre-norm, GQA attention with RoPE, SwiGLU experts) with sigmoid routing and DeepSeek-V3's auxiliary-loss-free balancing bias. Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `MoELM(width=n, depth=1, experts=E, k=2, router="sigmoid", balance=True)`, defaults otherwise: `granularity=1`, `normalize=True`, `scale=1.0`, `shared=False`, `balance=False`, `vocab=256`, `head_dim=16`. So every MoE has N = E routed SwiGLU experts of hidden width n, sigmoid router scores s, the top 2 experts selected by s + b (b = the `balance` buffer) and their two scores s (without b) renormalised to sum to 1; no shared expert. Reference point: n = 64, E = 4.
- **Width n.** Grows: the model width; the query heads n/16 and the key/value heads n/64 (heads / 4); every expert's hidden width n; the
  router's input n. Fixed: head_dim 16, the vocabulary 256, k = 2 active per token.
- **Experts E.** The number of routed experts N = E grows with k = 2 fixed, so each expert sees a fraction 2/E of the
  tokens; every expert's hidden width stays n.
- **Depth.** Fixed at 1 block (two residual branches: attention, MoE); not a scaling axis.
- **Balancing bias.** `balance` (one entry per expert, 0 at init) is a buffer, not a parameter: it gets no
  gradient and enters only the top-k selection. After every optimizer step it is updated outside autograd by
  b_e ← b_e + γ · sign(k · 32B / N − load_e), with load_e the number of the step's 32·B tokens that selected expert e
  and γ = 10⁻³ a fixed constant. There is no auxiliary loss. γ is not in the table.
- **Batch B.** The number of sequences in a training step, each of 32 tokens (a step sees 32·B tokens).
  Reference point: B = 8.
- **Training duration D.** The total number of training tokens; the run takes S = D / (32·B) steps. Reference point:
  D = 2^20 tokens (4096 steps at B = 8).
- **Gradient-noise convention (use exactly this).** For any parameter entry, one sequence's gradient is the mean
  gradient A plus noise of standard deviation σ. σ (the per-sequence noise) is fixed: it does not change with B or D.
  A step's minibatch gradient has noise σ/√B. The mean gradient scales as A ∝ σ·D^(-1/2), and the total distance each
  parameter moves over the run is held fixed (order one in B and D). At the reference point a step's gradient noise
  dominates its mean (A ≪ σ/√B): the noise-dominated regime. Along n and E the init / feature-learning analysis is the
  usual one; this convention is about B and D.
- **Limit.** n, E, B, D → ∞, independently or together. Depth, k, sequence length, vocabulary and the data distribution are
  fixed.
- **Routing.** A token's routed output is the sum over its k selected experts of (its weight × that expert's SwiGLU
  output). The source evaluates every expert densely, but only the selected ones enter a token's output, so each routed
  expert's weights get gradient only from the tokens routed to it: on average a fraction 2/E of a step's 32·B
  tokens. The top-k selection passes no gradient.
- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A training step sees a batch of B sequences of 32 tokens.

## The optimizers
**Table 1 (report this first).** **AdamW** on every parameter: β1 = 0.9, β2 = 0.95 at the reference point, bias correction, and ε added to √v̂, outside the square root: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. β1 and β2 are slow memories: each moving average is set to span a fixed fraction of the run, so its length in steps is proportional to the number of steps S. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n, E, B and D as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂);
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

**Batch and duration.** For every parameter give the exponents of B and D as well as those of n and E:
of η, ε, λ, 1 − β1 and 1 − β2 (or 1 − β of a momentum; say "fixed" where it does not scale), as exact rationals. Init
std and multipliers do not depend on B or D. Where a coefficient's B or D scaling cannot be fixed under this
convention, say "undetermined" and why.

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n, E, B and D, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""A Llama-style mixture-of-experts language model: pre-norm blocks of causal GQA attention (RoPE) and a top-k routed
MoE of SwiGLU experts (optionally plus a shared expert), a token embedding, a final RMSNorm and an untied head.

Every routed expert is evaluated densely for clarity; only the k selected experts of a token contribute to its output,
so an expert's parameters get gradient only from the tokens routed to it."""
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
    """Causal GQA attention (kv heads = heads / 4) with RoPE."""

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
        q = rotary(self.wq(z).view(batch, seq, self.heads, self.head_dim))
        k = rotary(self.wk(z).view(batch, seq, self.kv_heads, self.head_dim))
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


def route(scores, values, k, normalize, scale, bias=None):
    """Per token, the k experts with the largest scores (+ bias, which changes the selection only and gets no
    gradient); weights = their scores (divided by the selected scores' sum if ``normalize``) times ``scale``; the
    weighted sum of the selected experts' outputs. scores (B, T, N), values (B, T, N, d) -> (B, T, d)."""
    ranking = scores if bias is None else scores + bias.detach()
    index = ranking.detach().topk(k, dim=-1).indices                          # (B, T, k)
    weights = scores.gather(-1, index)
    if normalize:
        weights = weights / weights.sum(-1, keepdim=True)
    chosen = values.gather(2, index.unsqueeze(-1).expand(*index.shape, values.shape[-1]))      # (B, T, k, d)
    return (weights.unsqueeze(-1) * chosen).sum(2) * scale


class MoE(nn.Module):
    """``experts * granularity`` routed SwiGLU experts of hidden width ``width / granularity``, ``k * granularity``
    active per token; ``router``: "softmax" (over the experts) or "sigmoid" scores; ``shared``: one dense SwiGLU expert
    of hidden width ``width`` every token passes through; ``balance``: a non-gradient per-expert selection bias."""

    def __init__(self, width: int, experts: int, k: int, granularity: int, router: str, normalize: bool,
                 scale: float, shared: bool, balance: bool):
        super().__init__()
        n_experts, hidden = experts * granularity, width // granularity
        self.k, self.softmax, self.normalize, self.scale = k * granularity, router == "softmax", normalize, scale
        self.router = nn.Linear(width, n_experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(n_experts, hidden, width) / width ** 0.5)
        self.w_up = nn.Parameter(torch.randn(n_experts, hidden, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(n_experts, width, hidden) / hidden ** 0.5)
        self.register_buffer("balance", torch.zeros(n_experts) if balance else None)
        self.shared = shared
        if shared:
            self.shared_gate = nn.Linear(width, width, bias=False)
            self.shared_up = nn.Linear(width, width, bias=False)
            self.shared_down = nn.Linear(width, width, bias=False)

    def forward(self, x):
        logits = self.router(x)
        scores = logits.softmax(-1) if self.softmax else torch.sigmoid(logits)
        # every expert's SwiGLU output: hidden[b, t, e] = silu(w_gate[e] x) * (w_up[e] x), values[b, t, e] = w_down[e] h
        hidden = F.silu(torch.einsum("bti,eoi->bteo", x, self.w_gate)) * torch.einsum("bti,eoi->bteo", x, self.w_up)
        values = torch.einsum("btei,eoi->bteo", hidden, self.w_down)
        out = route(scores, values, self.k, self.normalize, self.scale, self.balance)
        if self.shared:
            out = out + self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
        return out


class Block(nn.Module):
    def __init__(self, width: int, head_dim: int, moe: dict):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width)
        self.attn = Attention(width, head_dim)
        self.moe_norm = nn.RMSNorm(width)
        self.moe = MoE(width, **moe)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.moe(self.moe_norm(x))


class MoELM(nn.Module):
    def __init__(self, width: int, depth: int, experts: int, k: int = 2, granularity: int = 1,
                 router: str = "softmax", normalize: bool = True, scale: float = 1.0, shared: bool = False,
                 balance: bool = False, vocab: int = 256, head_dim: int = 16):
        super().__init__()
        moe = dict(experts=experts, k=k, granularity=granularity, router=router, normalize=normalize, scale=scale,
                   shared=shared, balance=balance)
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width, head_dim, moe) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
```

End with the table(s), then the assumptions list.
