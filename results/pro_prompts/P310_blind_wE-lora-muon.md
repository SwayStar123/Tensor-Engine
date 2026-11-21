# Derive the hyperparameter scaling rules for this LoRA-adapted language model

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a small nanoGPT-style language model (pre-LayerNorm, causal attention, GELU MLP) with LoRA adapters on a frozen pretrained base. Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `lora_gpt(width=n, rank=r, n_layer=L)`, defaults otherwise:
  `vocab=256`, `block_size=32`, `head_dim=16`. Reference point: n = 64, L = 1, r = 8.
- **Width n.** Grows: the model width; the heads n/16; the attention projection 3n and the MLP hidden width 4n; every
  adapter's `A` (r × d_in) and `B` (d_out × r) through d_in, d_out ∈ {n, 3n, 4n}. Fixed: head_dim 16,
  the vocabulary 256, the 32 positions.
- **Rank r.** Grows: every adapter's rank, `A` (r × d_in) and `B` (d_out × r). The adapters' α/r factor stays 1.
- **Depth L.** The number of blocks; each block has two residual branches (attention, MLP), so the network has 2L
  residual branches.
- **Limit.** n, L and r → ∞, independently or together (within r below n and below the 256 tokens per step).
  Batch size, sequence length, number of steps, vocabulary and the data are fixed.
- **Base.** Every base weight (`wte`, `wpe`, every LayerNorm weight and bias, every `*.base.weight` and
  `*.base.bias`, `lm_head`) was pretrained from scratch, with AdamW (β1 = 0.9, β2 = 0.95, bias correction, ε added to √v̂ and decoupled weight decay) at the same n, L and r. For pretraining scales take the source model with all parameters trainable. Then freeze the base and initialise the adapters for fine-tuning as in the source. So each base weight is its init plus its accumulated pretraining updates, at the scales such a run gives.
  Fine-tuning trains only the adapters' `A` and `B`.
- **Training.** Fine-tuning by next-token language modelling: the cross-entropy of `model(idx)` against the next
  token. A training step sees a batch of 8 sequences of 32 tokens.

## The optimizers
**Table 1 (report this first).** **Muon** on each trainable adapter matrix `A.weight` and `B.weight`, whose two fans grow across n and r. Nesterov momentum with β = 0.95: M ← β·M + G, N = G + β·M; then N is normalised as N / (‖N‖_F + ε) and orthogonalised by a fixed number of Newton–Schulz (quintic) iterations, O ≈ polar(N) (unit singular values); U = 0.2·√max(fan_out, fan_in)·O using each adapter matrix's own shape. The base is frozen. Each adapter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n, L and r as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Muon's ε in the Frobenius normalisation;
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.
The frozen base weights are used exactly as stored (a checkpoint: no multiplier on them, no learning rate): give table rows only for the adapters' `A` and `B` (a multiplier on an adapter's output goes on its `B` or `A` as μ).

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n, L and r, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""LoRA adapters (Hu et al. 2021) on a small nanoGPT-style model (pre-LayerNorm, multi-head causal attention, GELU MLP,
learned positions, untied head). Every block's c_attn, c_proj, c_fc and c_out is wrapped: y = base(x) + B(A(x)), with
A: d_in -> r and B: r -> d_out, A Kaiming-uniform and B zero, so the adapted model starts as the base model. The usual
alpha / r factor is 1 here (alpha = r). Every base weight is frozen; only the A and B matrices train."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("c_attn", "c_proj", "c_fc", "c_out")


class Block(nn.Module):
    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.n_head = width // head_dim
        self.ln_1 = nn.LayerNorm(width)
        self.c_attn = nn.Linear(width, 3 * width)
        self.c_proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_out = nn.Linear(4 * width, width)
        self.width, self.head_dim = width, head_dim

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(self.width, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.c_proj(y)
        return x + self.c_out(F.gelu(self.c_fc(self.ln_2(x))))


class GPT(nn.Module):
    def __init__(self, width: int, n_layer: int, vocab: int, block_size: int, head_dim: int):
        super().__init__()
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(block_size, width)
        self.h = nn.ModuleList([Block(width, head_dim) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        pos = torch.arange(0, idx.shape[1], device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x))


def add_lora(model: nn.Module, rank: int) -> nn.Module:
    """Wrap every nn.Linear named in TARGETS in a LoRALinear; freeze everything but the adapters."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in TARGETS and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank))
    for name, p in model.named_parameters():
        p.requires_grad_(".A." in name or ".B." in name)
    return model


def lora_gpt(width: int, rank: int = 8, n_layer: int = 1, vocab: int = 256, block_size: int = 32,
             head_dim: int = 16) -> nn.Module:
    return add_lora(GPT(width, n_layer, vocab, block_size, head_dim), rank)
```

End with the table(s), then the assumptions list.
