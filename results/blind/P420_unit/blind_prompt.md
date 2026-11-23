# Task: derive hyperparameter scaling rules for one model, from first principles

You are given the complete PyTorch source of one model, the optimizer it is trained with, and the *scaling axes*
(sizes that grow: e.g. width n, depth L). Work only from this message and your own knowledge of the theory
(Tensor Programs / maximal-update parametrisations, depth scaling of residual networks, optimizer update geometry).
You have no repository and no reference table; do not search the web for one. You may write and run small PyTorch
experiments (CPU; `pip install torch --index-url https://download.pytorch.org/whl/cpu`) to check your derivation,
but the answer must be a derivation, not a fit.

## The question

A user tunes O(1) *base constants* on a small model (base init std, base lr, base eps, base weight decay per
parameter) and wants to reuse them at a larger size. For every trainable parameter tensor P and every axis a, give
the exponent of each coefficient, so that

    coefficient(P, at sizes) = base(P) * prod_a (size_a / base_size_a) ^ exponent_a

for these coefficients:

- `init_std`: std of P's entries at initialisation (for a zero- or constant-initialised parameter say `"zero"` or
  `"const"`; it keeps that init);
- `lr`: P's learning rate (per-parameter-group lr of the optimizer described below);
- `eps`: the optimizer's epsilon for P, if the optimizer has one;
- `wd`: P's decoupled weight-decay coefficient, in the convention `P <- P * (1 - lr * wd)` each step
  (`torch.optim.AdamW`'s); answer it for every parameter, including ones the user may choose not to decay;
- each *knob*: the case lists the scalar constants of the source that you may rescale. Give each knob's exponents.

Nothing else may change: the forward pass is exactly the source, no extra multipliers, no other init or optimizer
changes. Momentum/beta coefficients stay fixed. Batch size, sequence length, vocabulary / class count, input
dimension and number of training steps stay fixed unless the case lists them as an axis.

## The target regime (what "correct" means)

As every listed axis grows (jointly, in any order), at initialisation and after any fixed number of steps:

1. **Stability.** Every pre-activation / residual-stream coordinate, every attention logit and every output logit
   stays O(1) (no blow-up), and hidden coordinates stay Theta(1) (no collapse to zero) at init.
2. **Maximal update.** Every trainable tensor learns as fast as stability allows: one optimizer step on P alone
   changes the output of the layer P feeds by as much as it can without violating 1 after training correlates
   things (the feature-learning / mu-P limit, not the kernel / lazy limit). Use the standard worst-case alignment
   assumptions (updates are correlated with the inputs they act on; after training, queries align with keys, etc.).
3. **Depth.** Each of the L residual blocks changes the stream by Theta(1/L) both at init-plus-training and through
   its own parameter updates, with every block's parameters still learning features inside the block as L grows
   (no block becomes linearised / lazy): the total function change per step stays Theta(1).
4. **Epsilon.** eps keeps a fixed ratio to the quantity it is added to (so the optimizer's behaviour is
   size-independent). If that quantity's scale differs between parameters, eps differs.
5. **Weight decay.** Decay stays the size of the update, measured where it matters: one step's decay of P
   (`lr * wd * P`) changes the output of the layer P feeds by the same order as one step's gradient-driven update
   of P does in the trained (aligned) regime, so the balance between decay and learning does not move with size.
   If this criterion is ambiguous or inapplicable for some tensor, say so and state the reading you used.

Where the theory genuinely leaves an exponent open (a degenerate direction, a parameter with exactly zero
gradient, a symmetry that lets two exponents trade off), say so and give the family, with the member you would pick
under "no extra multipliers".

## Answer format

Finish with (a) a short derivation per parameter class, (b) the list of assumptions you relied on, and (c) one
fenced JSON block, exactly this schema (exponents as rational strings such as "-1/2"; "n/a" where a coefficient
does not exist; "zero"/"const" for such inits; the keys of `params` are the torch parameter names listed in the
case, with a block index replaced by `*` where blocks repeat):

```json
{"axes": ["width", "depth"],
 "knobs": {"<knob>": {"width": "0", "depth": "-1"}},
 "params": {"<name>": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {...}, "eps": {...}, "wd": {...}}},
 "open": [{"what": "...", "family": "..."}],
 "assumptions": ["..."]}
```


# The case

## What this case asks (read first: it overrides the generic question where they differ)

This model is written in a *unit-scaled* form. Every weight matrix and embedding table is stored with entries drawn
i.i.d. N(0, 1) at every size, and every norm gain is stored initialised to the constant 1 at every size. All
size-dependence of the forward pass lives in fixed (non-trainable) Python-float multipliers, the **knobs**, one per
weight use, written explicitly in the source as `self.m_<x> * <layer x>(...)`. The optimizer acts on the stored
tensors.

So, compared with the generic question above:

- **`init_std` is fixed by construction, not asked.** Write `"0"` for every parameter along every axis (for the norm
  gains too: they stay initialised to exactly 1 at every size).
- **Asked: each knob's exponent along each axis** (how `m_<x>` must scale with width and depth, relative to its
  base value written in the source), and **for each parameter the `lr`, `eps` and `wd` exponents** along each axis,
  all in the units of the stored tensor (definitions below).
- **Not asked: the O(1) base values.** The base values of the knobs (the module constants `M_*` in the source, valid
  at the base size width = 32, depth = 1) are fixed O(1) numbers: a 1/sqrt(fan-in)-type normalisation at the base
  size times O(1) gain constants that keep each activation unit-scale at initialisation at the base size (they absorb
  the RMS changes of the activation function, the attention average and similar ops at the base size and sequence
  length 16). You do not have to derive or check these numbers; treat them as given constants. Base lr / eps / wd are
  not asked either.

Answer in the generic JSON schema: `knobs` holds every knob below (keys exactly as listed), `params` every parameter
below with `init_std` all `"0"` and your `lr`, `eps`, `wd` exponents.

## Conventions (pinned)

- **Where a knob sits.** The knob of a parameter multiplies that parameter's use in the forward pass and nothing
  else: `m_q * q(x) = (m_q * W_q) x`, `m_wte * wte(idx)` (the selected embedding rows times `m_wte`), and for a norm
  gain `m_ln_1 * ln_1(x) = (m_ln_1 * g) * x / rms(x)`. Gradients flow through the knob to the stored tensor
  (d loss / d W_q contains the factor m_q). Knobs are never trained and never change during training. The knob of
  parameter `<path>.<x>.weight` is `<path>.m_<x>`.
- **Knob exponents** are relative to the written base value: `m_<x>(width, depth) = M_<X> * (width/32)^a * depth^b`;
  report a and b.
- **`lr`** is the AdamW learning rate of the stored tensor's parameter group (the stored tensor, not the product
  knob x weight, is what AdamW updates).
- **`eps`** is AdamW's epsilon for that group, added to sqrt(v_hat) where v is the running mean of the squared
  gradient of the loss with respect to the stored tensor.
- **`wd`** is AdamW's decoupled weight decay on the stored tensor: `P <- P * (1 - lr * wd)` each step (torch's
  convention), answered for every parameter including norm gains and embeddings.
- **Fixed, not knobs:** `ATTN_SCALE = 1/sqrt(HEAD_DIM)` (the attention logit scale), `NORM_EPS`, the residual additions
  `x = x + branch(...)` (they have no multiplier of their own: a residual branch's output scale is set by the knob of
  the branch's last weight, `m_o` or `m_fc2`), the GELU, and everything else in the source not listed as a knob.

## Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor; each group has its own `lr`, `eps` and
`weight_decay`; betas fixed at (0.9, 0.95) for every group and every size; bias correction as in torch; no gradient
clipping, no schedule. Per step, for a stored tensor P with gradient g of the loss with respect to P:

    P <- P * (1 - lr * wd)
    m <- beta1 * m + (1 - beta1) * g
    v <- beta2 * v + (1 - beta2) * g**2
    P <- P - lr * (m / (1 - beta1**t)) / (sqrt(v / (1 - beta2**t)) + eps)

## Axes

- **width** n (base 32; trace sizes 32, 64, 128): the model width. The number of attention heads n / 16 grows with
  it; the head dimension `HEAD_DIM = 16` is fixed. The MLP hidden size is 4n.
- **depth** L (base 1): the number of residual blocks (each block = one attention sub-block and one MLP sub-block).
- Fixed: vocabulary 64, sequence length 16 (= the number of learned positions), batch size, number of steps. The
  training step's shape is batch 2 x 16 positions; the loss is a next-token-style cross-entropy on the logits.

## Knobs

All knobs of the source (each multiplies exactly the parameter on its line; blocks repeat with `*` = block index):

| knob | multiplies |
|---|---|
| `m_wte` | `wte.weight` |
| `m_wpe` | `wpe.weight` |
| `blocks.*.m_ln_1` | `blocks.*.ln_1.weight` |
| `blocks.*.attn.m_q` | `blocks.*.attn.q.weight` |
| `blocks.*.attn.m_k` | `blocks.*.attn.k.weight` |
| `blocks.*.attn.m_v` | `blocks.*.attn.v.weight` |
| `blocks.*.attn.m_o` | `blocks.*.attn.o.weight` |
| `blocks.*.m_ln_2` | `blocks.*.ln_2.weight` |
| `blocks.*.mlp.m_fc1` | `blocks.*.mlp.fc1.weight` |
| `blocks.*.mlp.m_fc2` | `blocks.*.mlp.fc2.weight` |
| `m_ln_f` | `ln_f.weight` |
| `m_head` | `head.weight` |

## Parameters

- `wte.weight`: token embedding table, 64 x n.
- `wpe.weight`: learned absolute position embedding table, 16 x n.
- `blocks.*.ln_1.weight`, `blocks.*.ln_2.weight`: RMSNorm gains, n each (pre-norm before attention / MLP).
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: n x n each (query / key / value
  projections, split into n/16 heads of size 16).
- `blocks.*.attn.o.weight`: n x n, attention output projection (writes into the residual stream).
- `blocks.*.mlp.fc1.weight`: 4n x n, MLP input projection (followed by GELU).
- `blocks.*.mlp.fc2.weight`: n x 4n, MLP output projection (writes into the residual stream).
- `ln_f.weight`: final RMSNorm gain, n.
- `head.weight`: 64 x n, untied output head (logits).

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 16
HEAD_DIM = 16
MLP_RATIO = 4
NORM_EPS = 1e-6
ATTN_SCALE = 1.0 / math.sqrt(HEAD_DIM)

# Base values (at width=32, depth=1) of the fixed forward multipliers; each multiplies one weight use.
M_WTE = 1.0
M_WPE = 1.0
M_LN_1 = 1.0
M_Q = 0.17677669529663687
M_K = 0.17677669529663687
M_V = 0.17677669529663687
M_O = 0.3148161675526152
M_LN_2 = 1.0
M_FC1 = 0.17677669529663687
M_FC2 = 0.1355462476112425
M_LN_F = 1.0
M_HEAD = 0.17677669529663687


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n_heads = width // HEAD_DIM
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.m_q, self.m_k, self.m_v, self.m_o = M_Q, M_K, M_V, M_O

    def forward(self, x):
        B, T, C = x.shape
        q = (self.m_q * self.q(x)).view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
        k = (self.m_k * self.k(x)).view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
        v = (self.m_v * self.v(x)).view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=ATTN_SCALE)
        return self.m_o * self.o(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_RATIO * width, bias=False)
        self.fc2 = nn.Linear(MLP_RATIO * width, width, bias=False)
        self.m_fc1, self.m_fc2 = M_FC1, M_FC2

    def forward(self, x):
        return self.m_fc2 * self.fc2(F.gelu(self.m_fc1 * self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ln_1 = nn.RMSNorm(width, eps=NORM_EPS)
        self.attn = Attention(width)
        self.ln_2 = nn.RMSNorm(width, eps=NORM_EPS)
        self.mlp = MLP(width)
        self.m_ln_1, self.m_ln_2 = M_LN_1, M_LN_2

    def forward(self, x):
        x = x + self.attn(self.m_ln_1 * self.ln_1(x))
        return x + self.mlp(self.m_ln_2 * self.ln_2(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, width)
        self.wpe = nn.Embedding(SEQ, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.ln_f = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, VOCAB, bias=False)
        self.m_wte, self.m_wpe, self.m_ln_f, self.m_head = M_WTE, M_WPE, M_LN_F, M_HEAD
        for name, p in self.named_parameters():
            if name.endswith("ln_1.weight") or name.endswith("ln_2.weight") or name == "ln_f.weight":
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=1.0)

    def forward(self, idx):
        pos = torch.arange(0, idx.shape[1], device=idx.device)
        x = self.m_wte * self.wte(idx) + self.m_wpe * self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        return self.m_head * self.head(self.m_ln_f * self.ln_f(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    for width, depth in ((32, 1), (64, 2)):
        model = Model(width=width, depth=depth)
        idx = torch.randint(0, VOCAB, (2, SEQ))
        logits = model(idx)
        F.cross_entropy(logits.reshape(-1, VOCAB), idx.reshape(-1)).backward()
        print(width, depth, tuple(logits.shape), float(logits.detach().std()),
              sum(p.numel() for p in model.parameters()))
```
