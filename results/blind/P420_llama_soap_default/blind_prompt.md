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

# Model: Llama-style decoder-only language model

Pre-RMSNorm blocks (with gains) around causal multi-head attention with rotary position embeddings and a SwiGLU MLP, bias-free linears, untied token embedding and output head, final RMSNorm before the head. The source follows below this description.

## Optimizer

SOAP: Adam run in the eigenbases of two Kronecker factors of the gradient's second moment. Per parameter group the
hyperparameters are **lr**, **eps** and **wd** (decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99),
and the eigenbases are refreshed every 10 steps (fixed). Weight decay is decoupled and applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...; all states start at zero.

For a matrix parameter with gradient G (torch storage layout: rows x cols):

    L <- beta2 L + (1 - beta2) G G^T                  (rows x rows)
    R <- beta2 R + (1 - beta2) G^T G                  (cols x cols)
    m <- beta1 m + (1 - beta1) G
    if (t - 1) % 10 == 0:
        Q_L <- eigenvectors of (L + eps I)
        Q_R <- eigenvectors of (R + eps I)
    G' = Q_L^T G Q_R
    v <- beta2 v + (1 - beta2) G' * G'                (entrywise; v stays in the rotated coordinates)
    m' = Q_L^T (m / (1 - beta1^t)) Q_R
    U = Q_L [ m' / (sqrt(v / (1 - beta2^t)) + eps) ] Q_R^T     (entrywise division)

For a vector parameter (the RMSNorm gains) the update is Adam's: `m <- beta1 m + (1 - beta1) g`,
`v <- beta2 v + (1 - beta2) g^2`, `U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)`.

**Given premises on the gradient (facts of this task, not something to derive).** For every matrix parameter
with fans f_in and f_out:

- Rank: each step's gradient is a sum of one outer-product term per token use, so its rank is
  r = min(tokens per step, f_in, f_out), with tokens per step the fixed 64 of the step shape below (for the embedding
  table the distinct ids read in the step also cap it). Its inputs and backward signals span those r directions.
- Flat spectrum: the gradient's r nonzero singular values are comparable (its Frobenius norm is spread evenly over
  them); eps is to be sized against such a typical singular value.
- Diagonal in the eigenbases: within the second moment's memory (about 1 / (1 - beta2) steps) and the 10-step
  refresh window, the gradient stays diagonal in the eigenbases Q_L, Q_R to within eps (signal-dominated: the rotated
  gradient has no off-diagonal noise above eps), so in the rotated basis the update acts on the gradient's own
  singular directions.
- Numerics: eps stays above the roundoff the eigendecomposition leaves off that diagonal, and a repeated eigenvalue's
  arbitrary eigenbasis (the statistics' null space) changes no scaling.

## Axes

- **width** n: the model width (residual stream size). The number of attention heads stays fixed at 4, so the head
  dimension is n / 4 and grows with n. The MLP hidden size is floor(8 n / 3). Base width 32.
- **depth** L: the number of transformer blocks. Base depth 1.

Fixed along both axes: vocabulary 64, sequence length 16, batch size 4. The training step is one batch of shape
4 sequences x 16 positions (64 tokens per step, next-token cross-entropy averaged over them); this shape does not
change with either axis. RoPE base 10000, RMSNorm eps 1e-6 and the attention scale 1 / sqrt(head_dim) are as in the
source.

## Knobs

None. Every scalar constant of the source (`ATTN_RESIDUAL`, `MLP_RESIDUAL`, `attn_scale`, `NORM_EPS`, `ROPE_BASE`)
keeps exactly the value the source computes at every size. `INIT_STD` is only the base init std: each parameter's
init std, lr, eps (where it exists) and weight decay may scale.

## Parameters

Blocks repeat as `blocks.*`. Shapes are torch storage shapes.

- `tok_emb.weight`: token embedding table, 64 x n (vocab x width), normal init.
- `blocks.*.attn_norm.weight`: RMSNorm gain before attention, length n, init 1.
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: query / key / value projections,
  n x n each (4 heads of size n / 4), normal init.
- `blocks.*.attn.o.weight`: attention output projection, n x n, normal init.
- `blocks.*.mlp_norm.weight`: RMSNorm gain before the MLP, length n, init 1.
- `blocks.*.mlp.gate.weight`, `blocks.*.mlp.up.weight`: SwiGLU gate and up projections, floor(8n/3) x n, normal init.
- `blocks.*.mlp.down.weight`: SwiGLU down projection, n x floor(8n/3), normal init.
- `final_norm.weight`: final RMSNorm gain, length n, init 1.
- `lm_head.weight`: untied output head, 64 x n (vocab x width), normal init.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 16
BATCH = 4
N_HEADS = 4
MLP_RATIO = 8 / 3
ROPE_BASE = 10000.0
NORM_EPS = 1e-6
INIT_STD = 0.02
ATTN_RESIDUAL = 1.0
MLP_RESIDUAL = 1.0


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = N_HEADS
        self.head_dim = width // N_HEADS
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x):
        batch, seq, width = x.shape
        positions = torch.arange(seq, device=x.device, dtype=x.dtype)
        angles = torch.outer(positions, self.inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        q = self.q(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
        return self.o(y.transpose(1, 2).contiguous().view(batch, seq, width))


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = int(MLP_RATIO * width)
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.attn = Attention(width)
        self.mlp_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mlp = SwiGLU(width)
        self.attn_residual = ATTN_RESIDUAL
        self.mlp_residual = MLP_RESIDUAL

    def forward(self, x):
        x = x + self.attn_residual * self.attn(self.attn_norm(x))
        return x + self.mlp_residual * self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.final_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.lm_head = nn.Linear(width, VOCAB, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    idx = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.roll(-1, dims=1).reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item())
    for name, p in model.named_parameters():
        print(name, tuple(p.shape))
```
