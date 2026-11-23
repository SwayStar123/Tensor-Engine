# Task: try to falsify a claimed set of hyperparameter-scaling exponents by measurement

A derivation claims the scaling exponents listed at the end for the model below (the question it answered, the
model source, the optimizer and the axes are given). Nobody has measured them. Your job is adversarial: find cells
where the claim is WRONG under the stated target regime. You have no repository and no reference table; do not
search the web for one. Judge on evidence only; a claim surviving your tests is a fine outcome, and so is a
falsified one.

1. Read the claims and pick the cells most likely to be wrong (at least ten, covering every parameter class and
   every axis; include any exponent that looks unusual, and at least one init, lr, eps and wd cell where they exist).
   Derive each picked exponent yourself first.
2. MEASURE each picked cell with small PyTorch experiments on the given source (CPU;
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`), with the claimed scalings applied to the
   whole model: at least three sizes along the axis, several seeds, fitted log-log slope with its standard error.
   Typical measurements: coordinate scales of activations / logits at init; the change of a layer's output and of
   the logits caused by one optimizer step on one parameter alone (it should be size-independent under a correct
   lr; Theta(1/L) per block along depth); the ratio of eps to the quantity it is added to at init AND after a few
   training steps; the decay's effect against the update's effect; training a few steps and checking nothing blows
   up or freezes as size grows. State before each run what slope the claim predicts and what slope the nearest
   plausible alternatives predict. Keep sizes small enough to finish (a few minutes of CPU per cell at most);
   report every slope honestly, including pre-asymptotic or inconclusive ones. Inconclusive is never support.
3. Verdict per picked cell: `HOLDS` (measurement separates the claim from the alternatives and agrees),
   `FALSIFIED` (give the exponent the evidence supports), `INCONCLUSIVE`, or `CONVENTION` (the claim is one
   defensible reading of the regime and another reading gives a different exponent: name both).

## Answer format

Per-cell reasoning with the measurement table, then one fenced JSON block:

```json
{"cells": [{"id": "<cell id>", "claimed": "<exponent>", "verdict": "HOLDS|FALSIFIED|INCONCLUSIVE|CONVENTION",
            "supported": "<exponent the evidence supports>", "measured": "<slope +- se>", "confidence":
            "high|medium|low", "why": "<two sentences>"}]}
```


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



# The case

# Model: Llama-style decoder-only language model

Pre-RMSNorm blocks (with gains) around causal multi-head attention with rotary position embeddings and a SwiGLU MLP, bias-free linears, untied token embedding and output head, final RMSNorm before the head. The source follows below this description.

## Optimizer

Lion: the sign of an interpolated momentum. Per parameter group the hyperparameters are **lr** and **wd**
(decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99). There is no eps. Weight decay is decoupled and applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...;
m starts at zero. For every parameter (matrix or vector), with gradient G:

    U = sign(beta1 m + (1 - beta1) G)                  (entrywise sign)
    m <- beta2 m + (1 - beta2) G

(no bias correction). Answer "n/a" for eps.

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

# Claimed exponents

The claimed exponents, one row per (parameter, coefficient, axis). `const` means the parameter keeps its constant init (ones) at every size.

Lion has no eps, so no eps rows are listed.

| id | parameter | coefficient | axis | exponent |
|---|---|---|---|---|
| tok_emb.weight:init_std:width | tok_emb.weight | init_std | width | 0 |
| tok_emb.weight:init_std:depth | tok_emb.weight | init_std | depth | 0 |
| tok_emb.weight:lr:width | tok_emb.weight | lr | width | 0 |
| tok_emb.weight:lr:depth | tok_emb.weight | lr | depth | 0 |
| tok_emb.weight:wd:width | tok_emb.weight | wd | width | 0 |
| tok_emb.weight:wd:depth | tok_emb.weight | wd | depth | 0 |
| blocks.*.attn_norm.weight:init_std:width | blocks.*.attn_norm.weight | init_std | width | const |
| blocks.*.attn_norm.weight:init_std:depth | blocks.*.attn_norm.weight | init_std | depth | const |
| blocks.*.attn_norm.weight:lr:width | blocks.*.attn_norm.weight | lr | width | 0 |
| blocks.*.attn_norm.weight:lr:depth | blocks.*.attn_norm.weight | lr | depth | 0 |
| blocks.*.attn_norm.weight:wd:width | blocks.*.attn_norm.weight | wd | width | 0 |
| blocks.*.attn_norm.weight:wd:depth | blocks.*.attn_norm.weight | wd | depth | 0 |
| blocks.*.attn.q.weight:init_std:width | blocks.*.attn.q.weight | init_std | width | -3/4 |
| blocks.*.attn.q.weight:init_std:depth | blocks.*.attn.q.weight | init_std | depth | 0 |
| blocks.*.attn.q.weight:lr:width | blocks.*.attn.q.weight | lr | width | -5/4 |
| blocks.*.attn.q.weight:lr:depth | blocks.*.attn.q.weight | lr | depth | 0 |
| blocks.*.attn.q.weight:wd:width | blocks.*.attn.q.weight | wd | width | 5/4 |
| blocks.*.attn.q.weight:wd:depth | blocks.*.attn.q.weight | wd | depth | 0 |
| blocks.*.attn.k.weight:init_std:width | blocks.*.attn.k.weight | init_std | width | -3/4 |
| blocks.*.attn.k.weight:init_std:depth | blocks.*.attn.k.weight | init_std | depth | 0 |
| blocks.*.attn.k.weight:lr:width | blocks.*.attn.k.weight | lr | width | -5/4 |
| blocks.*.attn.k.weight:lr:depth | blocks.*.attn.k.weight | lr | depth | 0 |
| blocks.*.attn.k.weight:wd:width | blocks.*.attn.k.weight | wd | width | 5/4 |
| blocks.*.attn.k.weight:wd:depth | blocks.*.attn.k.weight | wd | depth | 0 |
| blocks.*.attn.v.weight:init_std:width | blocks.*.attn.v.weight | init_std | width | -1/2 |
| blocks.*.attn.v.weight:init_std:depth | blocks.*.attn.v.weight | init_std | depth | 0 |
| blocks.*.attn.v.weight:lr:width | blocks.*.attn.v.weight | lr | width | -1 |
| blocks.*.attn.v.weight:lr:depth | blocks.*.attn.v.weight | lr | depth | 0 |
| blocks.*.attn.v.weight:wd:width | blocks.*.attn.v.weight | wd | width | 1 |
| blocks.*.attn.v.weight:wd:depth | blocks.*.attn.v.weight | wd | depth | 0 |
| blocks.*.attn.o.weight:init_std:width | blocks.*.attn.o.weight | init_std | width | -1/2 |
| blocks.*.attn.o.weight:init_std:depth | blocks.*.attn.o.weight | init_std | depth | -1 |
| blocks.*.attn.o.weight:lr:width | blocks.*.attn.o.weight | lr | width | -1 |
| blocks.*.attn.o.weight:lr:depth | blocks.*.attn.o.weight | lr | depth | -1 |
| blocks.*.attn.o.weight:wd:width | blocks.*.attn.o.weight | wd | width | 1 |
| blocks.*.attn.o.weight:wd:depth | blocks.*.attn.o.weight | wd | depth | 1 |
| blocks.*.mlp_norm.weight:init_std:width | blocks.*.mlp_norm.weight | init_std | width | const |
| blocks.*.mlp_norm.weight:init_std:depth | blocks.*.mlp_norm.weight | init_std | depth | const |
| blocks.*.mlp_norm.weight:lr:width | blocks.*.mlp_norm.weight | lr | width | 0 |
| blocks.*.mlp_norm.weight:lr:depth | blocks.*.mlp_norm.weight | lr | depth | 0 |
| blocks.*.mlp_norm.weight:wd:width | blocks.*.mlp_norm.weight | wd | width | 0 |
| blocks.*.mlp_norm.weight:wd:depth | blocks.*.mlp_norm.weight | wd | depth | 0 |
| blocks.*.mlp.gate.weight:init_std:width | blocks.*.mlp.gate.weight | init_std | width | -1/2 |
| blocks.*.mlp.gate.weight:init_std:depth | blocks.*.mlp.gate.weight | init_std | depth | 0 |
| blocks.*.mlp.gate.weight:lr:width | blocks.*.mlp.gate.weight | lr | width | -1 |
| blocks.*.mlp.gate.weight:lr:depth | blocks.*.mlp.gate.weight | lr | depth | 0 |
| blocks.*.mlp.gate.weight:wd:width | blocks.*.mlp.gate.weight | wd | width | 1 |
| blocks.*.mlp.gate.weight:wd:depth | blocks.*.mlp.gate.weight | wd | depth | 0 |
| blocks.*.mlp.up.weight:init_std:width | blocks.*.mlp.up.weight | init_std | width | -1/2 |
| blocks.*.mlp.up.weight:init_std:depth | blocks.*.mlp.up.weight | init_std | depth | 0 |
| blocks.*.mlp.up.weight:lr:width | blocks.*.mlp.up.weight | lr | width | -1 |
| blocks.*.mlp.up.weight:lr:depth | blocks.*.mlp.up.weight | lr | depth | 0 |
| blocks.*.mlp.up.weight:wd:width | blocks.*.mlp.up.weight | wd | width | 1 |
| blocks.*.mlp.up.weight:wd:depth | blocks.*.mlp.up.weight | wd | depth | 0 |
| blocks.*.mlp.down.weight:init_std:width | blocks.*.mlp.down.weight | init_std | width | -1/2 |
| blocks.*.mlp.down.weight:init_std:depth | blocks.*.mlp.down.weight | init_std | depth | -1 |
| blocks.*.mlp.down.weight:lr:width | blocks.*.mlp.down.weight | lr | width | -1 |
| blocks.*.mlp.down.weight:lr:depth | blocks.*.mlp.down.weight | lr | depth | -1 |
| blocks.*.mlp.down.weight:wd:width | blocks.*.mlp.down.weight | wd | width | 1 |
| blocks.*.mlp.down.weight:wd:depth | blocks.*.mlp.down.weight | wd | depth | 1 |
| final_norm.weight:init_std:width | final_norm.weight | init_std | width | const |
| final_norm.weight:init_std:depth | final_norm.weight | init_std | depth | const |
| final_norm.weight:lr:width | final_norm.weight | lr | width | 0 |
| final_norm.weight:lr:depth | final_norm.weight | lr | depth | 0 |
| final_norm.weight:wd:width | final_norm.weight | wd | width | 0 |
| final_norm.weight:wd:depth | final_norm.weight | wd | depth | 0 |
| lm_head.weight:init_std:width | lm_head.weight | init_std | width | -1 |
| lm_head.weight:init_std:depth | lm_head.weight | init_std | depth | 0 |
| lm_head.weight:lr:width | lm_head.weight | lr | width | -1 |
| lm_head.weight:lr:depth | lm_head.weight | lr | depth | 0 |
| lm_head.weight:wd:width | lm_head.weight | wd | width | 1 |
| lm_head.weight:wd:depth | lm_head.weight | wd | depth | 0 |
