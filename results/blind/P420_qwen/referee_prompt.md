# Task: referee disputed hyperparameter-scaling exponents for one model

Two independent derivations (A and B) of the scaling rules for the model below disagree on some cells. You are the
referee. You get the question both were asked, the model source, the optimizer, the axes, and the disputed cells
with both claimed exponents. You do not know who produced A or B and must not guess: judge each cell on its
merits. You have no repository and no reference table; do not search the web for one.

For every disputed cell:

1. Derive the exponent yourself from first principles under the stated target regime.
2. Where feasible, MEASURE it with a small PyTorch experiment on the given source (CPU;
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`): at least three sizes along the axis,
   several seeds, a fitted log-log slope with its standard error. Typical measurements: coordinate scale of an
   activation at init (init cells); the change of a layer's output, or of the logits, caused by one optimizer
   step on that parameter alone, per unit lr (lr cells); the size of the quantity eps is added to (eps cells);
   the decay's effect against the update's effect (wd cells); after-training alignment where a cell hinges on it
   (train a few steps first). Say what each claim predicts for the measured slope BEFORE you look at the result,
   keep sizes small enough to finish (a few minutes of CPU per cell at most), and report slopes honestly,
   including ones that match neither claim or are pre-asymptotic. A measurement that cannot separate the claims
   is "inconclusive", never support.
3. Give a verdict:
   - `A` or `B`: that claim is right and the other is wrong under the stated regime;
   - `NEITHER`: both wrong; give the right exponent;
   - `EQUIVALENT`: the claims describe the same function-space behaviour (they differ by an exact symmetry of the
     model, e.g. a rescaling that cancels through a normalisation, or by a trade between cells that are both
     listed): name the symmetry and check that each side's linked cells are consistent with it;
   - `CONVENTION`: each is right under a different defensible reading of the stated regime or of the case text;
     name the two readings and say which the text supports better, if either;
   - `OPEN`: you cannot decide; say what would decide it.
   Cells listed as a linked group must be judged together (a group can be EQUIVALENT as a whole).

The disputed cells may include cells where one side declared the exponent undetermined, not applicable, or the
parameter untrained; then judge whether that declaration is right.

## Answer format

Finish with per-cell reasoning (derivation, measurement table, verdict) and then one fenced JSON block:

```json
{"cells": [{"id": "<cell id>", "verdict": "A|B|NEITHER|EQUIVALENT|CONVENTION|OPEN", "correct": "<exponent or n/a>",
            "confidence": "high|medium|low", "measured": "<slope +- se, or none>", "why": "<two sentences>"}]}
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

## Case: Qwen3-style decoder-only language model (grouped-query attention with per-head QK-norm)

A pre-norm decoder-only transformer: token embedding, `depth` residual blocks, final RMSNorm, untied linear output
head (the head does not share the embedding's weights). Each block is
`x = x + attn(attn_norm(x))`, then `x = x + mlp(mlp_norm(x))`, plain residual sums with no multiplier. No biases.

Attention: grouped-query attention. There are `width / HEAD_DIM` query heads and `width / (HEAD_DIM * GROUP)` key/value
heads; each key/value head is shared (by `repeat_interleave`) by a group of `GROUP = 2` consecutive query heads.
Queries and keys are each passed, per head and per position, through an RMSNorm over the head dimension with its own
learned gain of length `HEAD_DIM` (`q_norm`, `k_norm`; one gain vector shared by all heads of the layer), then RoPE
is applied, then causal softmax attention with score scale `1/sqrt(HEAD_DIM)`. Values are not normalised. The MLP is
SwiGLU with hidden size `3 * width`. All RMSNorms use eps = 1e-6 (fixed). The source's `__init__` sets the base init:
every Linear and Embedding weight normal(0, 0.02), every RMSNorm gain ones.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each group having its own `lr`, `eps` and
`weight_decay`; betas fixed at (0.9, 0.95). Per parameter P with gradient g, at step t:

    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g**2
    P = P * (1 - lr * wd)
    P = P - lr * (m / (1 - beta1**t)) / (sqrt(v / (1 - beta2**t)) + eps)

Loss: mean cross-entropy of the next-token logits over all batch x positions.

### Axes

- **width** n (base 32): the model width. The head dimension `HEAD_DIM = 8` is fixed, so the number of query heads
  (n / 8) grows with width, and the number of key/value heads (n / 16) grows proportionally (the group size
  `GROUP = 2` is fixed). The MLP hidden size is 3n. The QK-norm gains keep length 8.
- **depth** L (base 1): the number of residual blocks; every block is identical in shape.

Fixed: vocabulary 64, sequence length 16, batch size 2 (one training step reads a batch of 2 sequences x 16 positions
of token ids), number of training steps, head dimension, group size, RoPE base, norm eps.

### Knobs

None. The source has no rescalable multiplier: the residual sums, the attention score scale `1/sqrt(HEAD_DIM)` (a
constant here, since the head dimension is fixed), the RoPE tables and the norm eps all stay exactly as written. Only
the per-parameter init std, lr, eps and weight decay are to be given.

### Parameters

- `embed.weight`: token embedding, 64 rows (vocabulary) x n columns.
- `blocks.*.attn_norm.weight`: RMSNorm gain before attention, length n.
- `blocks.*.attn.q.weight`: query projection, (n/8 heads x 8) = n outputs x n inputs.
- `blocks.*.attn.k.weight`: key projection, (n/16 heads x 8) = n/2 outputs x n inputs.
- `blocks.*.attn.v.weight`: value projection, (n/16 heads x 8) = n/2 outputs x n inputs.
- `blocks.*.attn.q_norm.weight`: query QK-norm gain over the head dimension, length 8 (shared by all query heads).
- `blocks.*.attn.k_norm.weight`: key QK-norm gain over the head dimension, length 8 (shared by all key heads).
- `blocks.*.attn.o.weight`: attention output projection, n outputs x n inputs.
- `blocks.*.mlp_norm.weight`: RMSNorm gain before the MLP, length n.
- `blocks.*.mlp.gate.weight`: SwiGLU gate projection, 3n outputs x n inputs.
- `blocks.*.mlp.up.weight`: SwiGLU up projection, 3n outputs x n inputs.
- `blocks.*.mlp.down.weight`: SwiGLU down projection, n outputs x 3n inputs.
- `norm.weight`: final RMSNorm gain, length n.
- `head.weight`: untied output head, 64 outputs (vocabulary) x n inputs.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 16
HEAD_DIM = 8
GROUP = 2
ROPE_THETA = 10000.0
NORM_EPS = 1e-6
INIT_STD = 0.02


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n_heads = width // HEAD_DIM
        self.n_kv_heads = self.n_heads // GROUP
        self.q = nn.Linear(width, self.n_heads * HEAD_DIM, bias=False)
        self.k = nn.Linear(width, self.n_kv_heads * HEAD_DIM, bias=False)
        self.v = nn.Linear(width, self.n_kv_heads * HEAD_DIM, bias=False)
        self.o = nn.Linear(self.n_heads * HEAD_DIM, width, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        inv = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
        angles = torch.outer(torch.arange(SEQ).float(), inv)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def rope(self, x):
        return x * self.cos + rotate_half(x) * self.sin

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_norm(self.q(x).view(B, T, self.n_heads, HEAD_DIM)).transpose(1, 2)
        k = self.k_norm(self.k(x).view(B, T, self.n_kv_heads, HEAD_DIM)).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_heads, HEAD_DIM).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        k = k.repeat_interleave(GROUP, dim=1)
        v = v.repeat_interleave(GROUP, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(HEAD_DIM))
        return self.o(y.transpose(1, 2).reshape(B, T, self.n_heads * HEAD_DIM))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 3 * width, bias=False)
        self.up = nn.Linear(width, 3 * width, bias=False)
        self.down = nn.Linear(3 * width, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.attn = Attention(width)
        self.mlp_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mlp = MLP(width)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, VOCAB, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    for width, depth in ((32, 1), (64, 2)):
        model = Model(width=width, depth=depth)
        idx = torch.randint(0, VOCAB, (2, SEQ))
        logits = model(idx)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.reshape(-1))
        loss.backward()
        print(width, depth, tuple(logits.shape), float(loss), sum(p.numel() for p in model.parameters()))
```

# Disputed cells

Exponents are of width n and depth L; a cell's value is the exponent along that axis.

## Linked group 1: QK-norm gain eps along width (q_norm with k_norm)

Disputed cells:

| cell id | A | B |
|---|---|---|
| `blocks.*.attn.q_norm.weight|eps|width` | 0 | -1/2 |
| `blocks.*.attn.k_norm.weight|eps|width` | 0 | -1/2 |

A declares this exponent an open family: -1/2 at initialisation, 0 once trained; chose 0.

Context (cells on which A and B give the same value; listed for both sides):

| parameter | coefficient | A width | A depth | B width | B depth |
|---|---|---|---|---|---|
| `blocks.*.attn.q_norm.weight` | init_std | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 |
| `blocks.*.attn.q_norm.weight` | lr | 0 | 0 | 0 | 0 |
| `blocks.*.attn.q_norm.weight` | eps | (disputed) 0 | -1 | (disputed) -1/2 | -1 |
| `blocks.*.attn.q_norm.weight` | wd | 0 | 0 | 0 | 0 |
| `blocks.*.attn.k_norm.weight` | init_std | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 |
| `blocks.*.attn.k_norm.weight` | lr | 0 | 0 | 0 | 0 |
| `blocks.*.attn.k_norm.weight` | eps | (disputed) 0 | -1 | (disputed) -1/2 | -1 |
| `blocks.*.attn.k_norm.weight` | wd | 0 | 0 | 0 | 0 |
| `blocks.*.attn.q.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.attn.q.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.attn.q.weight` | eps | -1 | -1 | -1 | -1 |
| `blocks.*.attn.q.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.attn.k.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.attn.k.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.attn.k.weight` | eps | -1 | -1 | -1 | -1 |
| `blocks.*.attn.k.weight` | wd | 1 | 0 | 1 | 0 |
