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

## Case: normalised-stream transformer

The model keeps its hidden state at unit RMS: every block reads the stream directly (no pre-norm), normalises each
sub-layer's output, and moves the stream towards it by a learned per-coordinate step,
`h <- Norm(h + alpha * (Norm(branch) - h))`, where `Norm(x) = x / sqrt(mean(x^2) + 1e-12)` over the model dimension.
Queries and keys are RMS-normalised per head and multiplied by learned gains; attention is non-causal over the `SEQ`
positions; the MLP is `down(gelu(up(h)))`; there is no final norm; the logits are multiplied by a learned
per-class gain. Several learned vectors are stored reparameterised: the forward pass uses
`param * (X_INIT / X_SCALE)` while `param` itself is initialised to the constant `X_SCALE` (so the effective value
starts at `X_INIT`).

### Optimizer

Adam on every parameter (torch.optim.Adam semantics: `m <- b1 m + (1 - b1) g`, `v <- b2 v + (1 - b2) g^2`,
bias-corrected `m_hat = m / (1 - b1^t)`, `v_hat = v / (1 - b2^t)`, step `P <- P - lr * m_hat / (sqrt(v_hat) + eps)`),
fixed betas (0.9, 0.99), with per-parameter `lr`, `eps` and decoupled weight decay `wd` (`P <- P * (1 - lr * wd)`
before the step, as AdamW). The matrices differ in one way:

- **Weight matrices** (`embed.weight`, `head.weight`, and in every block `q`, `k`, `v`, `o`, `up`, `down`): after
  every Adam step (taken on the stored matrix, with no tangent projection), each vector of the matrix along the
  model dimension is rescaled back to the Euclidean norm it had at initialisation:
  `w_i <- r_i * w_i / ||w_i||`, where `r_i = ||w_i||` at step 0 and the `w_i` are:
  - rows of the torch weight (`W[i, :]`) for `q`, `k`, `v`, `up` and `head` (their input is the model dimension),
  - columns of the torch weight (`W[:, j]`) for `o` and `down` (their output is the model dimension),
  - rows of `embed.weight` (one vector per token).

  Their init std therefore also fixes their norm for the whole run. They have no weight decay (the fixed norm
  replaces it): answer `"n/a"` for their `wd`. They do have `lr` and `eps`.
- **Vectors** (`s_q`, `s_k`, `alpha_attn`, `alpha_mlp`, `s_z`): plain Adam as above, no norm constraint; they have
  `lr`, `eps` and `wd`.

### Axes

- `width` (base 32): the model dimension `width`. The head count stays fixed at `HEADS = 2`, so the head dimension
  `width / HEADS` grows; the MLP hidden size is `4 * width`.
- `depth` (base 1): the number of blocks.

Fixed: vocabulary (`VOCAB = 64`, also the class count of the output), sequence length `SEQ = 8`, batch size
`BATCH = 4`; one training step sees a `BATCH x SEQ` batch of token ids (cross-entropy loss on the logits).

### Knobs

Named module-level scalars of model.py that may be rescaled (give each one's width and depth exponents):

- `ALPHA_INIT`, `ALPHA_SCALE`: the reparameterisation constants of both per-block steps `alpha_attn`, `alpha_mlp`
  (effective step `alpha_* * (ALPHA_INIT / ALPHA_SCALE)`, stored init `ALPHA_SCALE`).
- `SQK_INIT`, `SQK_SCALE`: the same for the query and key gains `s_q`, `s_k`.
- `SZ_INIT`, `SZ_SCALE`: the same for the logit gain `s_z`.
- `SCORE_SCALE`: the constant multiplying the attention scores `q . k` (base value 0.25).

For the reparameterised vectors, their `init_std` is `"const"` (they start at the constant `X_SCALE`, whose scaling
is the knob's); their `lr`, `eps` and `wd` refer to the stored parameter.

### Parameters

- `embed.weight`: `VOCAB x width` token embedding, init N(0, 0.02^2).
- `blocks.*.q.weight`, `blocks.*.k.weight`, `blocks.*.v.weight`, `blocks.*.o.weight`: `width x width`, init
  N(0, 0.02^2).
- `blocks.*.s_q`, `blocks.*.s_k`: `width / HEADS` (shared by both heads), init constant `SQK_SCALE`.
- `blocks.*.alpha_attn`, `blocks.*.alpha_mlp`: `width`, init constant `ALPHA_SCALE`.
- `blocks.*.up.weight`: `4 width x width`; `blocks.*.down.weight`: `width x 4 width`; init N(0, 0.02^2).
- `head.weight`: `VOCAB x width`, init N(0, 0.02^2).
- `s_z`: `VOCAB`, init constant `SZ_SCALE`.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 8
BATCH = 4
HEADS = 2
MLP_RATIO = 4
NORM_EPS = 1e-12
INIT_STD = 0.02

ALPHA_INIT = 0.05
ALPHA_SCALE = 1.0
SQK_INIT = 1.0
SQK_SCALE = 1.0
SZ_INIT = 1.0
SZ_SCALE = 1.0
SCORE_SCALE = 0.25


def unit_rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=NORM_EPS)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.head_dim = width // HEADS
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.s_q = nn.Parameter(torch.full((self.head_dim,), SQK_SCALE))
        self.s_k = nn.Parameter(torch.full((self.head_dim,), SQK_SCALE))
        self.alpha_attn = nn.Parameter(torch.full((width,), ALPHA_SCALE))
        self.up = nn.Linear(width, MLP_RATIO * width, bias=False)
        self.down = nn.Linear(MLP_RATIO * width, width, bias=False)
        self.alpha_mlp = nn.Parameter(torch.full((width,), ALPHA_SCALE))
        self.score_scale = SCORE_SCALE
        for linear in (self.q, self.k, self.v, self.o, self.up, self.down):
            nn.init.normal_(linear.weight, std=INIT_STD)

    def forward(self, h):
        b, t, _ = h.shape
        q = self.q(h).view(b, t, HEADS, self.head_dim)
        k = self.k(h).view(b, t, HEADS, self.head_dim)
        v = self.v(h).view(b, t, HEADS, self.head_dim)
        q = unit_rms(q) * (self.s_q * (SQK_INIT / SQK_SCALE))
        k = unit_rms(k) * (self.s_k * (SQK_INIT / SQK_SCALE))
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * self.score_scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("bhqk,bkhd->bqhd", probs, v).reshape(b, t, self.width)
        branch = unit_rms(self.o(attn))
        h = unit_rms(h + self.alpha_attn * (ALPHA_INIT / ALPHA_SCALE) * (branch - h))
        branch = unit_rms(self.down(F.gelu(self.up(h))))
        return unit_rms(h + self.alpha_mlp * (ALPHA_INIT / ALPHA_SCALE) * (branch - h))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, VOCAB, bias=False)
        self.s_z = nn.Parameter(torch.full((VOCAB,), SZ_SCALE))
        nn.init.normal_(self.embed.weight, std=INIT_STD)
        nn.init.normal_(self.head.weight, std=INIT_STD)

    def forward(self, idx):
        h = unit_rms(self.embed(idx))
        for block in self.blocks:
            h = block(h)
        return self.head(h) * (self.s_z * (SZ_INIT / SZ_SCALE))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    idx = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item(), math.isfinite(loss.item()))
```
