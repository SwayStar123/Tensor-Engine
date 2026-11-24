# Task: try to falsify a claimed set of hyperparameter-scaling exponents by measurement

A derivation claims the scaling exponents listed at the end for the model below (the question it answered, the
model source, the optimizer and the axes are given). Nobody has measured them. Your job is adversarial: find cells
where the claim is WRONG under the stated target regime. You have no repository and no reference table; do not
search the web for one. Judge on evidence only; a claim surviving your tests is a fine outcome, and so is a
falsified one.

1. Read the claims and pick the cells most likely to be wrong (at least ten, covering every parameter class and
   every axis; include every exponent that looks unusual or that your own derivation disputes, and at least one init, lr, eps and wd cell where they exist).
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
- `eps_init` and `eps_trained`: the optimizer's epsilon for P, if the optimizer has one, under two readings of
  criterion 4 below (give both, even when equal): `eps_init` keeps eps a fixed ratio to the quantity it is added to
  as that quantity stands over the first optimizer steps from initialisation; `eps_trained` keeps it a fixed ratio
  to that quantity once training has aligned things (the regime of criterion 2);
- `wd`: P's decoupled weight-decay coefficient, in the convention `P <- P * (1 - lr * wd)` each step
  (`torch.optim.AdamW`'s); answer it for every parameter, including ones the user may choose not to decay;
- each *knob*: the case lists the scalar constants of the source that you may rescale. Give each knob's exponents.

Nothing else may change: the forward pass is exactly the source, no extra multipliers, no other init or optimizer
changes. Momentum/beta coefficients stay fixed, except where the case lists them as coefficients (then give their
exponents like any other coefficient, as exponents of `1 - beta`). Batch size, sequence length, vocabulary / class count, input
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
   size-independent). If that quantity's scale differs between parameters, eps differs. The quantity's scale can
   differ between the first steps and the trained regime: hence the two cells `eps_init` and `eps_trained`.
5. **Weight decay.** Decay stays the size of the update, measured where it matters: one step's decay of P
   (`lr * wd * P`) changes the output of the layer P feeds by the same order as one step's gradient-driven update
   of P does in the trained (aligned) regime, so the balance between decay and learning does not move with size.
   If this criterion is ambiguous or inapplicable for some tensor, say so and state the reading you used.

6. **Batch size / training length** (only where the case lists them as axes). The case's "Training regime" section
   states what is held fixed and which regime the run is in (it is a given of the task, not something to derive).
   The coefficients must keep the training trajectory, as a function of the fraction of the run completed, the same
   in distribution to leading order as these axes move (same drift and same noise per unit of that time), with
   criteria 1-5 still holding per step.

Where the theory genuinely leaves an exponent open (a degenerate direction, a parameter with exactly zero
gradient, a symmetry that lets two exponents trade off), say so and give the family, with the member you would pick
under "no extra multipliers".



# The case

## Case: Vision Transformer with LayerScale (CaiT / DeiT-III style)

A ViT classifier: a strided convolution embeds 4x4 patches, a learned class token is prepended, a learned position
embedding is added, then L pre-LayerNorm blocks, a final LayerNorm, and a linear head on the class token's output.
Each block has two residual branches, multi-head self-attention and a GELU MLP (width -> 4 x width -> width), each
read through its own LayerNorm and multiplied, before it is added to the residual stream, by a learnable per-channel
LayerScale vector (`ls1.gamma`, `ls2.gamma`, every entry initialised to the constant `LAYERSCALE_INIT`):
`x <- x + gamma_1 * attn(norm1(x))`, `x <- x + gamma_2 * mlp(norm2(x))`. Attention uses one fused query / key / value
projection (`qkv`, rows ordered q, k, v), split into the heads as in the source. Loss: cross-entropy on the 10 classes,
averaged over the batch.

### Optimizer

Muon for every parameter the list below calls a matrix, AdamW for every other parameter, each parameter tensor in its
own parameter group with its own **lr**, **eps** and **wd**. Weight decay is decoupled and applied first,
`P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...; all states start at zero.

**Matrices** (Muon). Each is updated as one 2-d matrix G (its gradient) of shape rows x cols:

- `patch_embed.weight` as an n x 48 matrix (output channel x (input channel, kernel row, kernel column) flattened);
- `cls_token` as an n x 1 matrix (a single column);
- `pos_embed` as a 5 x n matrix (position x feature; the update below gives the same result for its transpose);
- `blocks.*.attn.qkv.weight` as ONE 3n x n matrix (the q, k and v rows orthogonalised together, as stored);
- `blocks.*.attn.proj.weight` (n x n), `blocks.*.mlp.fc1.weight` (4n x n), `blocks.*.mlp.fc2.weight` (n x 4n),
  `head.weight` (10 x n).

With fixed momentum mu = 0.95 and the fixed coefficients (a, b, c) = (3.4445, -4.7750, 2.0315):

    B <- mu B + G                     (heavy-ball buffer, same shape as G)
    M = G + mu B                      (Nesterov form)
    X = M / (||M||_F + eps)           (Frobenius norm; eps is this group's eps)
    if rows > cols: X <- X^T
    repeat 5 times:
        A = X X^T
        X <- a X + (b A + c A A) X
    if rows > cols: X <- X^T
    U = X

(No other factor: U is used as it comes out of the iteration, for every shape.) The iteration maps each singular
value s of X (in [0, 1] after the division) through the same odd polynomial p(s) = a s + b s^3 + c s^5 applied five
times, leaving the singular vectors unchanged: singular values that start not too small end near 1 (within about
[0.68, 1.21]); much smaller ones are multiplied by roughly a^5 ~ 485. For the n x 1 `cls_token` this is p^5(s) times
M / ||M||_F with s = ||M||_F / (||M||_F + eps).

**Every other parameter** (biases, LayerNorm gains and biases, the LayerScale vectors) takes AdamW with betas fixed at
(0.9, 0.95):

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

**Given premises on the matrix updates (facts of this task, not something to derive).** For each matrix above:

- Rank and spectrum: the momentum matrix M (which accumulates many steps' gradients) has rank equal to its smaller
  side for the hidden matrices (`qkv`, `proj`, `fc1`, `fc2`), and in general as many nonzero singular values as the
  matrix's fixed side, the token uses per step and the momentum history allow; its nonzero singular values are
  comparable to one another (its Frobenius norm is spread evenly over them).
- Saturation: a fixed fraction of those singular values start at s / (||M||_F + eps) >= 1/500, so after the five
  iterations the update U has that many singular values of order one (the polynomial's band above).
- Damping: eps never dominates: ||M||_F / (||M||_F + eps) stays bounded below by a positive constant.
- Input capture: the update's row space captures a fixed fraction (not shrinking with width) of the energy of the
  layer's input, so the update acts on the layer's inputs with its full singular values.

### Axes

- `width` (n): the hidden size. Grows: the residual stream, the patch-embedding output channels, the class token and
  position embedding's feature size, the fused q / k / v rows (3n) and the output projection, the MLP hidden size
  (4n), every LayerNorm and LayerScale vector, the head's input. The number of attention heads stays fixed at 2, so
  the head dimension is n / 2 (attention uses the standard softmax(q k^T / sqrt(head_dim)) scaling of
  `F.scaled_dot_product_attention`, as written in the source).
- `depth` (L): the number of blocks.
- Fixed: image size 8 x 8, 3 channels, patch size 4 (4 patches + 1 class token = 5 tokens), 10 classes, MLP ratio 4,
  LayerNorm eps 1e-6, batch size 4, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 images (4 x 3 x 8 x 8),
  i.e. 20 token uses per step.

### Knobs

None. The source's scalar constants (the attention scale 1 / sqrt(head_dim), `LN_EPS`, `MLP_RATIO`) keep exactly the
value the source computes at every size, and the residual branches are added as written (scaled only by the trained
LayerScale vectors). `INIT_STD` and `LAYERSCALE_INIT` are only the base init values: each parameter's init (std, or
the LayerScale vectors' constant value), lr, eps and wd may scale.

### Parameters

Blocks repeat as `blocks.*`. Shapes are torch storage shapes.

- `patch_embed.weight`: patch-embedding convolution kernel, n x 3 x 4 x 4 (matrix); `patch_embed.bias`: n.
- `cls_token`: class token, 1 x 1 x n (matrix).
- `pos_embed`: position embedding, 1 x 5 x n (matrix).
- `blocks.*.norm1.weight`, `blocks.*.norm1.bias`: pre-attention LayerNorm gain and bias, n each.
- `blocks.*.attn.qkv.weight`: fused query / key / value projection, 3n x n (matrix); `blocks.*.attn.qkv.bias`: 3n.
- `blocks.*.attn.proj.weight`: attention output projection, n x n (matrix); `blocks.*.attn.proj.bias`: n.
- `blocks.*.ls1.gamma`: LayerScale of the attention branch, n.
- `blocks.*.norm2.weight`, `blocks.*.norm2.bias`: pre-MLP LayerNorm gain and bias, n each.
- `blocks.*.mlp.fc1.weight`: MLP input projection, 4n x n (matrix); `blocks.*.mlp.fc1.bias`: 4n.
- `blocks.*.mlp.fc2.weight`: MLP output projection, n x 4n (matrix); `blocks.*.mlp.fc2.bias`: n.
- `blocks.*.ls2.gamma`: LayerScale of the MLP branch, n.
- `norm.weight`, `norm.bias`: final LayerNorm gain and bias, n each.
- `head.weight`: classification head, 10 x n (matrix); `head.bias`: 10.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8              # image side (pixels)
PATCH = 4              # patch side: (IMAGE // PATCH) ** 2 = 4 patches, plus one class token
CHANNELS = 3
CLASSES = 10
BATCH = 4              # images per training step
HEADS = 2              # attention heads (fixed); head dim = width // HEADS
MLP_RATIO = 4          # MLP hidden size = MLP_RATIO * width
LN_EPS = 1e-6
INIT_STD = 0.02        # base std of every linear / conv weight, the class token and the position embedding
LAYERSCALE_INIT = 0.1  # base value of every LayerScale entry


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


class LayerScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)          # softmax(q k^T / sqrt(head_dim)) v
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_RATIO * width)
        self.fc2 = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=LN_EPS)
        self.attn = Attention(width)
        self.ls1 = LayerScale(width)
        self.norm2 = nn.LayerNorm(width, eps=LN_EPS)
        self.mlp = Mlp(width)
        self.ls2 = LayerScale(width)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        patches = (IMAGE // PATCH) ** 2
        self.patch_embed = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, patches + 1, width))
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.head = nn.Linear(width, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                _normal(module.weight, INIT_STD)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, LayerScale):
                nn.init.constant_(module.gamma, LAYERSCALE_INIT)
        _normal(self.cls_token, INIT_STD)
        _normal(self.pos_embed, INIT_STD)

    def forward(self, image):
        x = self.patch_embed(image).flatten(2).transpose(1, 2)            # (batch, patches, width)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    image = torch.randn(BATCH, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (BATCH, CLASSES)
    F.cross_entropy(logits, torch.arange(BATCH)).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
    print("params:", sum(p.numel() for p in model.parameters()), "init std", INIT_STD, math.sqrt(1 / 32))
```

# Claimed exponents

Every claimed exponent below is a cell with id `<parameter>|<coefficient>|<axis>` (use exactly that id in your
JSON). Axes: width (n), depth (L); base sizes width 32, depth 1. Coefficients: init_std (`zero` = zero init, `const` =
the constant init of the source, kept; for the LayerScale vectors the exponents of their constant init value), lr,
eps_init (eps read at the first optimizer steps from initialisation), eps_trained (eps once training has aligned
things), wd (AdamW convention, `P <- P * (1 - lr * wd)`). There are no knobs. An entry `not claimed` is not part of
this claim; do not test it.

## patch_embed.weight

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 1/2 | 0 |
| eps_init | -1/2 | not claimed |
| eps_trained | -1/2 | 0 |
| wd | -1/2 | 0 |

## patch_embed.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | not claimed |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## cls_token

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 1/2 | 0 |
| eps_init | -1/2 | 0 |
| eps_trained | -1/2 | 0 |
| wd | -1/2 | 0 |

## pos_embed

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 1/2 | 0 |
| eps_init | -1/2 | 0 |
| eps_trained | -1/2 | 0 |
| wd | -1/2 | 0 |

## blocks.*.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | not claimed | -1 |
| wd | 0 | 0 |

## blocks.*.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | not claimed | -1 |
| wd | 0 | 0 |

## blocks.*.attn.qkv.weight

| coefficient | width | depth |
|---|---|---|
| init_std | not claimed | 0 |
| lr | not claimed | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | not claimed | 0 |

## blocks.*.attn.qkv.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | not claimed | 0 |

## blocks.*.attn.proj.weight

| coefficient | width | depth |
|---|---|---|
| init_std | not claimed | 0 |
| lr | not claimed | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | not claimed | 0 |

## blocks.*.attn.proj.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.ls1.gamma

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | -1 |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## blocks.*.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.mlp.fc1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | 0 | 0 |
| eps_init | 0 | -1 |
| eps_trained | 0 | -1 |
| wd | 0 | -1/2 |

## blocks.*.mlp.fc1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1/2 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.mlp.fc2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | 0 | 0 |
| eps_init | 0 | -1 |
| eps_trained | 0 | -1 |
| wd | 0 | 0 |

## blocks.*.mlp.fc2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 1/2 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.ls2.gamma

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | -1 |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## head.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1 | 0 |
| lr | -1/2 | 0 |
| eps_init | 1/2 | 0 |
| eps_trained | 1/2 | 0 |
| wd | 1/2 | 0 |

## head.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | 0 | 0 |
| eps_trained | 0 | 0 |
| wd | 0 | 0 |
