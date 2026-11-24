# Task: referee disputed hyperparameter-scaling exponents for one model

Two independent derivations (A and B) of the scaling rules for the model below disagree on some cells. You are the
referee. You get the question both were asked, the model source, the optimizer, the axes, and the disputed cells
with both claimed exponents. You do not know who produced A or B and must not guess: judge each cell on its
merits. You have no repository and no reference table; do not search the web for one.

For every disputed cell:

1. Derive the exponent yourself from first principles under the stated target regime.
2. Where feasible, MEASURE it with a small PyTorch experiment on the given source (CPU;
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`): at least three sizes along the axis,
   several seeds, a fitted log-log slope with its standard error. Take the undisputed coefficients from the "context"
   rows of the cell list (both sides agree on them), not from your own derivation, and use the source's base init. Typical measurements: coordinate scale of an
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

`eps_init` and `eps_trained` are separate cells with separate readings (stated in the question): judge an
`eps_init` cell at the first steps from initialisation and an `eps_trained` cell after training; a difference between
the two readings is not a CONVENTION.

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

SOAP: Adam run in the eigenbases of two Kronecker factors of the gradient's second moment, for every parameter the
list below calls a matrix; Adam for every other parameter. Each parameter tensor is its own parameter group with its
own **lr**, **eps** and **wd** (decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99), and the eigenbases
are refreshed every 10 steps (fixed). Weight decay is decoupled and applied first, `P <- P * (1 - lr * wd)`, then
`P <- P - lr * U` with U the update below. Step t = 1, 2, ...; all states start at zero.

**Matrices.** Each is updated as one 2-d matrix G (its gradient) of shape rows x cols:

- `patch_embed.weight` as an n x 48 matrix (output channel x (input channel, kernel row, kernel column) flattened);
- `cls_token` as an n x 1 matrix (a single column);
- `pos_embed` as a 5 x n matrix (position x feature; the update below is the same for its transpose, with L and R
  exchanged);
- `blocks.*.attn.qkv.weight` as ONE 3n x n matrix (the q, k and v rows share one L and one R, as stored);
- `blocks.*.attn.proj.weight` (n x n), `blocks.*.mlp.fc1.weight` (4n x n), `blocks.*.mlp.fc2.weight` (n x 4n),
  `head.weight` (10 x n).

For such a matrix:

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

**Every other parameter** (biases, LayerNorm gains and biases, the LayerScale vectors) takes Adam with the same betas:
`m <- beta1 m + (1 - beta1) g`, `v <- beta2 v + (1 - beta2) g^2`,
`U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)`.

**Given premises on the gradient (facts of this task, not something to derive).** For every matrix above, with fans
f_in and f_out:

- Rank: each step's gradient is a sum of one outer-product term per use of the parameter in the step (per token it
  acts on: 20 per step for the blocks' matrices, 16 for `patch_embed.weight`, which sees only the 4 x 4 patches, 4
  for `head.weight`, which reads only the class tokens; `cls_token` and `pos_embed` are read once per image at each
  of their rows), so its rank is r = min(those uses, f_in, f_out). Its inputs and backward signals span those r
  directions. Past the first step the moments' history can add fresh directions, by at most a fixed factor that does
  not grow with width or depth, never above min(f_in, f_out).
- Flat spectrum: the gradient's r nonzero singular values are comparable (its Frobenius norm is spread evenly over
  them); eps is to be sized against such a typical singular value.
- Diagonal in the eigenbases: within the second moment's memory (about 1 / (1 - beta2) steps) and the 10-step
  refresh window, the gradient stays diagonal in the eigenbases Q_L, Q_R to within eps (signal-dominated: the rotated
  gradient has no off-diagonal noise above eps), so in the rotated basis the update acts on the gradient's own
  singular directions.
- Numerics: eps stays above the roundoff the eigendecomposition leaves off that diagonal, and a repeated eigenvalue's
  arbitrary eigenbasis (the statistics' null space) changes no scaling.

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

# Disputed cells

Exponents are per axis (width n, base 32; depth L, base 1): coefficient = base * (n/32)^w * (L/1)^d. "zero" / "const":
the parameter is zero- / constant-initialised and keeps that init. All 6 disputed cells are to be measured.

## Linked group 1: `patch_embed` eps at the first steps, along depth

| id | A | B |
|---|---|---|
| patch_embed.weight:eps_init:depth | -1/2 | 0 |
| patch_embed.bias:eps_init:depth | -1/2 | 0 |

Context (both sides agree on these cells of the same parameters):

| parameter | coefficient | width | depth |
|---|---|---|---|
| patch_embed.weight | init_std | 0 | 0 |
| patch_embed.weight | lr | 1/2 | 0 |
| patch_embed.weight | eps_init | -1/2 | (disputed) |
| patch_embed.weight | eps_trained | -1/2 | 0 |
| patch_embed.weight | wd | -1/2 | 0 |
| patch_embed.bias | init_std | zero | zero |
| patch_embed.bias | lr | 0 | 0 |
| patch_embed.bias | eps_init | -1 | (disputed) |
| patch_embed.bias | eps_trained | -1 | 0 |
| patch_embed.bias | wd | 0 | 0 |

## Linked group 2: fused `attn.qkv` eps along width (weight and bias, both readings)

| id | A | B |
|---|---|---|
| blocks.*.attn.qkv.weight:eps_init:width | 1/4 | -1/4 |
| blocks.*.attn.qkv.weight:eps_trained:width | 1/4 | -1/4 |
| blocks.*.attn.qkv.bias:eps_init:width | -3/4 | -5/4 |
| blocks.*.attn.qkv.bias:eps_trained:width | -3/4 | -5/4 |

Declarations:

- A declares `blocks.*.attn.qkv.bias:eps_init:width` open: at the first steps the query rows' gradient is n^-1/2
  below the value rows'; A sizes eps on the value rows (-3/4) and states that sizing on the query rows would give -5/4.
- Both sides state that the key rows of `blocks.*.attn.qkv.bias` have exactly zero gradient (the softmax is invariant
  to them).

Context (both sides agree on these cells of the same parameters, and of the output projection that reads the value
rows):

| parameter | coefficient | width | depth |
|---|---|---|---|
| blocks.*.attn.qkv.weight | init_std | -3/4 | 0 |
| blocks.*.attn.qkv.weight | lr | -1/4 | 0 |
| blocks.*.attn.qkv.weight | eps_init | (disputed) | -1 |
| blocks.*.attn.qkv.weight | eps_trained | (disputed) | -1 |
| blocks.*.attn.qkv.weight | wd | 1/4 | 0 |
| blocks.*.attn.qkv.bias | init_std | zero | zero |
| blocks.*.attn.qkv.bias | lr | -1/4 | 0 |
| blocks.*.attn.qkv.bias | eps_init | (disputed) | -1 |
| blocks.*.attn.qkv.bias | eps_trained | (disputed) | -1 |
| blocks.*.attn.qkv.bias | wd | 1/4 | 0 |
| blocks.*.attn.proj.weight | init_std | -1/4 | 0 |
| blocks.*.attn.proj.weight | lr | 1/4 | 0 |
| blocks.*.attn.proj.weight | eps_init | -1/4 | -1 |
| blocks.*.attn.proj.weight | eps_trained | -1/4 | -1 |
| blocks.*.attn.proj.weight | wd | -1/4 | 0 |
| blocks.*.ls1.gamma | init (constant value) | 0 | -1 |
| blocks.*.ls1.gamma | lr | 0 | -1 |
