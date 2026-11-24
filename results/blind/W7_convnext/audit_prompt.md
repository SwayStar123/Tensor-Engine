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

## Case: ConvNeXt image classifier

A ConvNeXt as in the reference implementation, scaled down to 32 x 32 images: a 2 x 2 stride-2 convolution stem
followed by a LayerNorm over channels; three stages of ConvNeXt blocks at resolutions 16 x 16, 8 x 8 and 4 x 4 with
n, 2n and 4n channels; between consecutive stages a downsampling layer (LayerNorm over channels, then a 2 x 2
stride-2 convolution that doubles the channels); global average pooling over the spatial positions, a LayerNorm and
a linear classification head (10 classes, cross-entropy loss). Each block is

    h = depthwise 7 x 7 convolution of x (one filter per channel, padding 3, with bias)
    h = LayerNorm over channels of h (applied channels-last: permute to N x H x W x C)
    h = Linear(C -> 4C)(h);  h = GELU(h);  h = Linear(4C -> C)(h)
    h = gamma * h            (LayerScale: a learnable per-channel vector)
    x = x + h                (h permuted back to N x C x H x W; the residual add is unscaled)

There is no stochastic depth. All LayerNorms have a learnable gain and bias and eps 1e-6.

### Optimizer

Lion: the sign of an interpolated momentum. One parameter group per parameter tensor, each with its own **lr** and
**wd** (decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99). There is no eps. Weight decay is applied
before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...;
m starts at zero. For every parameter (matrix, convolution kernel or vector), with gradient G:

    U = sign(beta1 m + (1 - beta1) G)                  (entrywise sign)
    m <- beta2 m + (1 - beta2) G

(no bias correction). Answer "n/a" for eps.

### Axes

- `width` (n): the base channel count. Grows: the channels of every stage (n, 2n, 4n), hence the stem's output
  channels, the depthwise kernels' channel count, the block MLPs (hidden 4n, 8n, 16n), the downsampling
  convolutions (n -> 2n, 2n -> 4n), every LayerNorm and LayerScale vector, and the head's input. Fixed: the number of
  stages (3), the input's 3 channels, the 7 x 7 depthwise kernel (each depthwise filter reads 49 inputs at any
  width), the 2 x 2 stem and downsampling kernels, the MLP ratio 4, the number of classes (10).
- `depth` (L): the number of blocks in each stage (all three stages have L blocks).
- Fixed along both axes: image size 32 x 32, batch size, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 images (4 x 3 x 32 x 32),
  i.e. 4 x 16 x 16, 4 x 8 x 8 and 4 x 4 x 4 positions in the three stages.

### Knobs

None. Every scalar constant of the source (`LN_EPS`, the unscaled residual add, the mean pooling) keeps exactly the
value the source computes at every size. `INIT_STD` and `LAYER_SCALE_INIT` are only base inits: each parameter's
init scale (std, or the value of a constant-initialised vector), lr and weight decay may scale.

### Parameters

Blocks repeat as `stages.S.*` with S = 0, 1, 2 the stage (stage S has C = 2^S n channels; with depth L the blocks
are `stages.S.0` ... `stages.S.(L-1)`). Shapes are torch storage shapes.

- `downsample_layers.0.0.weight`: stem convolution, n x 3 x 2 x 2; `downsample_layers.0.0.bias`: n.
- `downsample_layers.0.1.weight`, `downsample_layers.0.1.bias`: stem LayerNorm gain and bias, n each.
- `downsample_layers.S.0.weight`, `downsample_layers.S.0.bias` (S = 1, 2): LayerNorm gain and bias before the
  downsampling convolution, 2^(S-1) n each.
- `downsample_layers.S.1.weight` (S = 1, 2): downsampling convolution, 2^S n x 2^(S-1) n x 2 x 2;
  `downsample_layers.S.1.bias`: 2^S n.
- `stages.S.*.dwconv.weight`: depthwise convolution kernel, C x 1 x 7 x 7; `stages.S.*.dwconv.bias`: C.
- `stages.S.*.norm.weight`, `stages.S.*.norm.bias`: block LayerNorm gain and bias, C each.
- `stages.S.*.pwconv1.weight`: MLP input linear, 4C x C; `stages.S.*.pwconv1.bias`: 4C.
- `stages.S.*.pwconv2.weight`: MLP output linear, C x 4C; `stages.S.*.pwconv2.bias`: C.
- `stages.S.*.gamma`: LayerScale vector, C, every entry initialised to `LAYER_SCALE_INIT`.
- `norm.weight`, `norm.bias`: final LayerNorm gain and bias, 4n each.
- `head.weight`: classification head, 10 x 4n; `head.bias`: 10.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 32              # image side (pixels)
CHANNELS = 3
CLASSES = 10
STEM_PATCH = 2          # stem: STEM_PATCH x STEM_PATCH conv, stride STEM_PATCH (32x32 -> 16x16)
STAGES = 3              # stage resolutions 16x16, 8x8, 4x4; stage s has width * 2**s channels
KERNEL = 7              # depthwise kernel side, padding KERNEL // 2
MLP_RATIO = 4           # block MLP hidden size = MLP_RATIO x stage channels
LN_EPS = 1e-6
INIT_STD = 0.02         # truncated-normal std of every conv / linear weight
LAYER_SCALE_INIT = 1e-6  # initial value of every LayerScale entry


class ChannelsFirstLayerNorm(nn.Module):
    """LayerNorm over the channel dimension of an N x C x H x W tensor."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)                    # (N, C, H, W) -> (N, H, W, C)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, LN_EPS)
        return x.permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, KERNEL, padding=KERNEL // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=LN_EPS)
        self.pwconv1 = nn.Linear(dim, MLP_RATIO * dim)
        self.pwconv2 = nn.Linear(MLP_RATIO * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), LAYER_SCALE_INIT))

    def forward(self, x):
        h = self.dwconv(x)
        h = h.permute(0, 2, 3, 1)                    # (N, C, H, W) -> (N, H, W, C)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        h = self.gamma * h
        return x + h.permute(0, 3, 1, 2)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        dims = [width * 2 ** s for s in range(STAGES)]
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            nn.Conv2d(CHANNELS, dims[0], STEM_PATCH, stride=STEM_PATCH), ChannelsFirstLayerNorm(dims[0])))
        for s in range(STAGES - 1):
            self.downsample_layers.append(nn.Sequential(
                ChannelsFirstLayerNorm(dims[s]), nn.Conv2d(dims[s], dims[s + 1], 2, stride=2)))
        self.stages = nn.ModuleList(nn.Sequential(*(Block(dims[s]) for _ in range(depth))) for s in range(STAGES))
        self.norm = nn.LayerNorm(dims[-1], eps=LN_EPS)
        self.head = nn.Linear(dims[-1], CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=INIT_STD)
                nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, ChannelsFirstLayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, Block):
                nn.init.constant_(module.gamma, LAYER_SCALE_INIT)

    def forward(self, image):
        x = image
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = stage(downsample(x))
        return self.head(self.norm(x.mean([-2, -1])))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    image = torch.randn(4, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (4, CLASSES)
    F.cross_entropy(logits, torch.tensor([1, 2, 3, 4])).backward()
    for name, p in model.named_parameters():
        print(f"{name:36s} {tuple(p.shape)!s:18s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
```

# Claimed exponents

Exponents are per axis (width n, base 32; depth L, base 1): coefficient = base * (n/32)^w * (L/1)^d. "zero" / "const": the parameter is zero- / constant-initialised and keeps that init. `stages.S.*` stands for every block of stage S. The optimizer has no eps, so no eps cells are listed.

| id | parameter | coefficient | axis | exponent |
|---|---|---|---|---|
| downsample_layers.0.0.weight:init_std:width | downsample_layers.0.0.weight | init_std | width | 0 |
| downsample_layers.0.0.weight:init_std:depth | downsample_layers.0.0.weight | init_std | depth | 0 |
| downsample_layers.0.0.weight:lr:width | downsample_layers.0.0.weight | lr | width | 0 |
| downsample_layers.0.0.weight:lr:depth | downsample_layers.0.0.weight | lr | depth | 0 |
| downsample_layers.0.0.weight:wd:width | downsample_layers.0.0.weight | wd | width | 0 |
| downsample_layers.0.0.weight:wd:depth | downsample_layers.0.0.weight | wd | depth | 0 |
| downsample_layers.0.0.bias:init_std:width | downsample_layers.0.0.bias | init_std | width | zero |
| downsample_layers.0.0.bias:init_std:depth | downsample_layers.0.0.bias | init_std | depth | zero |
| downsample_layers.0.0.bias:lr:width | downsample_layers.0.0.bias | lr | width | 0 |
| downsample_layers.0.0.bias:lr:depth | downsample_layers.0.0.bias | lr | depth | 0 |
| downsample_layers.0.0.bias:wd:width | downsample_layers.0.0.bias | wd | width | 0 |
| downsample_layers.0.0.bias:wd:depth | downsample_layers.0.0.bias | wd | depth | 0 |
| downsample_layers.0.1.weight:init_std:width | downsample_layers.0.1.weight | init_std | width | const |
| downsample_layers.0.1.weight:init_std:depth | downsample_layers.0.1.weight | init_std | depth | const |
| downsample_layers.0.1.weight:lr:width | downsample_layers.0.1.weight | lr | width | 0 |
| downsample_layers.0.1.weight:lr:depth | downsample_layers.0.1.weight | lr | depth | 0 |
| downsample_layers.0.1.weight:wd:width | downsample_layers.0.1.weight | wd | width | 0 |
| downsample_layers.0.1.weight:wd:depth | downsample_layers.0.1.weight | wd | depth | 0 |
| downsample_layers.0.1.bias:init_std:width | downsample_layers.0.1.bias | init_std | width | zero |
| downsample_layers.0.1.bias:init_std:depth | downsample_layers.0.1.bias | init_std | depth | zero |
| downsample_layers.0.1.bias:lr:width | downsample_layers.0.1.bias | lr | width | 0 |
| downsample_layers.0.1.bias:lr:depth | downsample_layers.0.1.bias | lr | depth | 0 |
| downsample_layers.0.1.bias:wd:width | downsample_layers.0.1.bias | wd | width | 0 |
| downsample_layers.0.1.bias:wd:depth | downsample_layers.0.1.bias | wd | depth | 0 |
| stages.0.*.dwconv.weight:init_std:width | stages.0.*.dwconv.weight | init_std | width | 0 |
| stages.0.*.dwconv.weight:init_std:depth | stages.0.*.dwconv.weight | init_std | depth | 0 |
| stages.0.*.dwconv.weight:lr:width | stages.0.*.dwconv.weight | lr | width | 0 |
| stages.0.*.dwconv.weight:lr:depth | stages.0.*.dwconv.weight | lr | depth | 0 |
| stages.0.*.dwconv.weight:wd:width | stages.0.*.dwconv.weight | wd | width | 0 |
| stages.0.*.dwconv.weight:wd:depth | stages.0.*.dwconv.weight | wd | depth | 0 |
| stages.0.*.dwconv.bias:init_std:width | stages.0.*.dwconv.bias | init_std | width | zero |
| stages.0.*.dwconv.bias:init_std:depth | stages.0.*.dwconv.bias | init_std | depth | zero |
| stages.0.*.dwconv.bias:lr:width | stages.0.*.dwconv.bias | lr | width | 0 |
| stages.0.*.dwconv.bias:lr:depth | stages.0.*.dwconv.bias | lr | depth | 0 |
| stages.0.*.dwconv.bias:wd:width | stages.0.*.dwconv.bias | wd | width | 0 |
| stages.0.*.dwconv.bias:wd:depth | stages.0.*.dwconv.bias | wd | depth | 0 |
| stages.0.*.norm.weight:init_std:width | stages.0.*.norm.weight | init_std | width | const |
| stages.0.*.norm.weight:init_std:depth | stages.0.*.norm.weight | init_std | depth | const |
| stages.0.*.norm.weight:lr:width | stages.0.*.norm.weight | lr | width | 0 |
| stages.0.*.norm.weight:lr:depth | stages.0.*.norm.weight | lr | depth | 0 |
| stages.0.*.norm.weight:wd:width | stages.0.*.norm.weight | wd | width | 0 |
| stages.0.*.norm.weight:wd:depth | stages.0.*.norm.weight | wd | depth | 0 |
| stages.0.*.norm.bias:init_std:width | stages.0.*.norm.bias | init_std | width | zero |
| stages.0.*.norm.bias:init_std:depth | stages.0.*.norm.bias | init_std | depth | zero |
| stages.0.*.norm.bias:lr:width | stages.0.*.norm.bias | lr | width | 0 |
| stages.0.*.norm.bias:lr:depth | stages.0.*.norm.bias | lr | depth | 0 |
| stages.0.*.norm.bias:wd:width | stages.0.*.norm.bias | wd | width | 0 |
| stages.0.*.norm.bias:wd:depth | stages.0.*.norm.bias | wd | depth | 0 |
| stages.0.*.pwconv1.weight:init_std:width | stages.0.*.pwconv1.weight | init_std | width | -1/2 |
| stages.0.*.pwconv1.weight:init_std:depth | stages.0.*.pwconv1.weight | init_std | depth | 0 |
| stages.0.*.pwconv1.weight:lr:width | stages.0.*.pwconv1.weight | lr | width | -1 |
| stages.0.*.pwconv1.weight:lr:depth | stages.0.*.pwconv1.weight | lr | depth | 0 |
| stages.0.*.pwconv1.weight:wd:width | stages.0.*.pwconv1.weight | wd | width | 1 |
| stages.0.*.pwconv1.weight:wd:depth | stages.0.*.pwconv1.weight | wd | depth | 0 |
| stages.0.*.pwconv1.bias:init_std:width | stages.0.*.pwconv1.bias | init_std | width | zero |
| stages.0.*.pwconv1.bias:init_std:depth | stages.0.*.pwconv1.bias | init_std | depth | zero |
| stages.0.*.pwconv1.bias:lr:width | stages.0.*.pwconv1.bias | lr | width | 0 |
| stages.0.*.pwconv1.bias:lr:depth | stages.0.*.pwconv1.bias | lr | depth | 0 |
| stages.0.*.pwconv1.bias:wd:width | stages.0.*.pwconv1.bias | wd | width | 0 |
| stages.0.*.pwconv1.bias:wd:depth | stages.0.*.pwconv1.bias | wd | depth | 0 |
| stages.0.*.pwconv2.weight:init_std:width | stages.0.*.pwconv2.weight | init_std | width | -1/2 |
| stages.0.*.pwconv2.weight:init_std:depth | stages.0.*.pwconv2.weight | init_std | depth | 0 |
| stages.0.*.pwconv2.weight:lr:width | stages.0.*.pwconv2.weight | lr | width | -1 |
| stages.0.*.pwconv2.weight:lr:depth | stages.0.*.pwconv2.weight | lr | depth | 0 |
| stages.0.*.pwconv2.weight:wd:width | stages.0.*.pwconv2.weight | wd | width | 1 |
| stages.0.*.pwconv2.weight:wd:depth | stages.0.*.pwconv2.weight | wd | depth | 0 |
| stages.0.*.pwconv2.bias:init_std:width | stages.0.*.pwconv2.bias | init_std | width | zero |
| stages.0.*.pwconv2.bias:init_std:depth | stages.0.*.pwconv2.bias | init_std | depth | zero |
| stages.0.*.pwconv2.bias:lr:width | stages.0.*.pwconv2.bias | lr | width | 0 |
| stages.0.*.pwconv2.bias:lr:depth | stages.0.*.pwconv2.bias | lr | depth | 0 |
| stages.0.*.pwconv2.bias:wd:width | stages.0.*.pwconv2.bias | wd | width | 0 |
| stages.0.*.pwconv2.bias:wd:depth | stages.0.*.pwconv2.bias | wd | depth | 0 |
| stages.0.*.gamma:init_std:width | stages.0.*.gamma | init_std | width | 0 |
| stages.0.*.gamma:init_std:depth | stages.0.*.gamma | init_std | depth | -1 |
| stages.0.*.gamma:lr:width | stages.0.*.gamma | lr | width | 0 |
| stages.0.*.gamma:lr:depth | stages.0.*.gamma | lr | depth | -1 |
| stages.0.*.gamma:wd:width | stages.0.*.gamma | wd | width | 0 |
| stages.0.*.gamma:wd:depth | stages.0.*.gamma | wd | depth | 1 |
| downsample_layers.1.0.weight:init_std:width | downsample_layers.1.0.weight | init_std | width | const |
| downsample_layers.1.0.weight:init_std:depth | downsample_layers.1.0.weight | init_std | depth | const |
| downsample_layers.1.0.weight:lr:width | downsample_layers.1.0.weight | lr | width | 0 |
| downsample_layers.1.0.weight:lr:depth | downsample_layers.1.0.weight | lr | depth | 0 |
| downsample_layers.1.0.weight:wd:width | downsample_layers.1.0.weight | wd | width | 0 |
| downsample_layers.1.0.weight:wd:depth | downsample_layers.1.0.weight | wd | depth | 0 |
| downsample_layers.1.0.bias:init_std:width | downsample_layers.1.0.bias | init_std | width | zero |
| downsample_layers.1.0.bias:init_std:depth | downsample_layers.1.0.bias | init_std | depth | zero |
| downsample_layers.1.0.bias:lr:width | downsample_layers.1.0.bias | lr | width | 0 |
| downsample_layers.1.0.bias:lr:depth | downsample_layers.1.0.bias | lr | depth | 0 |
| downsample_layers.1.0.bias:wd:width | downsample_layers.1.0.bias | wd | width | 0 |
| downsample_layers.1.0.bias:wd:depth | downsample_layers.1.0.bias | wd | depth | 0 |
| downsample_layers.1.1.weight:init_std:width | downsample_layers.1.1.weight | init_std | width | -1/2 |
| downsample_layers.1.1.weight:init_std:depth | downsample_layers.1.1.weight | init_std | depth | 0 |
| downsample_layers.1.1.weight:lr:width | downsample_layers.1.1.weight | lr | width | -1 |
| downsample_layers.1.1.weight:lr:depth | downsample_layers.1.1.weight | lr | depth | 0 |
| downsample_layers.1.1.weight:wd:width | downsample_layers.1.1.weight | wd | width | 1 |
| downsample_layers.1.1.weight:wd:depth | downsample_layers.1.1.weight | wd | depth | 0 |
| downsample_layers.1.1.bias:init_std:width | downsample_layers.1.1.bias | init_std | width | zero |
| downsample_layers.1.1.bias:init_std:depth | downsample_layers.1.1.bias | init_std | depth | zero |
| downsample_layers.1.1.bias:lr:width | downsample_layers.1.1.bias | lr | width | 0 |
| downsample_layers.1.1.bias:lr:depth | downsample_layers.1.1.bias | lr | depth | 0 |
| downsample_layers.1.1.bias:wd:width | downsample_layers.1.1.bias | wd | width | 0 |
| downsample_layers.1.1.bias:wd:depth | downsample_layers.1.1.bias | wd | depth | 0 |
| stages.1.*.dwconv.weight:init_std:width | stages.1.*.dwconv.weight | init_std | width | -1/2 |
| stages.1.*.dwconv.weight:init_std:depth | stages.1.*.dwconv.weight | init_std | depth | 0 |
| stages.1.*.dwconv.weight:lr:width | stages.1.*.dwconv.weight | lr | width | 0 |
| stages.1.*.dwconv.weight:lr:depth | stages.1.*.dwconv.weight | lr | depth | 0 |
| stages.1.*.dwconv.weight:wd:width | stages.1.*.dwconv.weight | wd | width | 0 |
| stages.1.*.dwconv.weight:wd:depth | stages.1.*.dwconv.weight | wd | depth | 0 |
| stages.1.*.dwconv.bias:init_std:width | stages.1.*.dwconv.bias | init_std | width | zero |
| stages.1.*.dwconv.bias:init_std:depth | stages.1.*.dwconv.bias | init_std | depth | zero |
| stages.1.*.dwconv.bias:lr:width | stages.1.*.dwconv.bias | lr | width | 0 |
| stages.1.*.dwconv.bias:lr:depth | stages.1.*.dwconv.bias | lr | depth | 0 |
| stages.1.*.dwconv.bias:wd:width | stages.1.*.dwconv.bias | wd | width | 0 |
| stages.1.*.dwconv.bias:wd:depth | stages.1.*.dwconv.bias | wd | depth | 0 |
| stages.1.*.norm.weight:init_std:width | stages.1.*.norm.weight | init_std | width | const |
| stages.1.*.norm.weight:init_std:depth | stages.1.*.norm.weight | init_std | depth | const |
| stages.1.*.norm.weight:lr:width | stages.1.*.norm.weight | lr | width | 0 |
| stages.1.*.norm.weight:lr:depth | stages.1.*.norm.weight | lr | depth | 0 |
| stages.1.*.norm.weight:wd:width | stages.1.*.norm.weight | wd | width | 0 |
| stages.1.*.norm.weight:wd:depth | stages.1.*.norm.weight | wd | depth | 0 |
| stages.1.*.norm.bias:init_std:width | stages.1.*.norm.bias | init_std | width | zero |
| stages.1.*.norm.bias:init_std:depth | stages.1.*.norm.bias | init_std | depth | zero |
| stages.1.*.norm.bias:lr:width | stages.1.*.norm.bias | lr | width | 0 |
| stages.1.*.norm.bias:lr:depth | stages.1.*.norm.bias | lr | depth | 0 |
| stages.1.*.norm.bias:wd:width | stages.1.*.norm.bias | wd | width | 0 |
| stages.1.*.norm.bias:wd:depth | stages.1.*.norm.bias | wd | depth | 0 |
| stages.1.*.pwconv1.weight:init_std:width | stages.1.*.pwconv1.weight | init_std | width | -1/2 |
| stages.1.*.pwconv1.weight:init_std:depth | stages.1.*.pwconv1.weight | init_std | depth | 0 |
| stages.1.*.pwconv1.weight:lr:width | stages.1.*.pwconv1.weight | lr | width | -1 |
| stages.1.*.pwconv1.weight:lr:depth | stages.1.*.pwconv1.weight | lr | depth | 0 |
| stages.1.*.pwconv1.weight:wd:width | stages.1.*.pwconv1.weight | wd | width | 1 |
| stages.1.*.pwconv1.weight:wd:depth | stages.1.*.pwconv1.weight | wd | depth | 0 |
| stages.1.*.pwconv1.bias:init_std:width | stages.1.*.pwconv1.bias | init_std | width | zero |
| stages.1.*.pwconv1.bias:init_std:depth | stages.1.*.pwconv1.bias | init_std | depth | zero |
| stages.1.*.pwconv1.bias:lr:width | stages.1.*.pwconv1.bias | lr | width | 1/2 |
| stages.1.*.pwconv1.bias:lr:depth | stages.1.*.pwconv1.bias | lr | depth | 0 |
| stages.1.*.pwconv1.bias:wd:width | stages.1.*.pwconv1.bias | wd | width | 0 |
| stages.1.*.pwconv1.bias:wd:depth | stages.1.*.pwconv1.bias | wd | depth | 0 |
| stages.1.*.pwconv2.weight:init_std:width | stages.1.*.pwconv2.weight | init_std | width | -1/2 |
| stages.1.*.pwconv2.weight:init_std:depth | stages.1.*.pwconv2.weight | init_std | depth | 0 |
| stages.1.*.pwconv2.weight:lr:width | stages.1.*.pwconv2.weight | lr | width | -1 |
| stages.1.*.pwconv2.weight:lr:depth | stages.1.*.pwconv2.weight | lr | depth | 0 |
| stages.1.*.pwconv2.weight:wd:width | stages.1.*.pwconv2.weight | wd | width | 1 |
| stages.1.*.pwconv2.weight:wd:depth | stages.1.*.pwconv2.weight | wd | depth | 0 |
| stages.1.*.pwconv2.bias:init_std:width | stages.1.*.pwconv2.bias | init_std | width | zero |
| stages.1.*.pwconv2.bias:init_std:depth | stages.1.*.pwconv2.bias | init_std | depth | zero |
| stages.1.*.pwconv2.bias:lr:width | stages.1.*.pwconv2.bias | lr | width | 0 |
| stages.1.*.pwconv2.bias:lr:depth | stages.1.*.pwconv2.bias | lr | depth | 0 |
| stages.1.*.pwconv2.bias:wd:width | stages.1.*.pwconv2.bias | wd | width | -1/2 |
| stages.1.*.pwconv2.bias:wd:depth | stages.1.*.pwconv2.bias | wd | depth | 0 |
| stages.1.*.gamma:init_std:width | stages.1.*.gamma | init_std | width | 0 |
| stages.1.*.gamma:init_std:depth | stages.1.*.gamma | init_std | depth | -1 |
| stages.1.*.gamma:lr:width | stages.1.*.gamma | lr | width | 0 |
| stages.1.*.gamma:lr:depth | stages.1.*.gamma | lr | depth | -1 |
| stages.1.*.gamma:wd:width | stages.1.*.gamma | wd | width | 0 |
| stages.1.*.gamma:wd:depth | stages.1.*.gamma | wd | depth | 1 |
| downsample_layers.2.0.weight:init_std:width | downsample_layers.2.0.weight | init_std | width | const |
| downsample_layers.2.0.weight:init_std:depth | downsample_layers.2.0.weight | init_std | depth | const |
| downsample_layers.2.0.weight:lr:width | downsample_layers.2.0.weight | lr | width | 0 |
| downsample_layers.2.0.weight:lr:depth | downsample_layers.2.0.weight | lr | depth | 0 |
| downsample_layers.2.0.weight:wd:width | downsample_layers.2.0.weight | wd | width | 0 |
| downsample_layers.2.0.weight:wd:depth | downsample_layers.2.0.weight | wd | depth | 0 |
| downsample_layers.2.0.bias:init_std:width | downsample_layers.2.0.bias | init_std | width | zero |
| downsample_layers.2.0.bias:init_std:depth | downsample_layers.2.0.bias | init_std | depth | zero |
| downsample_layers.2.0.bias:lr:width | downsample_layers.2.0.bias | lr | width | 0 |
| downsample_layers.2.0.bias:lr:depth | downsample_layers.2.0.bias | lr | depth | 0 |
| downsample_layers.2.0.bias:wd:width | downsample_layers.2.0.bias | wd | width | 0 |
| downsample_layers.2.0.bias:wd:depth | downsample_layers.2.0.bias | wd | depth | 0 |
| downsample_layers.2.1.weight:init_std:width | downsample_layers.2.1.weight | init_std | width | -1/2 |
| downsample_layers.2.1.weight:init_std:depth | downsample_layers.2.1.weight | init_std | depth | 0 |
| downsample_layers.2.1.weight:lr:width | downsample_layers.2.1.weight | lr | width | -1 |
| downsample_layers.2.1.weight:lr:depth | downsample_layers.2.1.weight | lr | depth | 0 |
| downsample_layers.2.1.weight:wd:width | downsample_layers.2.1.weight | wd | width | 1 |
| downsample_layers.2.1.weight:wd:depth | downsample_layers.2.1.weight | wd | depth | 0 |
| downsample_layers.2.1.bias:init_std:width | downsample_layers.2.1.bias | init_std | width | zero |
| downsample_layers.2.1.bias:init_std:depth | downsample_layers.2.1.bias | init_std | depth | zero |
| downsample_layers.2.1.bias:lr:width | downsample_layers.2.1.bias | lr | width | 0 |
| downsample_layers.2.1.bias:lr:depth | downsample_layers.2.1.bias | lr | depth | 0 |
| downsample_layers.2.1.bias:wd:width | downsample_layers.2.1.bias | wd | width | 0 |
| downsample_layers.2.1.bias:wd:depth | downsample_layers.2.1.bias | wd | depth | 0 |
| stages.2.*.dwconv.weight:init_std:width | stages.2.*.dwconv.weight | init_std | width | 0 |
| stages.2.*.dwconv.weight:init_std:depth | stages.2.*.dwconv.weight | init_std | depth | 0 |
| stages.2.*.dwconv.weight:lr:width | stages.2.*.dwconv.weight | lr | width | 0 |
| stages.2.*.dwconv.weight:lr:depth | stages.2.*.dwconv.weight | lr | depth | 0 |
| stages.2.*.dwconv.weight:wd:width | stages.2.*.dwconv.weight | wd | width | 0 |
| stages.2.*.dwconv.weight:wd:depth | stages.2.*.dwconv.weight | wd | depth | 0 |
| stages.2.*.dwconv.bias:init_std:width | stages.2.*.dwconv.bias | init_std | width | zero |
| stages.2.*.dwconv.bias:init_std:depth | stages.2.*.dwconv.bias | init_std | depth | zero |
| stages.2.*.dwconv.bias:lr:width | stages.2.*.dwconv.bias | lr | width | 0 |
| stages.2.*.dwconv.bias:lr:depth | stages.2.*.dwconv.bias | lr | depth | 0 |
| stages.2.*.dwconv.bias:wd:width | stages.2.*.dwconv.bias | wd | width | 0 |
| stages.2.*.dwconv.bias:wd:depth | stages.2.*.dwconv.bias | wd | depth | 0 |
| stages.2.*.norm.weight:init_std:width | stages.2.*.norm.weight | init_std | width | const |
| stages.2.*.norm.weight:init_std:depth | stages.2.*.norm.weight | init_std | depth | const |
| stages.2.*.norm.weight:lr:width | stages.2.*.norm.weight | lr | width | 0 |
| stages.2.*.norm.weight:lr:depth | stages.2.*.norm.weight | lr | depth | 0 |
| stages.2.*.norm.weight:wd:width | stages.2.*.norm.weight | wd | width | 0 |
| stages.2.*.norm.weight:wd:depth | stages.2.*.norm.weight | wd | depth | 0 |
| stages.2.*.norm.bias:init_std:width | stages.2.*.norm.bias | init_std | width | zero |
| stages.2.*.norm.bias:init_std:depth | stages.2.*.norm.bias | init_std | depth | zero |
| stages.2.*.norm.bias:lr:width | stages.2.*.norm.bias | lr | width | 0 |
| stages.2.*.norm.bias:lr:depth | stages.2.*.norm.bias | lr | depth | 0 |
| stages.2.*.norm.bias:wd:width | stages.2.*.norm.bias | wd | width | 0 |
| stages.2.*.norm.bias:wd:depth | stages.2.*.norm.bias | wd | depth | 0 |
| stages.2.*.pwconv1.weight:init_std:width | stages.2.*.pwconv1.weight | init_std | width | -1/2 |
| stages.2.*.pwconv1.weight:init_std:depth | stages.2.*.pwconv1.weight | init_std | depth | 0 |
| stages.2.*.pwconv1.weight:lr:width | stages.2.*.pwconv1.weight | lr | width | -1 |
| stages.2.*.pwconv1.weight:lr:depth | stages.2.*.pwconv1.weight | lr | depth | 0 |
| stages.2.*.pwconv1.weight:wd:width | stages.2.*.pwconv1.weight | wd | width | 1 |
| stages.2.*.pwconv1.weight:wd:depth | stages.2.*.pwconv1.weight | wd | depth | 0 |
| stages.2.*.pwconv1.bias:init_std:width | stages.2.*.pwconv1.bias | init_std | width | zero |
| stages.2.*.pwconv1.bias:init_std:depth | stages.2.*.pwconv1.bias | init_std | depth | zero |
| stages.2.*.pwconv1.bias:lr:width | stages.2.*.pwconv1.bias | lr | width | 0 |
| stages.2.*.pwconv1.bias:lr:depth | stages.2.*.pwconv1.bias | lr | depth | 0 |
| stages.2.*.pwconv1.bias:wd:width | stages.2.*.pwconv1.bias | wd | width | 0 |
| stages.2.*.pwconv1.bias:wd:depth | stages.2.*.pwconv1.bias | wd | depth | 0 |
| stages.2.*.pwconv2.weight:init_std:width | stages.2.*.pwconv2.weight | init_std | width | -1/2 |
| stages.2.*.pwconv2.weight:init_std:depth | stages.2.*.pwconv2.weight | init_std | depth | 0 |
| stages.2.*.pwconv2.weight:lr:width | stages.2.*.pwconv2.weight | lr | width | -1 |
| stages.2.*.pwconv2.weight:lr:depth | stages.2.*.pwconv2.weight | lr | depth | 0 |
| stages.2.*.pwconv2.weight:wd:width | stages.2.*.pwconv2.weight | wd | width | 1 |
| stages.2.*.pwconv2.weight:wd:depth | stages.2.*.pwconv2.weight | wd | depth | 0 |
| stages.2.*.pwconv2.bias:init_std:width | stages.2.*.pwconv2.bias | init_std | width | zero |
| stages.2.*.pwconv2.bias:init_std:depth | stages.2.*.pwconv2.bias | init_std | depth | zero |
| stages.2.*.pwconv2.bias:lr:width | stages.2.*.pwconv2.bias | lr | width | 0 |
| stages.2.*.pwconv2.bias:lr:depth | stages.2.*.pwconv2.bias | lr | depth | 0 |
| stages.2.*.pwconv2.bias:wd:width | stages.2.*.pwconv2.bias | wd | width | 0 |
| stages.2.*.pwconv2.bias:wd:depth | stages.2.*.pwconv2.bias | wd | depth | 0 |
| stages.2.*.gamma:init_std:width | stages.2.*.gamma | init_std | width | 0 |
| stages.2.*.gamma:init_std:depth | stages.2.*.gamma | init_std | depth | -1 |
| stages.2.*.gamma:lr:width | stages.2.*.gamma | lr | width | 0 |
| stages.2.*.gamma:lr:depth | stages.2.*.gamma | lr | depth | -1 |
| stages.2.*.gamma:wd:width | stages.2.*.gamma | wd | width | 0 |
| stages.2.*.gamma:wd:depth | stages.2.*.gamma | wd | depth | 1 |
| norm.weight:init_std:width | norm.weight | init_std | width | const |
| norm.weight:init_std:depth | norm.weight | init_std | depth | const |
| norm.weight:lr:width | norm.weight | lr | width | 0 |
| norm.weight:lr:depth | norm.weight | lr | depth | 0 |
| norm.weight:wd:width | norm.weight | wd | width | 0 |
| norm.weight:wd:depth | norm.weight | wd | depth | 0 |
| norm.bias:init_std:width | norm.bias | init_std | width | zero |
| norm.bias:init_std:depth | norm.bias | init_std | depth | zero |
| norm.bias:lr:width | norm.bias | lr | width | 0 |
| norm.bias:lr:depth | norm.bias | lr | depth | 0 |
| norm.bias:wd:width | norm.bias | wd | width | 0 |
| norm.bias:wd:depth | norm.bias | wd | depth | 0 |
| head.weight:init_std:width | head.weight | init_std | width | -1 |
| head.weight:init_std:depth | head.weight | init_std | depth | 0 |
| head.weight:lr:width | head.weight | lr | width | -1 |
| head.weight:lr:depth | head.weight | lr | depth | 0 |
| head.weight:wd:width | head.weight | wd | width | 1 |
| head.weight:wd:depth | head.weight | wd | depth | 0 |
| head.bias:init_std:width | head.bias | init_std | width | zero |
| head.bias:init_std:depth | head.bias | init_std | depth | zero |
| head.bias:lr:width | head.bias | lr | width | 0 |
| head.bias:lr:depth | head.bias | lr | depth | 0 |
| head.bias:wd:width | head.bias | wd | width | 0 |
| head.bias:wd:depth | head.bias | wd | depth | 0 |
