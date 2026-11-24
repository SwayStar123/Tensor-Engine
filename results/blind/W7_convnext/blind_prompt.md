# Task: derive hyperparameter scaling rules for one model, from first principles

You are given the complete PyTorch source of one model, the optimizer it is trained with, and the *scaling axes*
(sizes that grow: e.g. width n, depth L). Work only from this message and your own knowledge of the theory
(Tensor Programs / maximal-update parametrisations, depth scaling of residual networks, optimizer update geometry,
SDE scaling rules for batch size and training length).
You have no repository and no reference table; do not search the web for one. You may write and run small PyTorch
experiments (CPU; `pip install torch --index-url https://download.pytorch.org/whl/cpu`) to check your derivation,
but the answer must be a derivation, not a fit. Before answering, do check the derived table numerically where it is
cheap (coordinate scales at init and the effect of one optimizer step per parameter class, at three sizes along each
structural axis) and say in one line per check what you ran; revise the derivation where a check contradicts it.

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

## Answer format

Finish with (a) a short derivation per parameter class, (b) the list of assumptions you relied on, and (c) one
fenced JSON block, exactly this schema (exponents as rational strings such as "-1/2"; "n/a" where a coefficient
does not exist; "zero"/"const" for such inits; the keys of `params` are the torch parameter names listed in the
case, with a block index replaced by `*` where blocks repeat):

```json
{"axes": ["width", "depth"],
 "knobs": {"<knob>": {"width": "0", "depth": "-1"}},
 "params": {"<name>": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {...}, "eps_init": {...},
            "eps_trained": {...}, "wd": {...}}},
 "open": [{"what": "...", "family": "..."}],
 "assumptions": ["..."]}
```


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
