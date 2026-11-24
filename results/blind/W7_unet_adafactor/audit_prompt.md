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

## Case: diffusion U-Net (DDPM / improved-DDPM style noise predictor)

A U-Net that predicts the noise added to an image, given the noisy image and the integer diffusion timestep. The
timestep t is turned into n sinusoidal features (n/2 cosines and n/2 sines of t times fixed frequencies
10000^(-i/(n/2))), then a two-layer MLP (linear n -> 4n, SiLU, linear 4n -> 4n) gives the time embedding. A 3x3
convolution lifts the image to n channels. There are two resolution levels (8 x 8 with n channels, 4 x 4 with 2n
channels). A ResBlock is: GroupNorm -> SiLU -> 3x3 conv, then a second GroupNorm whose output is modulated by the time
embedding (a linear map of SiLU(time embedding) gives a per-channel scale s and shift b: h <- GroupNorm(h) * (1 + s) + b),
then SiLU -> 3x3 conv, added to the block input (through a 1x1 conv when the channel count changes). Down path: at each
level a sequence of ResBlocks (at the 4 x 4 level each ResBlock is followed by a self-attention block), the level's
output is kept as a skip, then a stride-2 3x3 conv halves the resolution and doubles the channels (n -> 2n). Middle (at
4 x 4): ResBlock, self-attention, ResBlock. Up path, lowest level first: the input is concatenated with that level's
skip along channels, a "merge" ResBlock maps the concatenation back to the level's channel count, then a sequence of
ResBlocks (with self-attention after each at 4 x 4), then (from 4 x 4 to 8 x 8) nearest-neighbour upsampling by 2 and a
3x3 conv (2n -> n). Output: GroupNorm -> SiLU -> 3x3 conv to 3 channels. The self-attention block is: GroupNorm, the 16
pixels as tokens, multi-head attention with separate q / k / v linear projections (with biases), the standard
softmax(q k^T / sqrt(head_dim)) v, an output projection, added to the block input. The last conv of every ResBlock, the
output projection of every attention block, and the final output conv are zero-initialised (as in DDPM). Every
GroupNorm has 8 groups and an affine gain and bias. The loss is the mean squared error between the model's output
and the noise. The source follows below this description.

### Optimizer

Adafactor with a factored second moment, first-moment momentum and update clipping, at an absolute step size. Per
parameter group (one group per parameter tensor) the hyperparameters are **lr**, **eps** and **wd** (decoupled decay);
betas are fixed at (beta1, beta2) = (0.9, 0.99) and the clipping threshold at d = 1. Weight decay is decoupled and
applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...;
all states start at zero.

For a matrix parameter with gradient G (rows x cols; the rule is symmetric under transposition):

    S = G * G + eps                                    (eps added to every squared entry: Adafactor's eps1)
    m <- beta1 m + (1 - beta1) G
    r <- beta2 r + (1 - beta2) S 1                     (row sums, length rows)
    c <- beta2 c + (1 - beta2) 1^T S                   (column sums, length cols)
    V = r c^T / sum(r)
    U = (m / (1 - beta1^t)) / sqrt(V / (1 - beta2^t))  (entrywise)
    U <- U / max(1, RMS(U) / d)                        (RMS over all entries of U)

A convolution kernel (out, in, k, k) is treated as the matrix out x (in * k * k): rows are output channels, columns
are input channel and kernel position together. A vector parameter (biases, GroupNorm gains and biases) runs the same
rule as a 1 x n matrix, so V reduces to the per-entry EMA of g^2 + eps and the clip uses the vector's RMS.

What this variant is not: no relative step size (the lr is not multiplied by RMS(P) and has no time schedule), no
second eps (eps2), no decaying beta2 schedule (beta2 is the constant above, with bias correction), and the
momentum is applied before the normalisation (the clip acts on m_hat / sqrt(V_hat)).

### Axes

- `width` (n): the base channel count. Grows: the channels of every level (n at 8 x 8, 2n at 4 x 4), the sinusoidal
  timestep feature count (n), the time-embedding size (4n), every ResBlock's and attention block's channels, the
  FiLM linears' outputs (2 x the block's channels). Fixed: 8 GroupNorm groups everywhere (channels per group grow),
  2 attention heads (the head dimension is 2n / 2 = n and grows), 2 resolution levels, kernel sizes.
- `depth` (L): the number of ResBlocks in each of the four repeated sequences (`down.0.blocks`, `down.1.blocks`,
  `up.0.blocks`, `up.1.blocks`; at the 4 x 4 level each element is a ResBlock followed by an attention block). The
  merge ResBlocks, the middle blocks, the down / up sampling convs, the time MLP, the input and output convs do not
  repeat: there is one of each at every depth.
- Fixed along both axes: image 8 x 8 with 3 channels, timesteps in [0, 1000), batch size, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 noisy images (4 x 3 x 8 x 8)
  with their 4 integer timesteps; the loss averages the squared error over all 4 x 3 x 8 x 8 output entries.

### Knobs

None. Every scalar constant of the source keeps exactly the value the source computes at every size (the attention
scale 1 / sqrt(head_dim), the 1 in (1 + s), the GroupNorm eps, the sinusoid's period 10000), and residual additions
are unscaled. `_normal`'s std (1 / sqrt(fan_in)) and the zero / one inits are only the base inits: each parameter's
init std, lr, eps and weight decay may scale (a zero init stays zero).

### Parameters

n = width; "k x k" conv kernels are stored (out, in, k, k). Every `.bias` below is a vector of the layer's output size,
zero-initialised; every GroupNorm `.weight` (gain) is initialised to 1 and `.bias` to 0.

- `time_in.weight`: 4n x n; `time_in.bias`. `time_out.weight`: 4n x 4n; `time_out.bias`.
- `conv_in.weight`: n x 3 x 3 x 3; `conv_in.bias`.
- `down.0.blocks.*` (ResBlocks at n channels, 8 x 8): `norm1.weight`, `norm1.bias` (n); `conv1.weight` n x n x 3 x 3,
  `conv1.bias`; `emb.weight` 2n x 4n (FiLM scale and shift), `emb.bias`; `norm2.weight`, `norm2.bias` (n);
  `conv2.weight` n x n x 3 x 3 (zero init), `conv2.bias`.
- `down.0.downsample.conv.weight`: 2n x n x 3 x 3 (stride 2); `down.0.downsample.conv.bias`.
- `down.1.blocks.*.res.*` (ResBlocks at 2n channels, 4 x 4): `norm1` (2n), `conv1.weight` 2n x 2n x 3 x 3, `emb.weight`
  4n x 4n, `norm2` (2n), `conv2.weight` 2n x 2n x 3 x 3 (zero init), with their biases.
- `down.1.blocks.*.attn.*` (attention at 2n channels): `norm.weight`, `norm.bias` (2n); `q.weight`, `k.weight`,
  `v.weight`: 2n x 2n each, with `q.bias`, `k.bias`, `v.bias`; `proj_out.weight` 2n x 2n (zero init), `proj_out.bias`.
- `mid_res1.*`, `mid_res2.*`: ResBlocks at 2n channels (shapes as `down.1.blocks.*.res.*`). `mid_attn.*`: attention at
  2n channels (shapes as `down.1.blocks.*.attn.*`).
- `up.0.merge.*` (4 x 4 level, input 2n + 2n skip channels -> 2n): `norm1` (4n), `conv1.weight` 2n x 4n x 3 x 3,
  `emb.weight` 4n x 4n, `norm2` (2n), `conv2.weight` 2n x 2n x 3 x 3 (zero init), `skip.weight` 2n x 4n x 1 x 1, with
  their biases.
- `up.0.blocks.*.res.*`, `up.0.blocks.*.attn.*`: as `down.1.blocks.*.res.*` / `.attn.*`.
- `up.0.upsample.conv.weight`: n x 2n x 3 x 3; `up.0.upsample.conv.bias`.
- `up.1.merge.*` (8 x 8 level, input n + n skip channels -> n): `norm1` (2n), `conv1.weight` n x 2n x 3 x 3,
  `emb.weight` 2n x 4n, `norm2` (n), `conv2.weight` n x n x 3 x 3 (zero init), `skip.weight` n x 2n x 1 x 1, with their
  biases.
- `up.1.blocks.*`: as `down.0.blocks.*`.
- `out_norm.weight`, `out_norm.bias` (n); `out.weight` 3 x n x 3 x 3 (zero init); `out.bias` (3).

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8              # image side (pixels)
CHANNELS = 3
BATCH = 4
STEPS = 1000           # diffusion timesteps: t in [0, STEPS)
CHANNEL_MULT = (1, 2)  # channels per resolution level, in units of width; attention at the last (lowest) level
GROUPS = 8             # GroupNorm groups (fixed)
HEADS = 2              # attention heads (fixed); head channels = channels // HEADS
TIME_MULT = 4          # time-embedding size = TIME_MULT * width
MAX_PERIOD = 10000.0
GN_EPS = 1e-5


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


def group_norm(channels):
    return nn.GroupNorm(GROUPS, channels, eps=GN_EPS)


def timestep_features(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(MAX_PERIOD) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, channels, out_channels, emb_channels):
        super().__init__()
        self.norm1 = group_norm(channels)
        self.conv1 = nn.Conv2d(channels, out_channels, 3, padding=1)
        self.emb = nn.Linear(emb_channels, 2 * out_channels)
        self.norm2 = group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = None if channels == out_channels else nn.Conv2d(channels, out_channels, 1)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale)[:, :, None, None] + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return (x if self.skip is None else self.skip(x)) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = group_norm(channels)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x):
        b, c, height, width = x.shape
        tokens = self.norm(x).reshape(b, c, height * width).transpose(1, 2)        # (batch, pixels, channels)
        q, k, v = (f(tokens).view(b, height * width, HEADS, c // HEADS).transpose(1, 2)
                   for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v)                                 # softmax(q k^T / sqrt(head_dim)) v
        a = self.proj_out(a.transpose(1, 2).reshape(b, height * width, c))
        return x + a.transpose(1, 2).reshape(b, c, height, width)


class Downsample(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class AttnResBlock(nn.Module):
    def __init__(self, channels, emb_channels):
        super().__init__()
        self.res = ResBlock(channels, channels, emb_channels)
        self.attn = AttentionBlock(channels)

    def forward(self, x, emb):
        return self.attn(self.res(x, emb))


def level_block(channels, emb_channels, attention):
    return AttnResBlock(channels, emb_channels) if attention else ResBlock(channels, channels, emb_channels)


class DownLevel(nn.Module):
    def __init__(self, channels, out_channels, emb_channels, depth, attention):
        super().__init__()
        self.blocks = nn.ModuleList(level_block(channels, emb_channels, attention) for _ in range(depth))
        self.downsample = Downsample(channels, out_channels) if out_channels else None

    def forward(self, x, emb):
        for block in self.blocks:
            x = block(x, emb)
        return x, (x if self.downsample is None else self.downsample(x))


class UpLevel(nn.Module):
    def __init__(self, channels, skip_channels, out_channels, emb_channels, depth, attention):
        super().__init__()
        self.merge = ResBlock(channels + skip_channels, channels, emb_channels)
        self.blocks = nn.ModuleList(level_block(channels, emb_channels, attention) for _ in range(depth))
        self.upsample = Upsample(channels, out_channels) if out_channels else None

    def forward(self, x, skip, emb):
        x = self.merge(torch.cat([x, skip], dim=1), emb)
        for block in self.blocks:
            x = block(x, emb)
        return x if self.upsample is None else self.upsample(x)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.width = width
        emb_channels = TIME_MULT * width
        channels = [mult * width for mult in CHANNEL_MULT]
        last = len(channels) - 1
        self.time_in = nn.Linear(width, emb_channels)
        self.time_out = nn.Linear(emb_channels, emb_channels)
        self.conv_in = nn.Conv2d(CHANNELS, width, 3, padding=1)
        self.down = nn.ModuleList(
            DownLevel(ch, channels[level + 1] if level < last else None, emb_channels, depth, level == last)
            for level, ch in enumerate(channels))
        self.mid_res1 = ResBlock(channels[last], channels[last], emb_channels)
        self.mid_attn = AttentionBlock(channels[last])
        self.mid_res2 = ResBlock(channels[last], channels[last], emb_channels)
        self.up = nn.ModuleList(
            UpLevel(ch, ch, channels[level - 1] if level else None, emb_channels, depth, level == last)
            for level, ch in reversed(list(enumerate(channels))))
        self.out_norm = group_norm(width)
        self.out = nn.Conv2d(width, CHANNELS, 3, padding=1)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):            # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.weight[0].numel()))
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():                                            # zero-initialised output layers
            if isinstance(module, ResBlock):
                nn.init.zeros_(module.conv2.weight)
            elif isinstance(module, AttentionBlock):
                nn.init.zeros_(module.proj_out.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, timesteps):
        emb = self.time_out(F.silu(self.time_in(timestep_features(timesteps, self.width))))
        h, skips = self.conv_in(x), []
        for level in self.down:
            skip, h = level(h, emb)
            skips.append(skip)
        h = self.mid_res2(self.mid_attn(self.mid_res1(h, emb)), emb)
        for level in self.up:
            h = level(h, skips.pop(), emb)
        return self.out(F.silu(self.out_norm(h)))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    x0 = torch.randn(BATCH, CHANNELS, IMAGE, IMAGE)
    t = torch.randint(0, STEPS, (BATCH,))
    noise = torch.randn_like(x0)
    alpha_bar = torch.cos(t.float() / STEPS * math.pi / 2)[:, None, None, None] ** 2
    xt = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise
    pred = model(xt, t)
    assert pred.shape == x0.shape
    F.mse_loss(pred, noise).backward()
    for name, p in model.named_parameters():
        print(f"{name:40s} {tuple(p.shape)!s:18s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
```

# Claimed exponents

Every claimed exponent below is a cell with id `<parameter>:<coefficient>:<axis>` (use exactly that id in your
JSON). Axes: width (n), depth (L); base sizes width 32, depth 1: coefficient = base * (n/32)^w * (L/1)^d.
Coefficients: init_std (`zero` = zero init, `const` = the constant init of the source, kept), lr, eps_init (eps read
at the first optimizer steps from initialisation), eps_trained (eps once training has aligned things), wd (AdamW
convention). There are no knobs. Parameter names with `*` stand for every block of a repeated sequence. An entry
`not claimed` is not part of this claim; do not test it.

## time_in.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## time_in.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## time_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## time_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## conv_in.weight

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## conv_in.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## down.0.blocks.*.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.0.blocks.*.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.0.blocks.*.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## down.0.blocks.*.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.0.blocks.*.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## down.0.blocks.*.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.0.blocks.*.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.0.blocks.*.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.0.blocks.*.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 1 |

## down.0.blocks.*.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 1 |

## down.0.downsample.conv.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## down.0.downsample.conv.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 1/2 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.res.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## down.1.blocks.*.res.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.res.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## down.1.blocks.*.res.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.res.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 1 |

## down.1.blocks.*.res.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 1 |

## down.1.blocks.*.attn.norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.attn.norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.attn.q.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | -5/2 | -2 |
| eps_trained | not claimed | -2 |
| wd | 5/4 | 0 |

## down.1.blocks.*.attn.q.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1/4 | 0 |
| eps_init | -5/2 | -2 |
| eps_trained | not claimed | -2 |
| wd | 1/4 | 0 |

## down.1.blocks.*.attn.k.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | -5/2 | -2 |
| eps_trained | not claimed | -2 |
| wd | 5/4 | 0 |

## down.1.blocks.*.attn.k.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | not claimed |
| eps_init | not claimed | not claimed |
| eps_trained | not claimed | not claimed |
| wd | not claimed | not claimed |

## down.1.blocks.*.attn.v.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## down.1.blocks.*.attn.v.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## down.1.blocks.*.attn.proj_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 1 |

## down.1.blocks.*.attn.proj_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 1 |

## mid_res1.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res1.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res1.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_res1.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res1.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_res1.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res1.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res1.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res1.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_res1.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_attn.norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_attn.norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_attn.q.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | -5/2 | 0 |
| eps_trained | not claimed | 0 |
| wd | 5/4 | 0 |

## mid_attn.q.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1/4 | 0 |
| eps_init | -5/2 | 0 |
| eps_trained | not claimed | 0 |
| wd | 1/4 | 0 |

## mid_attn.k.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | -5/2 | 0 |
| eps_trained | not claimed | 0 |
| wd | 5/4 | 0 |

## mid_attn.k.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | not claimed |
| eps_init | not claimed | not claimed |
| eps_trained | not claimed | not claimed |
| wd | not claimed | not claimed |

## mid_attn.v.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_attn.v.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_attn.proj_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_attn.proj_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_res2.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_res2.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## mid_res2.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## mid_res2.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.0.merge.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.0.merge.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.0.merge.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.merge.skip.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.0.merge.skip.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.res.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## up.0.blocks.*.res.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.res.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## up.0.blocks.*.res.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.res.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 1 |

## up.0.blocks.*.res.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 1 |

## up.0.blocks.*.attn.norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.attn.norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.attn.q.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -5/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | -5/2 | -2 |
| eps_trained | not claimed | -2 |
| wd | 5/4 | 0 |

## up.0.blocks.*.attn.q.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1/4 | 0 |
| eps_init | -5/2 | -2 |
| eps_trained | not claimed | -2 |
| wd | 1/4 | 0 |

## up.0.blocks.*.attn.k.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | -5/2 | -2 |
| eps_trained | not claimed | -2 |
| wd | 5/4 | 0 |

## up.0.blocks.*.attn.k.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | not claimed |
| eps_init | not claimed | not claimed |
| eps_trained | not claimed | not claimed |
| wd | not claimed | not claimed |

## up.0.blocks.*.attn.v.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## up.0.blocks.*.attn.v.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.0.blocks.*.attn.proj_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 1 |

## up.0.blocks.*.attn.proj_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 1 |

## up.0.upsample.conv.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.0.upsample.conv.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.1.merge.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.1.merge.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.1.merge.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.merge.skip.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 0 |

## up.1.merge.skip.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## up.1.blocks.*.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.1.blocks.*.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.1.blocks.*.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## up.1.blocks.*.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.1.blocks.*.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 1 | 0 |

## up.1.blocks.*.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.1.blocks.*.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.1.blocks.*.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | -2 |
| eps_trained | -2 | -2 |
| wd | 0 | 0 |

## up.1.blocks.*.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 1 | 1 |

## up.1.blocks.*.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 1 |

## out_norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -2 | -1/2 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## out_norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -2 | 0 |
| eps_trained | -2 | 0 |
| wd | 0 | 0 |

## out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | 0 | 0 |
| eps_trained | 0 | 0 |
| wd | 1 | 0 |

## out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | 0 | 0 |
| eps_trained | 0 | 0 |
| wd | 0 | 0 |
