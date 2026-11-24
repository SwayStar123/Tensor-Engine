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

## Case: Mamba-2 (state-space duality) sequence regressor

A sequence-to-sequence regressor built from Mamba-2 blocks. Each example is a sequence of 8 positions with 3 continuous
input features; a linear encoder (with bias) maps each position to the residual stream of width n, then L pre-norm
residual blocks follow (h <- h + Mixer(RMSNorm(h))), then a final RMSNorm and a linear head (with bias) giving 2
regression targets per position. The loss is the mean squared error over every target of every position.

Each block's mixer (Mamba-2 / SSD, single group of B and C, state size N = 8):
- From the normed input u, five bias-free linear maps give z (2n channels), x (2n channels), B (N), C (N) and the
  per-head step logits (H = 2n / 16 heads, head size P = 16).
- x, B and C each go through their own depthwise causal convolution of kernel 4 (per channel: 4 taps and a bias,
  zero history before the first position), then SiLU.
- dt = sigmoid(step logits + dt_bias) per head; A = -exp(A_log) per head (a scalar per head).
- The state-space recurrence, per head h, per channel p of that head and per state index s, over positions t:
  state_t = exp(dt_t A) state_{t-1} + dt_t x_t B_t (state starts at zero), y_t = sum_s C_t[s] state_t[s].
  The decay exp(dt_t A) and the step dt_t are shared by the 16 channels of a head; B_t and C_t are shared by all
  channels. In the source the recurrence is written with each head's dt and decay copied to its 16 channels.
- Skip: y += D * x with one D per channel (2n of them).
- Gated output norm: RMSNorm(y * SiLU(z)) with a learned gain (2n), then a bias-free out_proj back to width n.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each with its own `lr`, `eps` and `weight_decay`;
betas fixed at (0.9, 0.999). Per step, for each parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

### Axes

- `width` (n): the residual stream width. Grows: the stream, the encoder's output, the inner width 2n (z, x, the
  convolution of x, D, the gated norm, out_proj's input), and the number of heads H = 2n / 16 (dt_proj's output,
  dt_bias, A_log). Fixed: the head size 16, the state size N = 8 (B_proj, C_proj, their convolutions), the kernel
  size 4, the 3 input features, the 2 targets.
- `depth` (L): the number of residual blocks.
- Fixed: sequence length 8, batch size, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 2 sequences of 8 positions
  (input 2 x 8 x 3), i.e. 16 positions per step.

### Knobs

None. The source has no rescalable scalar constant: the residual branches are added unscaled, A_INIT, DT_MIN / DT_MAX
and the norm eps are fixed; everything must be done through init std, lr, eps and wd.

### Parameters

- `encoder.weight`: n x 3; `encoder.bias`: n.
- `blocks.*.norm.weight`: pre-mixer RMSNorm gain, n.
- `blocks.*.mixer.z_proj.weight`: gate projection, 2n x n.
- `blocks.*.mixer.x_proj.weight`: input projection, 2n x n.
- `blocks.*.mixer.B_proj.weight`, `blocks.*.mixer.C_proj.weight`: state input / output projections, 8 x n each.
- `blocks.*.mixer.dt_proj.weight`: step projection, H x n (H = 2n / 16).
- `blocks.*.mixer.conv_x.weight`: depthwise causal convolution taps for x, 2n x 4; `blocks.*.mixer.conv_x.bias`: 2n.
- `blocks.*.mixer.conv_B.weight`, `blocks.*.mixer.conv_C.weight`: taps for B and C, 8 x 4 each;
  `blocks.*.mixer.conv_B.bias`, `blocks.*.mixer.conv_C.bias`: 8 each.
- `blocks.*.mixer.dt_bias`: per-head step bias, H (initialised so that dt starts log-uniform in [0.001, 0.1]).
- `blocks.*.mixer.A_log`: per-head log decay rate, H (initialised to log 4 in every head).
- `blocks.*.mixer.D`: per-channel skip, 2n (initialised to 1).
- `blocks.*.mixer.norm.weight`: gated output RMSNorm gain, 2n.
- `blocks.*.mixer.out_proj.weight`: output projection, n x 2n.
- `norm_f.weight`: final RMSNorm gain, n.
- `head.weight`: 2 x n; `head.bias`: 2.

# Model source (`model.py`)

```python
import math

import torch
from torch import nn
import torch.nn.functional as F

FEATURES = 3
TARGETS = 2
SEQ = 8
BATCH = 2
D_STATE = 8
HEADDIM = 16
EXPAND = 2
D_CONV = 4
DT_MIN = 1e-3
DT_MAX = 1e-1
A_INIT = 4.0
NORM_EPS = 1e-5


def normal_(weight, fan_in):
    nn.init.normal_(weight, mean=0.0, std=fan_in ** -0.5)


class CausalConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, D_CONV))
        self.bias = nn.Parameter(torch.zeros(channels))
        normal_(self.weight, D_CONV)

    def forward(self, x):
        windows = F.pad(x, (0, 0, D_CONV - 1, 0)).unfold(1, D_CONV, 1)
        return (windows * self.weight).sum(-1) + self.bias


class GatedRMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, y, z):
        return F.rms_norm(y * F.silu(z), (y.shape[-1],), self.weight, NORM_EPS)


class Mixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inner = EXPAND * width
        self.heads = self.inner // HEADDIM
        self.z_proj = nn.Linear(width, self.inner, bias=False)
        self.x_proj = nn.Linear(width, self.inner, bias=False)
        self.B_proj = nn.Linear(width, D_STATE, bias=False)
        self.C_proj = nn.Linear(width, D_STATE, bias=False)
        self.dt_proj = nn.Linear(width, self.heads, bias=False)
        self.conv_x = CausalConv(self.inner)
        self.conv_B = CausalConv(D_STATE)
        self.conv_C = CausalConv(D_STATE)
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.empty(self.inner))
        self.norm = GatedRMSNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)

        for proj in (self.z_proj, self.x_proj, self.B_proj, self.C_proj, self.dt_proj):
            normal_(proj.weight, width)
        with torch.no_grad():
            dt = torch.exp(torch.rand(self.heads) * (math.log(DT_MAX) - math.log(DT_MIN)) + math.log(DT_MIN))
            self.dt_bias.copy_(torch.log(dt) - torch.log1p(-dt))
            self.A_log.fill_(math.log(A_INIT))
            self.D.fill_(1.0)
        normal_(self.out_proj.weight, self.inner)

    def ssd(self, x, dt, A, B, C):
        decay = torch.exp(dt * A).repeat_interleave(HEADDIM, dim=-1).unsqueeze(-1).expand(-1, -1, -1, D_STATE)
        write = (dt.repeat_interleave(HEADDIM, dim=-1) * x).unsqueeze(-1)
        write = write * B.unsqueeze(2).expand(-1, -1, self.inner, -1)
        state = write[:, 0]
        states = state.unsqueeze(1)
        for i in range(1, SEQ):
            state = decay[:, i] * state + write[:, i]
            states = torch.cat([states, state.unsqueeze(1)], dim=1)
        return (states * C.unsqueeze(2)).sum(-1)

    def forward(self, u):
        z = self.z_proj(u)
        x = F.silu(self.conv_x(self.x_proj(u)))
        B = F.silu(self.conv_B(self.B_proj(u)))
        C = F.silu(self.conv_C(self.C_proj(u)))
        dt = torch.sigmoid(self.dt_proj(u) + self.dt_bias)
        A = -torch.exp(self.A_log)
        y = self.ssd(x, dt, A, B, C) + x * self.D
        return self.out_proj(self.norm(y, z))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mixer = Mixer(width)

    def forward(self, h):
        return h + self.mixer(self.norm(h))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.encoder = nn.Linear(FEATURES, width, bias=True)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.norm_f = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, TARGETS, bias=True)
        normal_(self.encoder.weight, FEATURES)
        nn.init.zeros_(self.encoder.bias)
        normal_(self.head.weight, width)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.encoder(x)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))


def ssd_quadratic(x, dt, A, B, C):
    """Reference: the same scan as one masked quadratic form (Mamba-2's SSD dual), for the smoke test."""
    cs = torch.cumsum(dt * A, dim=1).transpose(1, 2)
    seg = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    mask = torch.tril(torch.ones(SEQ, SEQ, dtype=torch.bool))
    L = torch.exp(seg.masked_fill(~mask, -torch.inf))
    return torch.einsum("bln,bsn,bhls,bsh,bshp->blhp", C, B, L, dt, x)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    x = torch.randn(BATCH, SEQ, FEATURES)
    target = torch.randn(BATCH, SEQ, TARGETS)
    loss = F.mse_loss(model(x), target)
    loss.backward()
    mixer = model.blocks[0].mixer
    with torch.no_grad():
        u = torch.randn(BATCH, SEQ, mixer.inner // EXPAND)
        def conv(mod, v):
            out = F.conv1d(v.transpose(1, 2), mod.weight.unsqueeze(1), mod.bias, padding=D_CONV - 1, groups=v.shape[-1])
            return F.silu(out[:, :, :SEQ].transpose(1, 2))

        xs = conv(mixer.conv_x, mixer.x_proj(u))
        assert torch.allclose(xs, F.silu(mixer.conv_x(mixer.x_proj(u))), atol=1e-6)
        B, C = conv(mixer.conv_B, mixer.B_proj(u)), conv(mixer.conv_C, mixer.C_proj(u))
        dt = torch.sigmoid(mixer.dt_proj(u) + mixer.dt_bias)
        A = -torch.exp(mixer.A_log)
        ref = ssd_quadratic(xs.reshape(BATCH, SEQ, mixer.heads, HEADDIM), dt, A, B, C).flatten(2)
        assert torch.allclose(mixer.ssd(xs, dt, A, B, C), ref, atol=1e-5)
    print("loss", loss.item(), "params", sum(p.numel() for p in model.parameters()))
```

# Claimed exponents

Each cell's id is `parameter:coefficient:axis`. Exponents are for `coefficient(P) = base(P) * (n/32)^width * (L/1)^depth`.
Coefficients: `init_std` ("const" / "zero": the parameter keeps its constant / zero initial value), `lr`, `eps_init` (eps relative to the quantity it is added to over the first steps from initialisation), `eps_trained` (eps relative to that quantity once training has aligned things), `wd` (decoupled, `P <- P * (1 - lr * wd)`). `blocks.*` are the L identical blocks.

Cells not listed are outside this claim; keep the source's initialisation and a width-independent lr for them where a measurement needs them.

| id | exponent |
|---|---|
| encoder.weight:init_std:width | 0 |
| encoder.weight:init_std:depth | 0 |
| encoder.weight:lr:width | 0 |
| encoder.weight:lr:depth | 0 |
| encoder.weight:eps_init:width | -1 |
| encoder.weight:eps_init:depth | 0 |
| encoder.weight:eps_trained:width | -1 |
| encoder.weight:eps_trained:depth | 0 |
| encoder.weight:wd:width | 0 |
| encoder.weight:wd:depth | 0 |
| encoder.bias:init_std:width | zero |
| encoder.bias:init_std:depth | zero |
| encoder.bias:lr:width | 0 |
| encoder.bias:lr:depth | 0 |
| encoder.bias:eps_init:width | -1 |
| encoder.bias:eps_init:depth | 0 |
| encoder.bias:eps_trained:width | -1 |
| encoder.bias:eps_trained:depth | 0 |
| encoder.bias:wd:width | 0 |
| encoder.bias:wd:depth | 0 |
| blocks.*.norm.weight:init_std:width | const |
| blocks.*.norm.weight:init_std:depth | const |
| blocks.*.norm.weight:lr:width | 0 |
| blocks.*.norm.weight:lr:depth | 0 |
| blocks.*.norm.weight:eps_init:width | -1 |
| blocks.*.norm.weight:eps_init:depth | -1 |
| blocks.*.norm.weight:eps_trained:width | -1 |
| blocks.*.norm.weight:eps_trained:depth | -1 |
| blocks.*.norm.weight:wd:width | 0 |
| blocks.*.norm.weight:wd:depth | 0 |
| blocks.*.mixer.z_proj.weight:init_std:width | -1/2 |
| blocks.*.mixer.z_proj.weight:init_std:depth | 0 |
| blocks.*.mixer.z_proj.weight:lr:width | -1 |
| blocks.*.mixer.z_proj.weight:lr:depth | 0 |
| blocks.*.mixer.z_proj.weight:eps_init:width | -1 |
| blocks.*.mixer.z_proj.weight:eps_init:depth | -1 |
| blocks.*.mixer.z_proj.weight:eps_trained:width | -1 |
| blocks.*.mixer.z_proj.weight:eps_trained:depth | -1 |
| blocks.*.mixer.z_proj.weight:wd:width | 1 |
| blocks.*.mixer.z_proj.weight:wd:depth | 0 |
| blocks.*.mixer.x_proj.weight:init_std:width | -1/2 |
| blocks.*.mixer.x_proj.weight:init_std:depth | 0 |
| blocks.*.mixer.x_proj.weight:lr:width | -1 |
| blocks.*.mixer.x_proj.weight:lr:depth | 0 |
| blocks.*.mixer.x_proj.weight:eps_init:width | -1 |
| blocks.*.mixer.x_proj.weight:eps_init:depth | -1 |
| blocks.*.mixer.x_proj.weight:eps_trained:width | -1 |
| blocks.*.mixer.x_proj.weight:eps_trained:depth | -1 |
| blocks.*.mixer.x_proj.weight:wd:width | 1 |
| blocks.*.mixer.x_proj.weight:wd:depth | 0 |
| blocks.*.mixer.conv_x.weight:init_std:width | 0 |
| blocks.*.mixer.conv_x.weight:init_std:depth | 0 |
| blocks.*.mixer.conv_x.weight:lr:width | 0 |
| blocks.*.mixer.conv_x.weight:lr:depth | 0 |
| blocks.*.mixer.conv_x.weight:eps_init:width | -1 |
| blocks.*.mixer.conv_x.weight:eps_init:depth | -1 |
| blocks.*.mixer.conv_x.weight:eps_trained:width | -1 |
| blocks.*.mixer.conv_x.weight:eps_trained:depth | -1 |
| blocks.*.mixer.conv_x.weight:wd:width | 0 |
| blocks.*.mixer.conv_x.weight:wd:depth | 0 |
| blocks.*.mixer.conv_x.bias:init_std:width | zero |
| blocks.*.mixer.conv_x.bias:init_std:depth | zero |
| blocks.*.mixer.conv_x.bias:lr:width | 0 |
| blocks.*.mixer.conv_x.bias:lr:depth | 0 |
| blocks.*.mixer.conv_x.bias:eps_init:width | -1 |
| blocks.*.mixer.conv_x.bias:eps_init:depth | -1 |
| blocks.*.mixer.conv_x.bias:eps_trained:width | -1 |
| blocks.*.mixer.conv_x.bias:eps_trained:depth | -3/2 |
| blocks.*.mixer.conv_x.bias:wd:width | 0 |
| blocks.*.mixer.conv_x.bias:wd:depth | 0 |
| blocks.*.mixer.B_proj.weight:init_std:depth | 0 |
| blocks.*.mixer.B_proj.weight:lr:width | -1 |
| blocks.*.mixer.B_proj.weight:lr:depth | 0 |
| blocks.*.mixer.B_proj.weight:eps_init:depth | -1 |
| blocks.*.mixer.B_proj.weight:eps_trained:depth | -1 |
| blocks.*.mixer.B_proj.weight:wd:width | 1 |
| blocks.*.mixer.B_proj.weight:wd:depth | 0 |
| blocks.*.mixer.conv_B.weight:init_std:width | 0 |
| blocks.*.mixer.conv_B.weight:init_std:depth | 0 |
| blocks.*.mixer.conv_B.weight:lr:width | 0 |
| blocks.*.mixer.conv_B.weight:lr:depth | 0 |
| blocks.*.mixer.conv_B.weight:eps_init:depth | -1 |
| blocks.*.mixer.conv_B.weight:eps_trained:depth | -1 |
| blocks.*.mixer.conv_B.weight:wd:width | 0 |
| blocks.*.mixer.conv_B.weight:wd:depth | 0 |
| blocks.*.mixer.conv_B.bias:init_std:width | zero |
| blocks.*.mixer.conv_B.bias:init_std:depth | zero |
| blocks.*.mixer.conv_B.bias:lr:width | 0 |
| blocks.*.mixer.conv_B.bias:lr:depth | 0 |
| blocks.*.mixer.conv_B.bias:eps_init:depth | -1 |
| blocks.*.mixer.conv_B.bias:eps_trained:depth | -1 |
| blocks.*.mixer.conv_B.bias:wd:width | 0 |
| blocks.*.mixer.conv_B.bias:wd:depth | 0 |
| blocks.*.mixer.C_proj.weight:init_std:depth | 0 |
| blocks.*.mixer.C_proj.weight:lr:width | -1 |
| blocks.*.mixer.C_proj.weight:lr:depth | 0 |
| blocks.*.mixer.C_proj.weight:eps_init:depth | -1 |
| blocks.*.mixer.C_proj.weight:eps_trained:depth | -1 |
| blocks.*.mixer.C_proj.weight:wd:width | 1 |
| blocks.*.mixer.C_proj.weight:wd:depth | 0 |
| blocks.*.mixer.conv_C.weight:init_std:width | 0 |
| blocks.*.mixer.conv_C.weight:init_std:depth | 0 |
| blocks.*.mixer.conv_C.weight:lr:width | 0 |
| blocks.*.mixer.conv_C.weight:lr:depth | 0 |
| blocks.*.mixer.conv_C.weight:eps_init:depth | -1 |
| blocks.*.mixer.conv_C.weight:eps_trained:depth | -1 |
| blocks.*.mixer.conv_C.weight:wd:width | 0 |
| blocks.*.mixer.conv_C.weight:wd:depth | 0 |
| blocks.*.mixer.conv_C.bias:init_std:width | zero |
| blocks.*.mixer.conv_C.bias:init_std:depth | zero |
| blocks.*.mixer.conv_C.bias:lr:width | 0 |
| blocks.*.mixer.conv_C.bias:lr:depth | 0 |
| blocks.*.mixer.conv_C.bias:eps_init:depth | -1 |
| blocks.*.mixer.conv_C.bias:eps_trained:depth | -1 |
| blocks.*.mixer.conv_C.bias:wd:width | 0 |
| blocks.*.mixer.conv_C.bias:wd:depth | 0 |
| blocks.*.mixer.dt_proj.weight:init_std:width | -1/2 |
| blocks.*.mixer.dt_proj.weight:init_std:depth | 0 |
| blocks.*.mixer.dt_proj.weight:lr:width | -1 |
| blocks.*.mixer.dt_proj.weight:lr:depth | 0 |
| blocks.*.mixer.dt_proj.weight:eps_init:depth | -1 |
| blocks.*.mixer.dt_proj.weight:eps_trained:depth | -1 |
| blocks.*.mixer.dt_proj.weight:wd:width | 1 |
| blocks.*.mixer.dt_proj.weight:wd:depth | 0 |
| blocks.*.mixer.dt_bias:init_std:width | 0 |
| blocks.*.mixer.dt_bias:init_std:depth | 0 |
| blocks.*.mixer.dt_bias:lr:width | 0 |
| blocks.*.mixer.dt_bias:lr:depth | 0 |
| blocks.*.mixer.dt_bias:eps_init:depth | -1 |
| blocks.*.mixer.dt_bias:eps_trained:depth | -1 |
| blocks.*.mixer.dt_bias:wd:width | 0 |
| blocks.*.mixer.dt_bias:wd:depth | 0 |
| blocks.*.mixer.A_log:init_std:width | const |
| blocks.*.mixer.A_log:init_std:depth | const |
| blocks.*.mixer.A_log:lr:width | 0 |
| blocks.*.mixer.A_log:lr:depth | 0 |
| blocks.*.mixer.A_log:eps_init:depth | -1 |
| blocks.*.mixer.A_log:eps_trained:depth | -1 |
| blocks.*.mixer.A_log:wd:width | 0 |
| blocks.*.mixer.A_log:wd:depth | 0 |
| blocks.*.mixer.D:init_std:width | const |
| blocks.*.mixer.D:init_std:depth | const |
| blocks.*.mixer.D:lr:width | 0 |
| blocks.*.mixer.D:lr:depth | 0 |
| blocks.*.mixer.D:eps_init:width | -1 |
| blocks.*.mixer.D:eps_init:depth | -1 |
| blocks.*.mixer.D:eps_trained:width | -1 |
| blocks.*.mixer.D:eps_trained:depth | -1 |
| blocks.*.mixer.D:wd:width | 0 |
| blocks.*.mixer.D:wd:depth | 0 |
| blocks.*.mixer.norm.weight:init_std:width | const |
| blocks.*.mixer.norm.weight:init_std:depth | const |
| blocks.*.mixer.norm.weight:lr:width | 0 |
| blocks.*.mixer.norm.weight:lr:depth | 0 |
| blocks.*.mixer.norm.weight:eps_init:width | -1 |
| blocks.*.mixer.norm.weight:eps_init:depth | -1 |
| blocks.*.mixer.norm.weight:eps_trained:width | -1 |
| blocks.*.mixer.norm.weight:eps_trained:depth | -1 |
| blocks.*.mixer.norm.weight:wd:width | 0 |
| blocks.*.mixer.norm.weight:wd:depth | 0 |
| blocks.*.mixer.out_proj.weight:init_std:width | -1/2 |
| blocks.*.mixer.out_proj.weight:init_std:depth | -1 |
| blocks.*.mixer.out_proj.weight:lr:width | -1 |
| blocks.*.mixer.out_proj.weight:lr:depth | -1 |
| blocks.*.mixer.out_proj.weight:eps_init:width | -1 |
| blocks.*.mixer.out_proj.weight:eps_init:depth | 0 |
| blocks.*.mixer.out_proj.weight:eps_trained:width | -1 |
| blocks.*.mixer.out_proj.weight:eps_trained:depth | 0 |
| blocks.*.mixer.out_proj.weight:wd:width | 1 |
| blocks.*.mixer.out_proj.weight:wd:depth | 1 |
| norm_f.weight:init_std:width | const |
| norm_f.weight:init_std:depth | const |
| norm_f.weight:lr:width | 0 |
| norm_f.weight:lr:depth | 0 |
| norm_f.weight:eps_init:width | -1 |
| norm_f.weight:eps_init:depth | 0 |
| norm_f.weight:eps_trained:width | -1 |
| norm_f.weight:eps_trained:depth | 0 |
| norm_f.weight:wd:width | 0 |
| norm_f.weight:wd:depth | 0 |
| head.weight:init_std:width | -1 |
| head.weight:init_std:depth | 1/2 |
| head.weight:lr:width | -1 |
| head.weight:lr:depth | 0 |
| head.weight:eps_init:width | 0 |
| head.weight:eps_init:depth | 0 |
| head.weight:eps_trained:width | 0 |
| head.weight:eps_trained:depth | 0 |
| head.weight:wd:width | 1 |
| head.weight:wd:depth | 0 |
| head.bias:init_std:width | zero |
| head.bias:init_std:depth | zero |
| head.bias:lr:width | 1/2 |
| head.bias:lr:depth | 0 |
| head.bias:eps_init:width | 0 |
| head.bias:eps_init:depth | 0 |
| head.bias:eps_trained:width | 0 |
| head.bias:eps_trained:depth | 0 |
| head.bias:wd:width | 0 |
| head.bias:wd:depth | 0 |
