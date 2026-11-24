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
