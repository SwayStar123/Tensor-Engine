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

## Case: a Mamba (selective state-space) language model

`Model(width, depth)` in model.py: token embedding, `depth` pre-norm residual blocks `h <- h + Mixer(RMSNorm(h))`, a
final RMSNorm and an untied linear head to the 16-token vocabulary. Each mixer:

- `in_proj` maps the width-n stream to 4n features, split into the scan input x (2n) and the gate z (2n);
- a depthwise causal convolution of x along the sequence (kernel 4, one weight row of 4 taps and a bias per
  channel; written as left zero-padding, windows of 4 positions and a weighted sum), then SiLU;
- the selective scan: a step size Δ = softplus(s) with s = `dt_proj(dt_in(x))` (a low-rank projection through
  n/16 features, with a bias), input-dependent B = `B_proj(x)` and C = `C_proj(x)` (4 state features each). Per channel
  c and state k, h_t = exp(-Δ_t) h_{t-1} + Δ_t B_t x_t, i.e. the zero-order-hold discretisation with the state
  matrix fixed at A = -1 (the code writes exp(-softplus(s)) as the identical sigmoid(-s)); the recurrence runs as an
  explicit loop over the 6 positions; y_t = Σ_k C_t,k h_t,k + D x_t with a learned per-channel D;
- y is gated by SiLU(z) and mapped back to width n by `out_proj`.

### Optimizer

`torch.optim.AdamW` with one parameter group per tensor. Each group has its own learning rate `lr`, epsilon `eps`
and decoupled weight decay `weight_decay` (update `P <- P * (1 - lr * wd)` then the Adam step
`P <- P - lr * m_hat / (sqrt(v_hat) + eps)`). The betas are fixed (e.g. 0.9, 0.95) and the same for every group.
The loss is the next-token cross-entropy averaged over the batch and the positions.

### Axes

- **width** n (base 32): the model width; the expanded channel count 2n and the step-size rank n/16 grow with it.
  Fixed: state size 4, convolution kernel 4, expansion factor 2, vocabulary 16, sequence length 6.
- **depth** L (base 1): the number of residual blocks; each block's parameters are separate.

One training step sees a batch of 2 sequences x 6 tokens; batch size, sequence length and step count stay fixed.

### Knobs

None: the source has no scalar multiplier to rescale. Every parameter keeps the source's forward pass; only its init
std, lr, eps and weight decay change.

### Parameters

- `embedding.weight`: 16 x n (vocabulary x width), init normal std 1.
- `blocks.*.norm.weight`: n, RMSNorm gain, init 1.
- `blocks.*.mixer.in_proj.weight`: 4n x n.
- `blocks.*.mixer.conv_weight`: 2n x 4 (the 4 taps of each channel's causal convolution).
- `blocks.*.mixer.conv_bias`: 2n, init 0.
- `blocks.*.mixer.dt_in.weight`: (n/16) x 2n.
- `blocks.*.mixer.dt_proj.weight`: 2n x (n/16).
- `blocks.*.mixer.dt_proj.bias`: 2n, init softplus^-1 of a log-uniform value in [0.001, 0.1].
- `blocks.*.mixer.B_proj.weight`: 4 x 2n.
- `blocks.*.mixer.C_proj.weight`: 4 x 2n.
- `blocks.*.mixer.D`: 2n, init 1.
- `blocks.*.mixer.out_proj.weight`: n x 2n.
- `norm_f.weight`: n, init 1.
- `head.weight`: 16 x n.

Matrices start normal with std fan_in^-1/2 (fan_in = the input features; 4 for `conv_weight`), as in the source.

# Model source (`model.py`)

```python
import math

import torch
from torch import nn
import torch.nn.functional as F

VOCAB = 16
SEQ = 6
BATCH = 2
D_STATE = 4
EXPAND = 2
D_CONV = 4
DT_DIV = 16
DT_MIN = 1e-3
DT_MAX = 1e-1
NORM_EPS = 1e-5


def normal_(weight, fan_in):
    nn.init.normal_(weight, mean=0.0, std=fan_in ** -0.5)


def states(v):
    return v.unsqueeze(-1).expand(-1, -1, -1, D_STATE)


class Mixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = EXPAND * width
        dt_rank = width // DT_DIV
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(inner, D_CONV))
        self.conv_bias = nn.Parameter(torch.empty(inner))
        self.dt_in = nn.Linear(inner, dt_rank, bias=False)
        self.B_proj = nn.Linear(inner, D_STATE, bias=False)
        self.C_proj = nn.Linear(inner, D_STATE, bias=False)
        self.dt_proj = nn.Linear(dt_rank, inner, bias=True)
        self.D = nn.Parameter(torch.empty(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

        normal_(self.in_proj.weight, width)
        normal_(self.conv_weight, D_CONV)
        nn.init.zeros_(self.conv_bias)
        for proj in (self.dt_in, self.B_proj, self.C_proj):
            normal_(proj.weight, inner)
        normal_(self.dt_proj.weight, dt_rank)
        with torch.no_grad():
            dt = torch.exp(torch.rand(inner) * (math.log(DT_MAX) - math.log(DT_MIN)) + math.log(DT_MIN))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.D.fill_(1.0)
        normal_(self.out_proj.weight, inner)

    def causal_conv(self, x):
        windows = F.pad(x, (0, 0, D_CONV - 1, 0)).unfold(1, D_CONV, 1)
        return (windows * self.conv_weight).sum(-1) + self.conv_bias

    def scan(self, decay, drive):
        h = drive[:, 0]
        hs = [h.unsqueeze(1)]
        for t in range(1, SEQ):
            h = decay[:, t] * h + drive[:, t]
            hs.append(h.unsqueeze(1))
        return torch.cat(hs, dim=1)

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.causal_conv(x))
        s = self.dt_proj(self.dt_in(x))
        delta = F.softplus(s)
        decay = states(torch.sigmoid(-s))
        drive = states(delta * x) * self.B_proj(x).unsqueeze(2)
        h = self.scan(decay, drive)
        y = (h * self.C_proj(x).unsqueeze(2)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z))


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
        self.embedding = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.norm_f = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, VOCAB, bias=False)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0)
        normal_(self.head.weight, width)

    def forward(self, tokens):
        h = self.embedding(tokens)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(tokens)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens.roll(-1, 1).reshape(-1))
    loss.backward()
    mixer = model.blocks[0].mixer
    with torch.no_grad():
        x, _ = mixer.in_proj(model.blocks[0].norm(model.embedding(tokens))).chunk(2, dim=-1)
        conv = F.conv1d(x.transpose(1, 2), mixer.conv_weight.unsqueeze(1), mixer.conv_bias, padding=D_CONV - 1,
                        groups=x.shape[-1])[:, :, :SEQ].transpose(1, 2)
        assert torch.allclose(conv, mixer.causal_conv(x), atol=1e-6)
        x = F.silu(conv)
        delta = F.softplus(mixer.dt_proj(mixer.dt_in(x)))
        B = mixer.B_proj(x)
        A = -torch.ones(x.shape[-1], D_STATE)
        h, ref = torch.zeros(BATCH, x.shape[-1], D_STATE), []
        for t in range(SEQ):
            h = torch.exp(delta[:, t].unsqueeze(-1) * A) * h + (delta[:, t] * x[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(1)
            ref.append(h)
        s = mixer.dt_proj(mixer.dt_in(x))
        got = mixer.scan(states(torch.sigmoid(-s)), states(delta * x) * B.unsqueeze(2))
        assert torch.allclose(got, torch.stack(ref, 1), atol=1e-6)
    print("loss", loss.item(), "params", sum(p.numel() for p in model.parameters()))
```

# Disputed cells

Exponents are of width n and depth L; a cell's value is the exponent along that axis.

## Linked group 1: eps along width on the scan-parameter path (dt_in, dt_proj weight and bias, B_proj, C_proj)

Disputed cells:

| cell id | A | B |
|---|---|---|
| `blocks.*.mixer.dt_in.weight|eps|width` | -2 | -1 |
| `blocks.*.mixer.dt_proj.weight|eps|width` | -2 | -1 |
| `blocks.*.mixer.dt_proj.bias|eps|width` | -2 | -1 |
| `blocks.*.mixer.B_proj.weight|eps|width` | -1 | 0 |
| `blocks.*.mixer.C_proj.weight|eps|width` | -1 | 0 |

B declared the eps width exponents of these five parameters an open family: its chosen value minus c, c in [0, 1] (B_proj, C_proj: 0 down to -1; dt_in, dt_proj.weight, dt_proj.bias: -1 down to -2); it chose c = 0.
B also declared open (agreeing cells, chosen members shown): the B_proj / C_proj init width exponent (any <= -1, chose -1), and a rescaling trade-off between dt_in and dt_proj.weight (width exponents of init, lr, wd shifted by +a / -a and eps by -a / +a; chose a = 0).

Context (all cells of these parameters; disputed ones marked):

| parameter | coefficient | A width | A depth | B width | B depth |
|---|---|---|---|---|---|
| `blocks.*.mixer.dt_in.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.mixer.dt_in.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.dt_in.weight` | eps | (disputed) -2 | -1 | (disputed) -1 | -1 |
| `blocks.*.mixer.dt_in.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.mixer.dt_proj.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.mixer.dt_proj.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.dt_proj.weight` | eps | (disputed) -2 | -1 | (disputed) -1 | -1 |
| `blocks.*.mixer.dt_proj.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.mixer.dt_proj.bias` | init_std | const init | const init | const init | const init |
| `blocks.*.mixer.dt_proj.bias` | lr | 0 | 0 | 0 | 0 |
| `blocks.*.mixer.dt_proj.bias` | eps | (disputed) -2 | -1 | (disputed) -1 | -1 |
| `blocks.*.mixer.dt_proj.bias` | wd | 0 | 0 | 0 | 0 |
| `blocks.*.mixer.B_proj.weight` | init_std | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.B_proj.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.B_proj.weight` | eps | (disputed) -1 | -1 | (disputed) 0 | -1 |
| `blocks.*.mixer.B_proj.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.mixer.C_proj.weight` | init_std | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.C_proj.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.C_proj.weight` | eps | (disputed) -1 | -1 | (disputed) 0 | -1 |
| `blocks.*.mixer.C_proj.weight` | wd | 1 | 0 | 1 | 0 |
