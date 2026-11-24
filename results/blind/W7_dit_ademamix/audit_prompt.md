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

## Case: class-conditional Diffusion Transformer (DiT) with adaLN-Zero, trained with AdEMAMix

A DiT noise-prediction network on latent images. A strided convolution embeds 2 x 2 patches of the 4-channel 8 x 8
latent (16 tokens), and a fixed (not trained) 2-D sine-cosine position table is added. The conditioning vector c is the
sum of a timestep embedding (fixed sinusoidal features of the integer timestep, size 32, then Linear -> SiLU -> Linear)
and a class embedding (a learned table, one row per class). Then L blocks, each: c -> SiLU -> a linear layer giving six
per-example vectors (shift, scale and gate for the attention branch, and the same three for the MLP branch); the
stream x is updated as

    x <- x + gate_msa * Attention(LayerNorm(x) * (1 + scale_msa) + shift_msa)
    x <- x + gate_mlp * MLP(LayerNorm(x) * (1 + scale_mlp) + shift_mlp)

with LayerNorms that have no learnable gain or bias, multi-head self-attention (one fused q / k / v projection with
bias, softmax(q k^T / sqrt(head_dim)) v per head, an output projection with bias) and a GELU (tanh form) MLP of
hidden size 4 x width. A final layer applies the same modulation with its own shift and scale from c (a linear layer
on SiLU(c)), then a linear layer to the 2 x 2 x 4 = 16 noise values of each patch. The modulation linears of every
block and of the final layer, and the final linear, are initialised to exactly zero (weights and biases), so at
initialisation every residual branch is gated off and the output is zero ("adaLN-Zero"). The loss is the mean squared
error between the output and the noise that was added to the latent, in the same per-patch layout (`patchify`).

### Optimizer

AdEMAMix (Adam with an additional slow momentum added to the numerator), one parameter group per parameter tensor,
each with its own `lr`, `eps`, `weight_decay`, `beta1` and `beta2`. Per step t, for each parameter P with gradient g:

    m1 <- beta1 m1 + (1 - beta1) g          (fast momentum, bias-corrected below)
    m2 <- beta3 m2 + (1 - beta3) g          (slow momentum, not bias-corrected)
    v  <- beta2 v  + (1 - beta2) g^2
    P  <- P * (1 - lr * wd) - lr * (m1 / (1 - beta1^t) + alpha * m2) / (sqrt(v / (1 - beta2^t)) + eps)

with all states starting at zero, alpha = 5 fixed, and beta3 tied to beta1 by 1 - beta3 = (1 - beta1) / 1000 (so the
slow momentum always remembers 1000 times longer than the fast one; beta3 = 0.9999 at the base beta1 = 0.9). There is
no warmup schedule for alpha or beta3. Base betas: beta1 = 0.9, beta2 = 0.999. `pos_embed` is not trained
(requires_grad=False) and has no optimizer settings.

### Axes

The model is built as `Model(width=n, depth=L)` (heads = 2, the default).

- `width` (n): the hidden size, with the number of attention heads fixed at 2, so the head dimension is n / 2
  (attention uses softmax(q k^T / sqrt(head_dim)), as written in the source). Grows: the patch-embedding output
  channels, the position table's feature size, the timestep MLP's output and hidden size, the class-table rows' size,
  the stream, the q / k / v / output projections, the MLP (hidden 4n), and the modulation linears (inputs n, outputs
  6n per block and 2n in the final layer).
- `depth` (L): the number of DiT blocks.
- `batch` (B): the number of training examples (noised latents, each with its timestep and label) per step.
- `duration` (D): the total number of training examples processed in the run, D = B x (number of steps); the
  number of steps is D / B.
- Fixed: latent 4 x 8 x 8, patch 2 (16 tokens per example), 10 classes, sinusoidal timestep feature size 32, MLP
  ratio 4, output 16 values per patch, 2 heads.
- Base sizes (where the user tunes): width 32, depth 1, and the base batch size and run length. The training step's
  shape traced: a batch of 2 latents (2 x 4 x 8 x 8) with 2 timesteps and 2 labels, i.e. 32 tokens per step.

### Knobs

None. The source has no rescalable scalar constant: the attention scale is fixed at 1 / sqrt(head_dim), the residual
branches are added through the learned gates only, and the "1 +" of the modulation is fixed; everything must be done
through init std, lr, eps, wd and the betas.

### Training regime

Given facts of the task (assume them; they are not to be derived):

- Every parameter is used by every training example (no routing): each sees all B examples of a step and all D
  examples of the run.
- Noise-dominated training at both ends: on the base run and on every transferred run (any B, D, width, depth), the
  batch size stays below the critical batch size, i.e. per-step gradient noise dominates the mean gradient. The
  per-example gradient noise is fixed, the noise of a step's mean gradient scales as B^(-1/2), and the runs compared
  lie on the family where the mean gradient scales as D^(-1/2) (at the base point mean / noise = 1/2 per example).
  Each parameter's total movement over the run is held fixed (Theta(1)) as B and D change.
- Every momentum and second-moment average is on the "slow" memory class: its memory, counted in steps, is a fixed
  fraction of the run's number of steps (this holds for beta1 and beta2, and for beta3 through its tie to beta1).
- Duration exponent: at fixed batch size, the tuned learning rate of every parameter scales with the run length as
  D^(-1/2).
- Weight decay is the coefficient wd of the per-step factor (1 - lr * wd) shown above.

Coefficients of the case, in addition to init std / lr / eps / wd: `one_minus_beta1` (1 - beta1) and
`one_minus_beta2` (1 - beta2) for every trained parameter, as functions of width, depth, B and D (beta3 follows
beta1 by its fixed tie).

### Parameters

(n = width.)

- `x_embedder.weight`: patch-embedding convolution kernel, n x 4 x 2 x 2; `x_embedder.bias`: n.
- `pos_embed`: fixed sine-cosine position table, 1 x 16 x n (not trained).
- `t_embedder.mlp.0.weight`: timestep MLP input layer, n x 32; `t_embedder.mlp.0.bias`: n.
- `t_embedder.mlp.2.weight`: timestep MLP output layer, n x n; `t_embedder.mlp.2.bias`: n.
- `y_embedder.weight`: class embedding table, 10 x n.
- `blocks.*.adaLN_modulation.1.weight`: the block's modulation linear, 6n x n (zero init); `blocks.*.adaLN_modulation.1.bias`: 6n (zero init).
- `blocks.*.attn.mha.in_proj_weight`: fused q / k / v projection, 3n x n; `blocks.*.attn.mha.in_proj_bias`: 3n.
- `blocks.*.attn.mha.out_proj.weight`: attention output projection, n x n; `blocks.*.attn.mha.out_proj.bias`: n.
- `blocks.*.mlp.fc1.weight`: MLP input layer, 4n x n; `blocks.*.mlp.fc1.bias`: 4n.
- `blocks.*.mlp.fc2.weight`: MLP output layer, n x 4n; `blocks.*.mlp.fc2.bias`: n.
- `final_layer.adaLN_modulation.1.weight`: the final layer's modulation linear, 2n x n (zero init);
  `final_layer.adaLN_modulation.1.bias`: 2n (zero init).
- `final_layer.linear.weight`: output layer, 16 x n (zero init); `final_layer.linear.bias`: 16 (zero init).

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8              # latent side (pixels)
PATCH = 2              # patch side: (IMAGE // PATCH) ** 2 = 16 tokens
CHANNELS = 4           # latent channels (input and predicted noise)
CLASSES = 10           # class labels
FREQ = 32              # size of the sinusoidal timestep features
MAX_PERIOD = 10000     # longest period of the sinusoidal timestep features
DIFFUSION_STEPS = 1000 # timesteps are integers in [0, DIFFUSION_STEPS)
MLP_RATIO = 4          # MLP hidden size = MLP_RATIO * width
LN_EPS = 1e-6
BATCH = 2


def _xavier_uniform(weight):
    """Uniform(-a, a) with a = sqrt(6 / (fan_in + fan_out)), on the weight viewed as (out, in)."""
    w = weight.view(weight.shape[0], -1)
    bound = math.sqrt(6.0 / (w.shape[0] + w.shape[1]))
    with torch.no_grad():
        w.uniform_(-bound, bound)


def _sincos_1d(dim, pos):
    omega = torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = pos.reshape(-1).double()[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def sincos_2d(dim, grid_size):
    """Fixed 2-D sine-cosine position table, (grid_size ** 2, dim): half the features encode the column, half the row."""
    coords = torch.arange(grid_size, dtype=torch.float64)
    grid_w, grid_h = torch.meshgrid(coords, coords, indexing="xy")
    return torch.cat([_sincos_1d(dim // 2, grid_w), _sincos_1d(dim // 2, grid_h)], dim=1).float()


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(FREQ, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        half = FREQ // 2
        freqs = torch.exp(-math.log(MAX_PERIOD) * torch.arange(0, half, dtype=torch.float32) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Attention(nn.Module):
    """Multi-head self-attention: a fused q / k / v projection (in_proj_weight, 3 x width rows, with bias), per head
    softmax(q k^T / sqrt(head_dim)) v with head_dim = width / heads, and an output projection (out_proj, with bias)."""

    def __init__(self, width, heads):
        super().__init__()
        self.mha = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        return self.mha(x, x, x, need_weights=False)[0]


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_RATIO * width)
        self.fc2 = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class DiTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=LN_EPS)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=LN_EPS)
        self.mlp = Mlp(width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=LN_EPS)
        self.linear = nn.Linear(width, PATCH * PATCH * CHANNELS)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class Model(nn.Module):
    """Class-conditional DiT predicting the noise added to a latent image at timestep t."""

    def __init__(self, width=32, depth=1, heads=2):
        super().__init__()
        grid = IMAGE // PATCH
        self.x_embedder = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.t_embedder = TimestepEmbedder(width)
        self.y_embedder = nn.Embedding(CLASSES, width)
        self.pos_embed = nn.Parameter(sincos_2d(width, grid).unsqueeze(0), requires_grad=False)
        self.blocks = nn.ModuleList(DiTBlock(width, heads) for _ in range(depth))
        self.final_layer = FinalLayer(width)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                _xavier_uniform(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):          # the fused q / k / v projection, (3 width, width)
                _xavier_uniform(module.in_proj_weight)
                nn.init.zeros_(module.in_proj_bias)
        with torch.no_grad():
            self.y_embedder.weight.normal_(0.0, 0.02)
            self.t_embedder.mlp[0].weight.normal_(0.0, 0.02)
            self.t_embedder.mlp[2].weight.normal_(0.0, 0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def forward(self, x, t, y):
        """x: noised latent (B, CHANNELS, IMAGE, IMAGE); t: integer timesteps (B,); y: class labels (B,).
        Returns the predicted noise per patch, (B, tokens, PATCH * PATCH * CHANNELS), in `patchify`'s layout."""
        x = self.x_embedder(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        return self.final_layer(x, c)


def patchify(image):
    """(B, CHANNELS, IMAGE, IMAGE) -> (B, tokens, PATCH * PATCH * CHANNELS); token order row-major over the patch grid
    (as x_embedder's), each patch's values ordered (row in patch, column in patch, channel)."""
    g = IMAGE // PATCH
    x = image.reshape(image.shape[0], CHANNELS, g, PATCH, g, PATCH)
    return torch.einsum("nchpwq->nhwpqc", x).reshape(image.shape[0], g * g, PATCH * PATCH * CHANNELS)


def training_batch(batch=BATCH):
    """A noise-prediction training example: (x_t, t, y) and the target, the added noise in `patchify`'s layout."""
    x0 = torch.randn(batch, CHANNELS, IMAGE, IMAGE)
    noise = torch.randn_like(x0)
    t = torch.randint(0, DIFFUSION_STEPS, (batch,))
    alpha_bar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, DIFFUSION_STEPS), dim=0)    # linear beta schedule
    a = alpha_bar[t].view(-1, 1, 1, 1)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
    return (x_t, t, torch.randint(0, CLASSES, (batch,))), patchify(noise)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2, heads=2)
    for name, p in model.named_parameters():
        print(f"{name:40s} {tuple(p.shape)!s:14s} init std={p.detach().std().item():.4f} trained={p.requires_grad}")
    (x_t, t, y), target = training_batch()
    with torch.no_grad():                          # move off the zero init so every gradient is exercised
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    prediction = model(x_t, t, y)
    assert prediction.shape == target.shape
    F.mse_loss(prediction, target).backward()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in model.parameters() if p.requires_grad)
    print("loss", F.mse_loss(prediction, target).item())
```

# Claimed exponents

Each cell's id is `parameter:coefficient:axis` (one table row holds the four axis cells of one parameter and coefficient). Exponents are for `coefficient(P) = base(P) * (n/32)^width * (L/1)^depth * (B/B0)^batch * (D/D0)^duration`, with B0 and D0 the base batch size and run length.
Coefficients: `init_std` ("zero": the parameter is zero-initialised and keeps that init), `lr`, `eps_init` and `eps_trained` (the optimizer's eps under the two readings of criterion 4), `wd` (`P <- P * (1 - lr * wd)`), `one_minus_beta1` and `one_minus_beta2` (exponents of 1 - beta1 and 1 - beta2; beta3 follows beta1 by its fixed tie). `blocks.*` are the L identical blocks. `pos_embed` is not trained and has no cells.

| parameter | coefficient | width | depth | batch | duration |
|---|---|---|---|---|---|
| x_embedder.weight | init_std | 0 | 0 | 0 | 0 |
| x_embedder.weight | lr | 0 | 0 | 1/2 | -1/2 |
| x_embedder.weight | eps_init | -1 | 0 | -1/2 | 0 |
| x_embedder.weight | eps_trained | -1 | 0 | -1/2 | 0 |
| x_embedder.weight | wd | 0 | 0 | 1/2 | -1/2 |
| x_embedder.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| x_embedder.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| x_embedder.bias | init_std | zero | zero | zero | zero |
| x_embedder.bias | lr | 0 | 0 | 1/2 | -1/2 |
| x_embedder.bias | eps_init | -1 | 0 | -1/2 | 0 |
| x_embedder.bias | eps_trained | -1 | 0 | -1/2 | 0 |
| x_embedder.bias | wd | 0 | 0 | 1/2 | -1/2 |
| x_embedder.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| x_embedder.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.0.weight | init_std | 0 | 0 | 0 | 0 |
| t_embedder.mlp.0.weight | lr | 0 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.0.weight | eps_init | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.0.weight | eps_trained | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.0.weight | wd | 0 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.0.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.0.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.0.bias | init_std | zero | zero | zero | zero |
| t_embedder.mlp.0.bias | lr | 0 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.0.bias | eps_init | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.0.bias | eps_trained | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.0.bias | wd | 0 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.0.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.0.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.2.weight | init_std | -1/2 | 0 | 0 | 0 |
| t_embedder.mlp.2.weight | lr | -1 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.2.weight | eps_init | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.2.weight | eps_trained | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.2.weight | wd | 1 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.2.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.2.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.2.bias | init_std | zero | zero | zero | zero |
| t_embedder.mlp.2.bias | lr | 0 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.2.bias | eps_init | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.2.bias | eps_trained | -1 | 0 | -1/2 | 0 |
| t_embedder.mlp.2.bias | wd | 0 | 0 | 1/2 | -1/2 |
| t_embedder.mlp.2.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| t_embedder.mlp.2.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| y_embedder.weight | init_std | 0 | 1/2 | 0 | 0 |
| y_embedder.weight | lr | 0 | 0 | 1/2 | -1/2 |
| y_embedder.weight | eps_init | -1 | 0 | -1/2 | 0 |
| y_embedder.weight | eps_trained | -1 | 0 | -1/2 | 0 |
| y_embedder.weight | wd | 0 | 0 | 1/2 | -1/2 |
| y_embedder.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| y_embedder.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.adaLN_modulation.1.weight | init_std | zero | zero | zero | zero |
| blocks.*.adaLN_modulation.1.weight | lr | -1 | 0 | 1/2 | -1/2 |
| blocks.*.adaLN_modulation.1.weight | eps_init | -1 | -1 | -1/2 | 0 |
| blocks.*.adaLN_modulation.1.weight | eps_trained | -1 | -1 | -1/2 | 0 |
| blocks.*.adaLN_modulation.1.weight | wd | 1 | 0 | 1/2 | -1/2 |
| blocks.*.adaLN_modulation.1.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.adaLN_modulation.1.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.adaLN_modulation.1.bias | init_std | zero | zero | zero | zero |
| blocks.*.adaLN_modulation.1.bias | lr | 0 | 0 | 1/2 | -1/2 |
| blocks.*.adaLN_modulation.1.bias | eps_init | -1 | -1 | -1/2 | 0 |
| blocks.*.adaLN_modulation.1.bias | eps_trained | -1 | -1 | -1/2 | 0 |
| blocks.*.adaLN_modulation.1.bias | wd | 0 | 0 | 1/2 | -1/2 |
| blocks.*.adaLN_modulation.1.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.adaLN_modulation.1.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.in_proj_weight | init_std | -3/4 | 0 | 0 | 0 |
| blocks.*.attn.mha.in_proj_weight | lr | -5/4 | 0 | 1/2 | -1/2 |
| blocks.*.attn.mha.in_proj_weight | eps_init | -3/4 | -1 | -1/2 | 0 |
| blocks.*.attn.mha.in_proj_weight | eps_trained | -3/4 | -1 | -1/2 | 0 |
| blocks.*.attn.mha.in_proj_weight | wd | 5/4 | 0 | 1/2 | -1/2 |
| blocks.*.attn.mha.in_proj_weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.in_proj_weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.in_proj_bias | init_std | zero | zero | zero | zero |
| blocks.*.attn.mha.in_proj_bias | lr | -1/4 | 0 | 1/2 | -1/2 |
| blocks.*.attn.mha.in_proj_bias | eps_init | -3/4 | -1 | -1/2 | 0 |
| blocks.*.attn.mha.in_proj_bias | eps_trained | -3/4 | -1 | -1/2 | 0 |
| blocks.*.attn.mha.in_proj_bias | wd | 1/4 | 0 | 1/2 | -1/2 |
| blocks.*.attn.mha.in_proj_bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.in_proj_bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.out_proj.weight | init_std | -1/4 | -1 | 0 | 0 |
| blocks.*.attn.mha.out_proj.weight | lr | -3/4 | -1 | 1/2 | -1/2 |
| blocks.*.attn.mha.out_proj.weight | eps_init | -5/4 | 0 | -1/2 | 0 |
| blocks.*.attn.mha.out_proj.weight | eps_trained | -5/4 | 0 | -1/2 | 0 |
| blocks.*.attn.mha.out_proj.weight | wd | 3/4 | 1 | 1/2 | -1/2 |
| blocks.*.attn.mha.out_proj.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.out_proj.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.attn.mha.out_proj.bias | init_std | zero | zero | zero | zero |
| blocks.*.attn.mha.out_proj.bias | lr | 0 | -1 | 1/2 | -1/2 |
| blocks.*.attn.mha.out_proj.bias | eps_init | -1 | 0 | -1/2 | 0 |
| blocks.*.attn.mha.out_proj.bias | eps_trained | -1 | 0 | -1/2 | 0 |
| blocks.*.attn.mha.out_proj.bias | wd | 0 | 1 | 1/2 | -1/2 |
| blocks.*.attn.mha.out_proj.bias | one_minus_beta1 | 0 | 0 | 1 | -1/2 |
| blocks.*.attn.mha.out_proj.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc1.weight | init_std | -1/2 | 0 | 0 | 0 |
| blocks.*.mlp.fc1.weight | lr | -1 | 0 | 1/2 | -1/2 |
| blocks.*.mlp.fc1.weight | eps_init | -1 | -1 | -1/2 | 0 |
| blocks.*.mlp.fc1.weight | eps_trained | -1 | -1 | -1/2 | 0 |
| blocks.*.mlp.fc1.weight | wd | 1 | 0 | 1/2 | -1/2 |
| blocks.*.mlp.fc1.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc1.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc1.bias | init_std | zero | zero | zero | zero |
| blocks.*.mlp.fc1.bias | lr | 0 | 0 | 1/2 | -1/2 |
| blocks.*.mlp.fc1.bias | eps_init | -1 | -1 | -1/2 | 0 |
| blocks.*.mlp.fc1.bias | eps_trained | -1 | -1 | -1/2 | 0 |
| blocks.*.mlp.fc1.bias | wd | 0 | 0 | 1/2 | -1/2 |
| blocks.*.mlp.fc1.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc1.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc2.weight | init_std | -1/2 | -1 | 0 | 0 |
| blocks.*.mlp.fc2.weight | lr | -1 | -1 | 1/2 | -1/2 |
| blocks.*.mlp.fc2.weight | eps_init | -1 | 0 | -1/2 | 0 |
| blocks.*.mlp.fc2.weight | eps_trained | -1 | 0 | -1/2 | 0 |
| blocks.*.mlp.fc2.weight | wd | 1 | 1 | 1/2 | -1/2 |
| blocks.*.mlp.fc2.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc2.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc2.bias | init_std | zero | zero | zero | zero |
| blocks.*.mlp.fc2.bias | lr | 0 | -1 | 1/2 | -1/2 |
| blocks.*.mlp.fc2.bias | eps_init | -1 | 0 | -1/2 | 0 |
| blocks.*.mlp.fc2.bias | eps_trained | -1 | 0 | -1/2 | 0 |
| blocks.*.mlp.fc2.bias | wd | 0 | 1 | 1/2 | -1/2 |
| blocks.*.mlp.fc2.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| blocks.*.mlp.fc2.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| final_layer.adaLN_modulation.1.weight | init_std | zero | zero | zero | zero |
| final_layer.adaLN_modulation.1.weight | lr | -1 | 0 | 1/2 | -1/2 |
| final_layer.adaLN_modulation.1.weight | eps_init | -1 | 0 | -1/2 | 0 |
| final_layer.adaLN_modulation.1.weight | eps_trained | -1 | 0 | -1/2 | 0 |
| final_layer.adaLN_modulation.1.weight | wd | 1 | 0 | 1/2 | -1/2 |
| final_layer.adaLN_modulation.1.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| final_layer.adaLN_modulation.1.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| final_layer.adaLN_modulation.1.bias | init_std | zero | zero | zero | zero |
| final_layer.adaLN_modulation.1.bias | lr | 0 | 0 | 1/2 | -1/2 |
| final_layer.adaLN_modulation.1.bias | eps_init | -1 | 0 | -1/2 | 0 |
| final_layer.adaLN_modulation.1.bias | eps_trained | -1 | 0 | -1/2 | 0 |
| final_layer.adaLN_modulation.1.bias | wd | 0 | 0 | 1/2 | -1/2 |
| final_layer.adaLN_modulation.1.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| final_layer.adaLN_modulation.1.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
| final_layer.linear.weight | init_std | zero | zero | zero | zero |
| final_layer.linear.weight | lr | -1 | 0 | 1/2 | -1/2 |
| final_layer.linear.weight | eps_init | 0 | 0 | -1/2 | 0 |
| final_layer.linear.weight | eps_trained | 0 | 0 | -1/2 | 0 |
| final_layer.linear.weight | wd | 1 | 0 | 1/2 | -1/2 |
| final_layer.linear.weight | one_minus_beta1 | 0 | 0 | 1 | -1 |
| final_layer.linear.weight | one_minus_beta2 | 0 | 0 | 1 | -1 |
| final_layer.linear.bias | init_std | zero | zero | zero | zero |
| final_layer.linear.bias | lr | 0 | -1/2 | 1/2 | -1/2 |
| final_layer.linear.bias | eps_init | 0 | 0 | -1/2 | 0 |
| final_layer.linear.bias | eps_trained | 0 | 0 | -1/2 | 0 |
| final_layer.linear.bias | wd | 0 | 0 | 1/2 | -1/2 |
| final_layer.linear.bias | one_minus_beta1 | 0 | 0 | 1 | -1 |
| final_layer.linear.bias | one_minus_beta2 | 0 | 0 | 1 | -1 |
