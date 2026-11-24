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

## Case: variational autoencoder with residual MLP encoder and decoder

A Gaussian VAE on 16-dimensional continuous data. The encoder maps x (16 features) by a linear layer to the hidden
width, applies L pre-LayerNorm residual MLP blocks (h <- h + fc2(relu(fc1(LayerNorm(h)))), hidden size 2 x width), a
final LayerNorm, and two separate linear heads giving mu and a raw log-variance (4 latent dimensions each). The
log-variance is softly bounded, logvar = LOGVAR_BOUND * tanh(raw / LOGVAR_BOUND) with LOGVAR_BOUND = 5. The latent
sample is reparameterised, z = mu + exp(logvar / 2) * noise, where noise is a standard Gaussian draw (4 entries per
example) passed to the model as its second input. The decoder mirrors the encoder: a linear layer from the 4 latent
dimensions to the width, L residual blocks of the same form, a final LayerNorm and a linear readout to 16 features.
`forward(x, noise)` returns each example's loss, reconstruction MSE (mean over the 16 features) plus KL_WEIGHT (= 1)
times the KL divergence of N(mu, exp(logvar)) from N(0, I) (summed over the 4 latent dimensions); the training
objective is the mean of these per-example losses over the batch.

### Optimizer

Adam with decoupled weight decay (`torch.optim.AdamW`), one parameter group per parameter tensor, each with its own
`lr`, `eps`, `weight_decay` and `betas`. Per step, for each parameter P with minibatch gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

At the base sizes the betas are some fixed base values (e.g. (0.9, 0.999)); along batch size and training length each
group's 1 - beta1 and 1 - beta2 may be rescaled, and are coefficients of this case (`one_minus_beta1`,
`one_minus_beta2`). Along width and depth the betas stay at their base values.

### Axes

- `width` (n): the hidden size of encoder and decoder. Grows: the residual streams, every LayerNorm, the input layers'
  outputs, each block's fc1 / fc2 (hidden size 2n), the heads' and readout's input. Fixed: data dimension 16, latent
  dimension 4, the expansion factor 2.
- `depth` (L): the number of residual blocks in the encoder's stack and, equally, in the decoder's stack (both stacks
  have L blocks).
- `batch` (B): the number of examples per optimizer step.
- `duration` (D): the total number of training examples processed in the run (the run has D / B steps).
- Base sizes (where the user tunes): width 32, depth 1, batch 8, D = 8000 examples (1000 steps). Training step shape:
  x is 8 x 16 and noise is 8 x 4 (one fresh noise draw per example per step).

### Knobs

None. The source has no rescalable scalar: KL_WEIGHT, LOGVAR_BOUND, EXPANSION and the residual additions are fixed as
written; everything must be done through each parameter's init std, lr, eps, weight decay and betas. (INIT_STD is only
the base init; each parameter's init std is a coefficient.)

### Parameters

- `encoder.inp.weight`: n x 16; `encoder.inp.bias`: n.
- `encoder.blocks.*.norm.weight`, `encoder.blocks.*.norm.bias`: block LayerNorm gain and bias, n each.
- `encoder.blocks.*.fc1.weight`: 2n x n; `encoder.blocks.*.fc1.bias`: 2n.
- `encoder.blocks.*.fc2.weight`: n x 2n; `encoder.blocks.*.fc2.bias`: n.
- `encoder.norm.weight`, `encoder.norm.bias`: final encoder LayerNorm gain and bias, n each.
- `encoder.mu.weight`: 4 x n; `encoder.mu.bias`: 4.
- `encoder.logvar.weight`: 4 x n; `encoder.logvar.bias`: 4 (the raw log-variance head).
- `decoder.inp.weight`: n x 4; `decoder.inp.bias`: n.
- `decoder.blocks.*.norm.weight`, `decoder.blocks.*.norm.bias`: n each.
- `decoder.blocks.*.fc1.weight`: 2n x n; `decoder.blocks.*.fc1.bias`: 2n.
- `decoder.blocks.*.fc2.weight`: n x 2n; `decoder.blocks.*.fc2.bias`: n.
- `decoder.norm.weight`, `decoder.norm.bias`: final decoder LayerNorm gain and bias, n each.
- `decoder.out.weight`: 16 x n; `decoder.out.bias`: 16.

### Training regime

Take the following as given facts of the task:

- Each step averages the per-example losses of B independent examples; every parameter sees every example of the step.
  The quantity that grows with D is the number of examples processed; the data distribution, the noise law and the
  shape of the learning-rate schedule (as a function of the fraction of the run done) stay fixed.
- The base run and every transferred run are noise-dominated: the batch size stays below the critical batch size, i.e.
  per entry the minibatch gradient's noise dominates its mean. Quantitatively: the per-example gradient noise is
  fixed, the mean gradient scales as D^-1/2 (at each run's own D), and at the base point the ratio mean / per-example
  noise is 1/2; that the transferred run is on the same side is asserted, not checked.
- Transfer across B and D keeps the run's trajectory the same in normalised time (fraction of the run done): its
  deterministic drift and its diffusion both stay of fixed size, the optimizer's averaging memories and the weight
  decay act over a fixed fraction of the run, and the total distance each parameter travels over the run stays of
  fixed size.
- Adam's two averaging memories (beta1 and beta2) are both long: each is meant to span a fixed fraction of the run's
  steps, not a fixed number of steps or of examples.
- Training-length exponent, asserted: for each parameter, at fixed batch size, the tuned effective step (lr times the
  size of one normalised update, relative to the distance the parameter travels over the run) scales as D^-1/2.

# Model source (`model.py`)

```python
import torch
from torch import nn

DATA_DIM = 16
LATENT_DIM = 4
EXPANSION = 2
INIT_STD = 0.02
KL_WEIGHT = 1.0
LOGVAR_BOUND = 5.0


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, EXPANSION * width)
        self.fc2 = nn.Linear(EXPANSION * width, width)

    def forward(self, h):
        return h + self.fc2(torch.relu(self.fc1(self.norm(h))))


class Encoder(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp = nn.Linear(DATA_DIM, width)
        self.blocks = nn.ModuleList(ResBlock(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.mu = nn.Linear(width, LATENT_DIM)
        self.logvar = nn.Linear(width, LATENT_DIM)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.mu(h), self.logvar(h)


class Decoder(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp = nn.Linear(LATENT_DIM, width)
        self.blocks = nn.ModuleList(ResBlock(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, DATA_DIM)

    def forward(self, z):
        h = self.inp(z)
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h))


class VAE(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.encoder = Encoder(width, depth)
        self.decoder = Decoder(width, depth)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=INIT_STD)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x, noise):
        mu, raw_logvar = self.encoder(x)
        logvar = LOGVAR_BOUND * torch.tanh(raw_logvar / LOGVAR_BOUND)
        z = mu + torch.exp(0.5 * logvar) * noise
        recon = self.decoder(z)
        reconstruction = ((recon - x) ** 2).mean(-1)
        kl = -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)
        return reconstruction + KL_WEIGHT * kl


if __name__ == "__main__":
    torch.manual_seed(0)
    model = VAE(width=32, depth=2)
    x = torch.randn(8, DATA_DIM)
    loss = model(x, torch.randn(8, LATENT_DIM)).mean()
    loss.backward()
    print(f"loss {loss.item():.4f}, params {sum(p.numel() for p in model.parameters())}, "
          f"finite grads {all(torch.isfinite(p.grad).all() for p in model.parameters())}")
```

# Claimed exponents

Every claimed exponent below is a cell with id `<parameter>|<coefficient>|<axis>` (use exactly that id in your
JSON). Axes: width (n), depth (L), batch (B), duration (D); base sizes width 32, depth 1, batch 8, D = 8000.
Coefficients: init_std (`zero` = zero init, `const` = the constant init of the source, kept), lr, eps_init (eps
read at the first optimizer steps from initialisation), eps_trained (eps once training has aligned things), wd
(AdamW convention), one_minus_beta1, one_minus_beta2 (exponents of 1 - beta). There are no knobs.
An entry `not claimed` is not part of this claim; do not test it.

## encoder.inp.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | 0 | 0 | 0 | 0 |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.inp.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc1.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc1.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc2.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | -1 | 0 | 0 |
| lr | -1 | -1 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 1 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc2.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | -1 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.mu.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1 | 1/2 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | -1/2 | 0 | -1/2 | 0 |
| eps_trained | not claimed | 0 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.mu.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1/2 | 0 | -1/2 | 0 |
| eps_trained | not claimed | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.logvar.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.logvar.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 1/2 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.inp.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | 0 | 0 | 0 | 0 |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.inp.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc1.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc1.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc2.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | -1 | 0 | 0 |
| lr | -1 | -1 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 1 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc2.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | -1 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.out.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | 0 | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.out.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | 0 | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |
