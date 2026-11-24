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

## Case: classic ResNet with training-mode BatchNorm (basic blocks), SGD with momentum

An image classifier in the classic (post-activation) ResNet style. A 3x3 stem convolution (3 -> n channels) is
followed by BatchNorm and ReLU, then three stages at n, 2n and 4n channels. Every residual block is a basic block:
3x3 conv -> BatchNorm -> ReLU -> 3x3 conv -> BatchNorm, added to the block's input (the identity, or at a
transition a 1x1 conv -> BatchNorm shortcut), then ReLU after the add. Stage 1 runs at stride 1 and n channels. Stages
2 and 3 each start with one transition block (its first conv and its 1x1 shortcut conv have stride 2 and double the
channels) followed by the stage's identical blocks. After the last stage: global average pool over the spatial
positions, then a linear head to 10 classes, cross-entropy loss. All convolutions are bias-free. Every BatchNorm is
in training mode: it normalises each channel with the mean and (biased) variance over all images and spatial
positions of the current batch (eps 1e-5), then applies its per-channel gain and shift. Running statistics are not
used in training.

Initialisation (as written in the source): convolutions normal with std sqrt(2 / (out_channels x k x k)); BatchNorm
gains 1 and shifts 0; the linear head's weight and bias uniform on +-1/sqrt(in_features).

### Optimizer

SGD with heavy-ball momentum, one parameter group per parameter tensor, each with its own `lr`, `momentum` (mu) and
`weight_decay` (wd). Per step, for each parameter P with minibatch gradient g (the mean over the batch's images):

    P   <- P * (1 - lr * wd)          (weight decay applied directly to the weight, before the step)
    buf <- mu * buf + g               (buf starts at 0; no dampening, no Nesterov)
    P   <- P - lr * buf

Weight decay does not enter the gradient or the momentum buffer: each step shrinks the weight by the factor
(1 - lr * wd), so lr * wd is the per-step relative shrink. There is no eps and no second moment.

### Axes

- `width` (n): the base channel count. Stage channels are n, 2n, 4n; the stem outputs n channels; the head reads 4n
  features. Fixed: 3 input channels, 10 classes, kernel sizes (3x3, 1x1 shortcuts), strides.
- `depth` (L): the number of identical (non-transition) basic blocks in each of the three stages. The stem, the two
  transition blocks and the head do not repeat. (Stage 1 thus has L blocks; stages 2 and 3 have 1 + L.)
- `batch` (B): the number of images per training step. BatchNorm's statistics are taken over the whole step's batch,
  so they are computed over B images (B x 64, B x 16 and B x 4 positions in the three stages).
- Fixed: image size 8 x 8 (stage resolutions 8 x 8, 4 x 4, 2 x 2), the dataset and the total number of training images
  processed over the run (see the training regime).
- Base sizes (where the user tunes): width 32, depth 1, batch 4. Training step shape: 4 x 3 x 8 x 8.

### Knobs

None. The source has no rescalable scalar constant: residual branches are added unscaled, and everything must be done
through each parameter's init scale, lr, wd and momentum.

### Parameters

- `conv1.weight`: stem conv, n x 3 x 3 x 3. `bn1.weight`, `bn1.bias`: stem BatchNorm gain and shift, n each.
- `stages.0.*.conv1.weight`, `stages.0.*.conv2.weight`: stage-1 block convs, n x n x 3 x 3 each;
  `stages.0.*.bn1.weight`, `stages.0.*.bn1.bias`, `stages.0.*.bn2.weight`, `stages.0.*.bn2.bias`: their BatchNorms,
  n each (`bn2` is the BatchNorm closing the residual branch).
- `transitions.0.conv1.weight`: 2n x n x 3 x 3 (stride 2); `transitions.0.conv2.weight`: 2n x 2n x 3 x 3;
  `transitions.0.bn1.*`, `transitions.0.bn2.*`: 2n each; `transitions.0.shortcut.0.weight`: 1x1 shortcut conv,
  2n x n x 1 x 1 (stride 2); `transitions.0.shortcut.1.weight`, `transitions.0.shortcut.1.bias`: its BatchNorm, 2n
  each.
- `stages.1.*.conv1.weight`, `stages.1.*.conv2.weight`: 2n x 2n x 3 x 3; `stages.1.*.bn1.*`, `stages.1.*.bn2.*`: 2n
  each.
- `transitions.1.*`: as `transitions.0.*` with n -> 2n, 2n -> 4n (convs 4n x 2n x 3 x 3, 4n x 4n x 3 x 3, shortcut
  4n x 2n x 1 x 1; BatchNorms 4n).
- `stages.2.*.conv1.weight`, `stages.2.*.conv2.weight`: 4n x 4n x 3 x 3; `stages.2.*.bn1.*`, `stages.2.*.bn2.*`: 4n
  each.
- `fc.weight`: head, 10 x 4n; `fc.bias`: 10.

### Training regime

- As the batch size B moves, the total number of training images processed over the run (epochs x dataset size) is
  held fixed, so the number of steps is proportional to 1 / B. The same dataset and loss are used at every batch
  size.
- Given facts of the task (not to be derived): at the base batch and at every batch size considered, training is
  noise-dominated: B stays below the critical batch size, the minibatch gradient's noise dominating its mean. The
  distance each parameter travels over the run is independent of B and of the run length. The run's mean gradient
  shrinks as (training length)^(-1/2) against a fixed per-example gradient noise, the two being of the same order at
  the base. Were the training length changed at a fixed batch size (it is not here), the transferred lr would carry a
  factor (training length)^(-1/2) relative to the noise-matched horizon.
- BatchNorm's coupling of the batch's examples is treated at leading order in B: the step's gradient is read as the
  mean of B per-example gradients, ignoring O(1/B) cross-example effects of the shared statistics.
- Coefficients along the batch axis: each parameter's `lr`, `wd` and `1 - momentum` (1 - mu) may depend on B.

# Model source (`model.py`)

```python
import math

import torch
from torch import nn
import torch.nn.functional as F

CHANNELS = 3
IMAGE = 8
CLASSES = 10
STAGE_MULTIPLIERS = (1, 2, 4)
STAGE_STRIDES = (1, 2, 2)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = conv3x3(cout, cout)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        identity = x if self.shortcut is None else self.shortcut(x)
        return F.relu(out + identity)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.conv1 = conv3x3(CHANNELS, width)
        self.bn1 = nn.BatchNorm2d(width)
        transitions, stages = [], []
        cin = width
        for multiplier, stride in zip(STAGE_MULTIPLIERS, STAGE_STRIDES):
            cout = width * multiplier
            if stride != 1 or cin != cout:
                transitions.append(BasicBlock(cin, cout, stride))
            stages.append(nn.Sequential(*[BasicBlock(cout, cout, 1) for _ in range(depth)]))
            cin = cout
        self.transitions = nn.ModuleList(transitions)
        self.stages = nn.ModuleList(stages)
        self.fc = nn.Linear(cin, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                nn.init.normal_(module.weight, 0.0, math.sqrt(2.0 / fan_out))
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                bound = 1.0 / math.sqrt(module.in_features)
                nn.init.uniform_(module.weight, -bound, bound)
                nn.init.uniform_(module.bias, -bound, bound)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.stages[0](x)
        for transition, stage in zip(self.transitions, self.stages[1:]):
            x = stage(transition(x))
        return self.fc(x.mean((2, 3)))


if __name__ == "__main__":
    model = Model(width=32, depth=2)
    images = torch.randn(4, CHANNELS, IMAGE, IMAGE)
    labels = torch.randint(0, CLASSES, (4,))
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    print(loss.item(), sum(p.numel() for p in model.parameters()))
```

# Claimed exponents

Each cell's id is `parameter:coefficient:axis`. Exponents are for `coefficient(P) = base(P) * (n/32)^width * (L/1)^depth * (B/4)^batch`.
Coefficients: `init_std` ("const" / "zero": the parameter keeps its constant / zero initial value; for `stages.k.*.bn2.weight` the exponents apply to its constant initial value), `lr`, `wd` (decoupled, `P <- P * (1 - lr * wd)`), `one_minus_beta1` (the exponent of 1 - momentum, i.e. 1 - mu). The optimizer has no eps. `stages.k.*` are the L identical blocks of stage k.

Cells not listed are outside this claim; keep the source's initialisation and a width-independent lr for them where a measurement needs them.

| id | exponent |
|---|---|
| conv1.weight:init_std:depth | 0 |
| conv1.weight:init_std:batch | 0 |
| conv1.weight:lr:depth | 0 |
| conv1.weight:lr:batch | 2 |
| conv1.weight:wd:depth | 0 |
| conv1.weight:wd:batch | -1 |
| conv1.weight:one_minus_beta1:width | 0 |
| conv1.weight:one_minus_beta1:depth | 0 |
| conv1.weight:one_minus_beta1:batch | 1 |
| bn1.weight:init_std:width | const |
| bn1.weight:init_std:depth | const |
| bn1.weight:init_std:batch | const |
| bn1.weight:lr:width | 1 |
| bn1.weight:lr:depth | 0 |
| bn1.weight:lr:batch | 2 |
| bn1.weight:wd:width | -1 |
| bn1.weight:wd:depth | 0 |
| bn1.weight:wd:batch | -1 |
| bn1.weight:one_minus_beta1:width | 0 |
| bn1.weight:one_minus_beta1:depth | 0 |
| bn1.weight:one_minus_beta1:batch | 1 |
| bn1.bias:init_std:width | zero |
| bn1.bias:init_std:depth | zero |
| bn1.bias:init_std:batch | zero |
| bn1.bias:lr:width | 1 |
| bn1.bias:lr:depth | 0 |
| bn1.bias:lr:batch | 2 |
| bn1.bias:wd:width | -1 |
| bn1.bias:wd:depth | 0 |
| bn1.bias:wd:batch | -1 |
| bn1.bias:one_minus_beta1:width | 0 |
| bn1.bias:one_minus_beta1:depth | 0 |
| bn1.bias:one_minus_beta1:batch | 1 |
| stages.0.*.conv1.weight:init_std:width | -1/2 |
| stages.0.*.conv1.weight:init_std:depth | 0 |
| stages.0.*.conv1.weight:init_std:batch | 0 |
| stages.0.*.conv1.weight:lr:width | 0 |
| stages.0.*.conv1.weight:lr:depth | 1 |
| stages.0.*.conv1.weight:lr:batch | 5/2 |
| stages.0.*.conv1.weight:wd:width | 0 |
| stages.0.*.conv1.weight:wd:depth | -1 |
| stages.0.*.conv1.weight:wd:batch | -1 |
| stages.0.*.conv1.weight:one_minus_beta1:width | 0 |
| stages.0.*.conv1.weight:one_minus_beta1:depth | 0 |
| stages.0.*.conv1.weight:one_minus_beta1:batch | 1 |
| stages.0.*.bn1.weight:init_std:width | const |
| stages.0.*.bn1.weight:init_std:depth | const |
| stages.0.*.bn1.weight:init_std:batch | const |
| stages.0.*.bn1.weight:lr:width | 1 |
| stages.0.*.bn1.weight:lr:depth | 1 |
| stages.0.*.bn1.weight:lr:batch | 2 |
| stages.0.*.bn1.weight:wd:width | -1 |
| stages.0.*.bn1.weight:wd:depth | -1 |
| stages.0.*.bn1.weight:wd:batch | -1 |
| stages.0.*.bn1.weight:one_minus_beta1:width | 0 |
| stages.0.*.bn1.weight:one_minus_beta1:depth | 0 |
| stages.0.*.bn1.weight:one_minus_beta1:batch | 1 |
| stages.0.*.bn1.bias:init_std:width | zero |
| stages.0.*.bn1.bias:init_std:depth | zero |
| stages.0.*.bn1.bias:init_std:batch | zero |
| stages.0.*.bn1.bias:lr:width | 1 |
| stages.0.*.bn1.bias:lr:depth | 1 |
| stages.0.*.bn1.bias:lr:batch | 2 |
| stages.0.*.bn1.bias:wd:width | -1 |
| stages.0.*.bn1.bias:wd:depth | -1 |
| stages.0.*.bn1.bias:wd:batch | -1 |
| stages.0.*.bn1.bias:one_minus_beta1:width | 0 |
| stages.0.*.bn1.bias:one_minus_beta1:depth | 0 |
| stages.0.*.bn1.bias:one_minus_beta1:batch | 1 |
| stages.0.*.conv2.weight:init_std:width | -1/2 |
| stages.0.*.conv2.weight:init_std:depth | 0 |
| stages.0.*.conv2.weight:init_std:batch | 0 |
| stages.0.*.conv2.weight:lr:width | 0 |
| stages.0.*.conv2.weight:lr:depth | 1 |
| stages.0.*.conv2.weight:lr:batch | 2 |
| stages.0.*.conv2.weight:wd:width | 0 |
| stages.0.*.conv2.weight:wd:depth | -1 |
| stages.0.*.conv2.weight:wd:batch | -1 |
| stages.0.*.conv2.weight:one_minus_beta1:width | 0 |
| stages.0.*.conv2.weight:one_minus_beta1:depth | 0 |
| stages.0.*.conv2.weight:one_minus_beta1:batch | 1 |
| stages.0.*.bn2.weight:init_std:width | 0 |
| stages.0.*.bn2.weight:init_std:depth | -1 |
| stages.0.*.bn2.weight:init_std:batch | 0 |
| stages.0.*.bn2.weight:lr:width | 1 |
| stages.0.*.bn2.weight:lr:depth | -1 |
| stages.0.*.bn2.weight:lr:batch | 2 |
| stages.0.*.bn2.weight:wd:width | -1 |
| stages.0.*.bn2.weight:wd:depth | 1 |
| stages.0.*.bn2.weight:wd:batch | -1 |
| stages.0.*.bn2.weight:one_minus_beta1:width | 0 |
| stages.0.*.bn2.weight:one_minus_beta1:depth | 0 |
| stages.0.*.bn2.weight:one_minus_beta1:batch | 1 |
| stages.0.*.bn2.bias:init_std:width | zero |
| stages.0.*.bn2.bias:init_std:depth | zero |
| stages.0.*.bn2.bias:init_std:batch | zero |
| stages.0.*.bn2.bias:lr:width | 1 |
| stages.0.*.bn2.bias:lr:depth | -1 |
| stages.0.*.bn2.bias:lr:batch | 2 |
| stages.0.*.bn2.bias:wd:width | -1 |
| stages.0.*.bn2.bias:wd:depth | 1 |
| stages.0.*.bn2.bias:wd:batch | -1 |
| stages.0.*.bn2.bias:one_minus_beta1:width | 0 |
| stages.0.*.bn2.bias:one_minus_beta1:depth | 0 |
| stages.0.*.bn2.bias:one_minus_beta1:batch | 1 |
| transitions.0.conv1.weight:init_std:width | -1/2 |
| transitions.0.conv1.weight:init_std:depth | 0 |
| transitions.0.conv1.weight:init_std:batch | 0 |
| transitions.0.conv1.weight:lr:width | 0 |
| transitions.0.conv1.weight:lr:depth | 0 |
| transitions.0.conv1.weight:lr:batch | 2 |
| transitions.0.conv1.weight:wd:width | 0 |
| transitions.0.conv1.weight:wd:depth | 0 |
| transitions.0.conv1.weight:wd:batch | -1 |
| transitions.0.conv1.weight:one_minus_beta1:width | 0 |
| transitions.0.conv1.weight:one_minus_beta1:depth | 0 |
| transitions.0.conv1.weight:one_minus_beta1:batch | 1 |
| transitions.0.bn1.weight:init_std:width | const |
| transitions.0.bn1.weight:init_std:depth | const |
| transitions.0.bn1.weight:init_std:batch | const |
| transitions.0.bn1.weight:lr:width | 1 |
| transitions.0.bn1.weight:lr:depth | 0 |
| transitions.0.bn1.weight:lr:batch | 2 |
| transitions.0.bn1.weight:wd:width | -1 |
| transitions.0.bn1.weight:wd:depth | 0 |
| transitions.0.bn1.weight:wd:batch | -1 |
| transitions.0.bn1.weight:one_minus_beta1:width | 0 |
| transitions.0.bn1.weight:one_minus_beta1:depth | 0 |
| transitions.0.bn1.weight:one_minus_beta1:batch | 1 |
| transitions.0.bn1.bias:init_std:width | zero |
| transitions.0.bn1.bias:init_std:depth | zero |
| transitions.0.bn1.bias:init_std:batch | zero |
| transitions.0.bn1.bias:lr:width | 1 |
| transitions.0.bn1.bias:lr:depth | 0 |
| transitions.0.bn1.bias:lr:batch | 2 |
| transitions.0.bn1.bias:wd:width | -1 |
| transitions.0.bn1.bias:wd:depth | 0 |
| transitions.0.bn1.bias:wd:batch | -1 |
| transitions.0.bn1.bias:one_minus_beta1:width | 0 |
| transitions.0.bn1.bias:one_minus_beta1:depth | 0 |
| transitions.0.bn1.bias:one_minus_beta1:batch | 1 |
| transitions.0.conv2.weight:init_std:width | -1/2 |
| transitions.0.conv2.weight:init_std:depth | 0 |
| transitions.0.conv2.weight:init_std:batch | 0 |
| transitions.0.conv2.weight:lr:width | 0 |
| transitions.0.conv2.weight:lr:depth | 0 |
| transitions.0.conv2.weight:lr:batch | 2 |
| transitions.0.conv2.weight:wd:width | 0 |
| transitions.0.conv2.weight:wd:depth | 0 |
| transitions.0.conv2.weight:wd:batch | -1/2 |
| transitions.0.conv2.weight:one_minus_beta1:width | 0 |
| transitions.0.conv2.weight:one_minus_beta1:depth | 0 |
| transitions.0.conv2.weight:one_minus_beta1:batch | 1 |
| transitions.0.bn2.weight:init_std:width | const |
| transitions.0.bn2.weight:init_std:depth | const |
| transitions.0.bn2.weight:init_std:batch | const |
| transitions.0.bn2.weight:lr:width | 1 |
| transitions.0.bn2.weight:lr:depth | 0 |
| transitions.0.bn2.weight:lr:batch | 2 |
| transitions.0.bn2.weight:wd:width | -1 |
| transitions.0.bn2.weight:wd:depth | 0 |
| transitions.0.bn2.weight:wd:batch | -1 |
| transitions.0.bn2.weight:one_minus_beta1:width | 0 |
| transitions.0.bn2.weight:one_minus_beta1:depth | 0 |
| transitions.0.bn2.weight:one_minus_beta1:batch | 1 |
| transitions.0.bn2.bias:init_std:width | zero |
| transitions.0.bn2.bias:init_std:depth | zero |
| transitions.0.bn2.bias:init_std:batch | zero |
| transitions.0.bn2.bias:lr:width | 1 |
| transitions.0.bn2.bias:lr:depth | 0 |
| transitions.0.bn2.bias:lr:batch | 2 |
| transitions.0.bn2.bias:wd:width | -1 |
| transitions.0.bn2.bias:wd:depth | 0 |
| transitions.0.bn2.bias:wd:batch | -1 |
| transitions.0.bn2.bias:one_minus_beta1:width | 0 |
| transitions.0.bn2.bias:one_minus_beta1:depth | 0 |
| transitions.0.bn2.bias:one_minus_beta1:batch | 1 |
| transitions.0.shortcut.0.weight:init_std:width | -1/2 |
| transitions.0.shortcut.0.weight:init_std:depth | 0 |
| transitions.0.shortcut.0.weight:init_std:batch | 0 |
| transitions.0.shortcut.0.weight:lr:width | 0 |
| transitions.0.shortcut.0.weight:lr:depth | 0 |
| transitions.0.shortcut.0.weight:lr:batch | 2 |
| transitions.0.shortcut.0.weight:wd:width | 0 |
| transitions.0.shortcut.0.weight:wd:depth | 0 |
| transitions.0.shortcut.0.weight:wd:batch | -1 |
| transitions.0.shortcut.0.weight:one_minus_beta1:width | 0 |
| transitions.0.shortcut.0.weight:one_minus_beta1:depth | 0 |
| transitions.0.shortcut.0.weight:one_minus_beta1:batch | 1 |
| transitions.0.shortcut.1.weight:init_std:width | const |
| transitions.0.shortcut.1.weight:init_std:depth | const |
| transitions.0.shortcut.1.weight:init_std:batch | const |
| transitions.0.shortcut.1.weight:lr:width | 1 |
| transitions.0.shortcut.1.weight:lr:depth | 0 |
| transitions.0.shortcut.1.weight:lr:batch | 2 |
| transitions.0.shortcut.1.weight:wd:width | -1 |
| transitions.0.shortcut.1.weight:wd:depth | 0 |
| transitions.0.shortcut.1.weight:wd:batch | -1 |
| transitions.0.shortcut.1.weight:one_minus_beta1:width | 0 |
| transitions.0.shortcut.1.weight:one_minus_beta1:depth | 0 |
| transitions.0.shortcut.1.weight:one_minus_beta1:batch | 1 |
| transitions.0.shortcut.1.bias:init_std:width | zero |
| transitions.0.shortcut.1.bias:init_std:depth | zero |
| transitions.0.shortcut.1.bias:init_std:batch | zero |
| transitions.0.shortcut.1.bias:lr:width | 1 |
| transitions.0.shortcut.1.bias:lr:depth | 0 |
| transitions.0.shortcut.1.bias:lr:batch | 2 |
| transitions.0.shortcut.1.bias:wd:width | -1 |
| transitions.0.shortcut.1.bias:wd:depth | 0 |
| transitions.0.shortcut.1.bias:wd:batch | -1 |
| transitions.0.shortcut.1.bias:one_minus_beta1:width | 0 |
| transitions.0.shortcut.1.bias:one_minus_beta1:depth | 0 |
| transitions.0.shortcut.1.bias:one_minus_beta1:batch | 1 |
| stages.1.*.conv1.weight:init_std:width | -1/2 |
| stages.1.*.conv1.weight:init_std:depth | 0 |
| stages.1.*.conv1.weight:init_std:batch | 0 |
| stages.1.*.conv1.weight:lr:width | 0 |
| stages.1.*.conv1.weight:lr:depth | 1 |
| stages.1.*.conv1.weight:lr:batch | 2 |
| stages.1.*.conv1.weight:wd:width | 0 |
| stages.1.*.conv1.weight:wd:depth | -1 |
| stages.1.*.conv1.weight:wd:batch | -1 |
| stages.1.*.conv1.weight:one_minus_beta1:width | 0 |
| stages.1.*.conv1.weight:one_minus_beta1:depth | 0 |
| stages.1.*.conv1.weight:one_minus_beta1:batch | 1 |
| stages.1.*.bn1.weight:init_std:width | const |
| stages.1.*.bn1.weight:init_std:depth | const |
| stages.1.*.bn1.weight:init_std:batch | const |
| stages.1.*.bn1.weight:lr:width | 1 |
| stages.1.*.bn1.weight:lr:depth | 1 |
| stages.1.*.bn1.weight:lr:batch | 2 |
| stages.1.*.bn1.weight:wd:width | -1 |
| stages.1.*.bn1.weight:wd:depth | -1 |
| stages.1.*.bn1.weight:wd:batch | -1 |
| stages.1.*.bn1.weight:one_minus_beta1:width | 0 |
| stages.1.*.bn1.weight:one_minus_beta1:depth | 0 |
| stages.1.*.bn1.weight:one_minus_beta1:batch | 1 |
| stages.1.*.bn1.bias:init_std:width | zero |
| stages.1.*.bn1.bias:init_std:depth | zero |
| stages.1.*.bn1.bias:init_std:batch | zero |
| stages.1.*.bn1.bias:lr:width | 1 |
| stages.1.*.bn1.bias:lr:depth | 1 |
| stages.1.*.bn1.bias:lr:batch | 2 |
| stages.1.*.bn1.bias:wd:width | -1 |
| stages.1.*.bn1.bias:wd:depth | -1 |
| stages.1.*.bn1.bias:wd:batch | -1 |
| stages.1.*.bn1.bias:one_minus_beta1:width | 0 |
| stages.1.*.bn1.bias:one_minus_beta1:depth | 0 |
| stages.1.*.bn1.bias:one_minus_beta1:batch | 1 |
| stages.1.*.conv2.weight:init_std:width | -1 |
| stages.1.*.conv2.weight:init_std:depth | 0 |
| stages.1.*.conv2.weight:init_std:batch | 0 |
| stages.1.*.conv2.weight:lr:width | 0 |
| stages.1.*.conv2.weight:lr:depth | 1 |
| stages.1.*.conv2.weight:lr:batch | 2 |
| stages.1.*.conv2.weight:wd:width | 0 |
| stages.1.*.conv2.weight:wd:depth | -1 |
| stages.1.*.conv2.weight:wd:batch | -1 |
| stages.1.*.conv2.weight:one_minus_beta1:width | 0 |
| stages.1.*.conv2.weight:one_minus_beta1:depth | 0 |
| stages.1.*.conv2.weight:one_minus_beta1:batch | 1 |
| stages.1.*.bn2.weight:init_std:width | 0 |
| stages.1.*.bn2.weight:init_std:depth | -1 |
| stages.1.*.bn2.weight:init_std:batch | 0 |
| stages.1.*.bn2.weight:lr:width | 1 |
| stages.1.*.bn2.weight:lr:depth | -1 |
| stages.1.*.bn2.weight:lr:batch | 2 |
| stages.1.*.bn2.weight:wd:width | -1 |
| stages.1.*.bn2.weight:wd:depth | 1 |
| stages.1.*.bn2.weight:wd:batch | -1 |
| stages.1.*.bn2.weight:one_minus_beta1:width | 0 |
| stages.1.*.bn2.weight:one_minus_beta1:depth | 0 |
| stages.1.*.bn2.weight:one_minus_beta1:batch | 1 |
| stages.1.*.bn2.bias:init_std:width | zero |
| stages.1.*.bn2.bias:init_std:depth | zero |
| stages.1.*.bn2.bias:init_std:batch | zero |
| stages.1.*.bn2.bias:lr:width | 1 |
| stages.1.*.bn2.bias:lr:depth | -1 |
| stages.1.*.bn2.bias:lr:batch | 2 |
| stages.1.*.bn2.bias:wd:width | -1 |
| stages.1.*.bn2.bias:wd:depth | 1 |
| stages.1.*.bn2.bias:wd:batch | -1 |
| stages.1.*.bn2.bias:one_minus_beta1:width | 0 |
| stages.1.*.bn2.bias:one_minus_beta1:depth | 0 |
| stages.1.*.bn2.bias:one_minus_beta1:batch | 1 |
| transitions.1.conv1.weight:init_std:width | -1/2 |
| transitions.1.conv1.weight:init_std:depth | 0 |
| transitions.1.conv1.weight:init_std:batch | 0 |
| transitions.1.conv1.weight:lr:width | 0 |
| transitions.1.conv1.weight:lr:depth | 0 |
| transitions.1.conv1.weight:lr:batch | 2 |
| transitions.1.conv1.weight:wd:width | 0 |
| transitions.1.conv1.weight:wd:depth | 0 |
| transitions.1.conv1.weight:wd:batch | -1 |
| transitions.1.conv1.weight:one_minus_beta1:width | 0 |
| transitions.1.conv1.weight:one_minus_beta1:depth | 0 |
| transitions.1.conv1.weight:one_minus_beta1:batch | 1 |
| transitions.1.bn1.weight:init_std:width | const |
| transitions.1.bn1.weight:init_std:depth | const |
| transitions.1.bn1.weight:init_std:batch | const |
| transitions.1.bn1.weight:lr:width | 1 |
| transitions.1.bn1.weight:lr:depth | 0 |
| transitions.1.bn1.weight:lr:batch | 2 |
| transitions.1.bn1.weight:wd:width | -1 |
| transitions.1.bn1.weight:wd:depth | 0 |
| transitions.1.bn1.weight:wd:batch | -1 |
| transitions.1.bn1.weight:one_minus_beta1:width | 0 |
| transitions.1.bn1.weight:one_minus_beta1:depth | 0 |
| transitions.1.bn1.weight:one_minus_beta1:batch | 1 |
| transitions.1.bn1.bias:init_std:width | zero |
| transitions.1.bn1.bias:init_std:depth | zero |
| transitions.1.bn1.bias:init_std:batch | zero |
| transitions.1.bn1.bias:lr:width | 1 |
| transitions.1.bn1.bias:lr:depth | 0 |
| transitions.1.bn1.bias:lr:batch | 2 |
| transitions.1.bn1.bias:wd:width | -1 |
| transitions.1.bn1.bias:wd:depth | 0 |
| transitions.1.bn1.bias:wd:batch | -1 |
| transitions.1.bn1.bias:one_minus_beta1:width | 0 |
| transitions.1.bn1.bias:one_minus_beta1:depth | 0 |
| transitions.1.bn1.bias:one_minus_beta1:batch | 1 |
| transitions.1.conv2.weight:init_std:width | -1/2 |
| transitions.1.conv2.weight:init_std:depth | 0 |
| transitions.1.conv2.weight:init_std:batch | 0 |
| transitions.1.conv2.weight:lr:width | 0 |
| transitions.1.conv2.weight:lr:depth | 0 |
| transitions.1.conv2.weight:lr:batch | 2 |
| transitions.1.conv2.weight:wd:width | 0 |
| transitions.1.conv2.weight:wd:depth | 0 |
| transitions.1.conv2.weight:wd:batch | -1 |
| transitions.1.conv2.weight:one_minus_beta1:width | 0 |
| transitions.1.conv2.weight:one_minus_beta1:depth | 0 |
| transitions.1.conv2.weight:one_minus_beta1:batch | 1 |
| transitions.1.bn2.weight:init_std:width | const |
| transitions.1.bn2.weight:init_std:depth | const |
| transitions.1.bn2.weight:init_std:batch | const |
| transitions.1.bn2.weight:lr:width | 1 |
| transitions.1.bn2.weight:lr:depth | 0 |
| transitions.1.bn2.weight:lr:batch | 2 |
| transitions.1.bn2.weight:wd:width | -1 |
| transitions.1.bn2.weight:wd:depth | 0 |
| transitions.1.bn2.weight:wd:batch | -1 |
| transitions.1.bn2.weight:one_minus_beta1:width | 0 |
| transitions.1.bn2.weight:one_minus_beta1:depth | 0 |
| transitions.1.bn2.weight:one_minus_beta1:batch | 1 |
| transitions.1.bn2.bias:init_std:width | zero |
| transitions.1.bn2.bias:init_std:depth | zero |
| transitions.1.bn2.bias:init_std:batch | zero |
| transitions.1.bn2.bias:lr:width | 1 |
| transitions.1.bn2.bias:lr:depth | 0 |
| transitions.1.bn2.bias:lr:batch | 2 |
| transitions.1.bn2.bias:wd:width | -1 |
| transitions.1.bn2.bias:wd:depth | 0 |
| transitions.1.bn2.bias:wd:batch | -1 |
| transitions.1.bn2.bias:one_minus_beta1:width | 0 |
| transitions.1.bn2.bias:one_minus_beta1:depth | 0 |
| transitions.1.bn2.bias:one_minus_beta1:batch | 1 |
| transitions.1.shortcut.0.weight:init_std:width | -1/2 |
| transitions.1.shortcut.0.weight:init_std:depth | 0 |
| transitions.1.shortcut.0.weight:init_std:batch | 0 |
| transitions.1.shortcut.0.weight:lr:width | 0 |
| transitions.1.shortcut.0.weight:lr:depth | 0 |
| transitions.1.shortcut.0.weight:lr:batch | 2 |
| transitions.1.shortcut.0.weight:wd:width | 0 |
| transitions.1.shortcut.0.weight:wd:depth | 0 |
| transitions.1.shortcut.0.weight:wd:batch | -1 |
| transitions.1.shortcut.0.weight:one_minus_beta1:width | 0 |
| transitions.1.shortcut.0.weight:one_minus_beta1:depth | 0 |
| transitions.1.shortcut.0.weight:one_minus_beta1:batch | 1 |
| transitions.1.shortcut.1.weight:init_std:width | const |
| transitions.1.shortcut.1.weight:init_std:depth | const |
| transitions.1.shortcut.1.weight:init_std:batch | const |
| transitions.1.shortcut.1.weight:lr:width | 1 |
| transitions.1.shortcut.1.weight:lr:depth | 0 |
| transitions.1.shortcut.1.weight:lr:batch | 2 |
| transitions.1.shortcut.1.weight:wd:width | -1 |
| transitions.1.shortcut.1.weight:wd:depth | 0 |
| transitions.1.shortcut.1.weight:wd:batch | -1 |
| transitions.1.shortcut.1.weight:one_minus_beta1:width | 0 |
| transitions.1.shortcut.1.weight:one_minus_beta1:depth | 0 |
| transitions.1.shortcut.1.weight:one_minus_beta1:batch | 1 |
| transitions.1.shortcut.1.bias:init_std:width | zero |
| transitions.1.shortcut.1.bias:init_std:depth | zero |
| transitions.1.shortcut.1.bias:init_std:batch | zero |
| transitions.1.shortcut.1.bias:lr:width | 1 |
| transitions.1.shortcut.1.bias:lr:depth | 0 |
| transitions.1.shortcut.1.bias:lr:batch | 2 |
| transitions.1.shortcut.1.bias:wd:width | -1 |
| transitions.1.shortcut.1.bias:wd:depth | 0 |
| transitions.1.shortcut.1.bias:wd:batch | -1 |
| transitions.1.shortcut.1.bias:one_minus_beta1:width | 0 |
| transitions.1.shortcut.1.bias:one_minus_beta1:depth | 0 |
| transitions.1.shortcut.1.bias:one_minus_beta1:batch | 1 |
| stages.2.*.conv1.weight:init_std:width | -1/2 |
| stages.2.*.conv1.weight:init_std:depth | 0 |
| stages.2.*.conv1.weight:init_std:batch | 0 |
| stages.2.*.conv1.weight:lr:width | 0 |
| stages.2.*.conv1.weight:lr:depth | 1 |
| stages.2.*.conv1.weight:lr:batch | 2 |
| stages.2.*.conv1.weight:wd:width | 0 |
| stages.2.*.conv1.weight:wd:depth | -1 |
| stages.2.*.conv1.weight:wd:batch | -1 |
| stages.2.*.conv1.weight:one_minus_beta1:width | 0 |
| stages.2.*.conv1.weight:one_minus_beta1:depth | 0 |
| stages.2.*.conv1.weight:one_minus_beta1:batch | 1 |
| stages.2.*.bn1.weight:init_std:width | const |
| stages.2.*.bn1.weight:init_std:depth | const |
| stages.2.*.bn1.weight:init_std:batch | const |
| stages.2.*.bn1.weight:lr:width | 1 |
| stages.2.*.bn1.weight:lr:depth | 1 |
| stages.2.*.bn1.weight:lr:batch | 2 |
| stages.2.*.bn1.weight:wd:width | -1 |
| stages.2.*.bn1.weight:wd:depth | -1 |
| stages.2.*.bn1.weight:wd:batch | -1 |
| stages.2.*.bn1.weight:one_minus_beta1:width | 0 |
| stages.2.*.bn1.weight:one_minus_beta1:depth | 0 |
| stages.2.*.bn1.weight:one_minus_beta1:batch | 1 |
| stages.2.*.bn1.bias:init_std:width | zero |
| stages.2.*.bn1.bias:init_std:depth | zero |
| stages.2.*.bn1.bias:init_std:batch | zero |
| stages.2.*.bn1.bias:lr:width | 1 |
| stages.2.*.bn1.bias:lr:depth | 1 |
| stages.2.*.bn1.bias:lr:batch | 2 |
| stages.2.*.bn1.bias:wd:width | -1 |
| stages.2.*.bn1.bias:wd:depth | -1 |
| stages.2.*.bn1.bias:wd:batch | -1 |
| stages.2.*.bn1.bias:one_minus_beta1:width | 0 |
| stages.2.*.bn1.bias:one_minus_beta1:depth | 0 |
| stages.2.*.bn1.bias:one_minus_beta1:batch | 1 |
| stages.2.*.conv2.weight:init_std:width | -1/2 |
| stages.2.*.conv2.weight:init_std:depth | 0 |
| stages.2.*.conv2.weight:init_std:batch | 0 |
| stages.2.*.conv2.weight:lr:width | 0 |
| stages.2.*.conv2.weight:lr:depth | 1 |
| stages.2.*.conv2.weight:lr:batch | 2 |
| stages.2.*.conv2.weight:wd:width | 0 |
| stages.2.*.conv2.weight:wd:depth | -1 |
| stages.2.*.conv2.weight:wd:batch | -1 |
| stages.2.*.conv2.weight:one_minus_beta1:width | 0 |
| stages.2.*.conv2.weight:one_minus_beta1:depth | 0 |
| stages.2.*.conv2.weight:one_minus_beta1:batch | 1 |
| stages.2.*.bn2.weight:init_std:width | 0 |
| stages.2.*.bn2.weight:init_std:depth | -1 |
| stages.2.*.bn2.weight:init_std:batch | 0 |
| stages.2.*.bn2.weight:lr:width | 1 |
| stages.2.*.bn2.weight:lr:depth | -1 |
| stages.2.*.bn2.weight:lr:batch | 2 |
| stages.2.*.bn2.weight:wd:width | -1 |
| stages.2.*.bn2.weight:wd:depth | 1 |
| stages.2.*.bn2.weight:wd:batch | -1 |
| stages.2.*.bn2.weight:one_minus_beta1:width | 0 |
| stages.2.*.bn2.weight:one_minus_beta1:depth | 0 |
| stages.2.*.bn2.weight:one_minus_beta1:batch | 1 |
| stages.2.*.bn2.bias:init_std:width | zero |
| stages.2.*.bn2.bias:init_std:depth | zero |
| stages.2.*.bn2.bias:init_std:batch | zero |
| stages.2.*.bn2.bias:lr:width | 1 |
| stages.2.*.bn2.bias:lr:depth | -1 |
| stages.2.*.bn2.bias:lr:batch | 2 |
| stages.2.*.bn2.bias:wd:width | -1 |
| stages.2.*.bn2.bias:wd:depth | 1 |
| stages.2.*.bn2.bias:wd:batch | -1 |
| stages.2.*.bn2.bias:one_minus_beta1:width | 0 |
| stages.2.*.bn2.bias:one_minus_beta1:depth | 0 |
| stages.2.*.bn2.bias:one_minus_beta1:batch | 1 |
| fc.weight:init_std:width | -1 |
| fc.weight:init_std:depth | 0 |
| fc.weight:init_std:batch | 0 |
| fc.weight:lr:width | -1 |
| fc.weight:lr:depth | 0 |
| fc.weight:lr:batch | 2 |
| fc.weight:wd:width | 1 |
| fc.weight:wd:depth | 0 |
| fc.weight:wd:batch | -1 |
| fc.weight:one_minus_beta1:width | 0 |
| fc.weight:one_minus_beta1:depth | 0 |
| fc.weight:one_minus_beta1:batch | 1 |
| fc.bias:init_std:width | 0 |
| fc.bias:init_std:depth | 0 |
| fc.bias:init_std:batch | 0 |
| fc.bias:lr:width | 0 |
| fc.bias:lr:depth | 0 |
| fc.bias:lr:batch | 2 |
| fc.bias:wd:width | 0 |
| fc.bias:wd:depth | 0 |
| fc.bias:wd:batch | -1 |
| fc.bias:one_minus_beta1:width | 0 |
| fc.bias:one_minus_beta1:depth | 0 |
| fc.bias:one_minus_beta1:batch | 1 |
