# Derive the hyperparameter scaling rules for this pre-activation ResNet

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a small pre-activation ResNet (BatchNorm, ReLU, 3×3 convolutions at constant width). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `ResNet(width=n, n_layer=L)`, defaults otherwise: `classes=10`, `channels=3`. Reference point:
  n = 16, L = 1.
- **Width n.** Grows: the channel count of the stem and of every block. Fixed: the 3×3 kernels, the 16×16 spatial grid
  after the pool, the input channels, the classes.
- **Depth L.** The number of residual blocks (one residual branch each).
- **Limit.** n → ∞ and L → ∞, independently or together. Batch size, image size, number of steps and the data are
  fixed. BatchNorm runs in training mode (batch statistics).
- **Training.** Supervised 10-class image classification: the cross-entropy of `model(x)` against the label. A training step sees a batch of 2 images (32×32, 3 channels).

## The optimizers
**Table 1 (report this first).** **Muon** on `blocks.*.conv1.weight`, `blocks.*.conv2.weight` (the weights whose input and output sizes both grow with n). Each weight is viewed as a matrix: a linear weight as its stored (out × in) matrix (a fused weight is one matrix), a convolution kernel of shape (out, in, k, k) as the (out × in·k·k) matrix, so fan_out = out and fan_in = in·k·k. Nesterov momentum with β = 0.95: M ← β·M + G, N = G + β·M; then N is normalised as N / (‖N‖_F + ε) and orthogonalised by a fixed number of Newton–Schulz (quintic) iterations, O ≈ polar(N) (unit singular values); U = 0.2·√max(fan_out, fan_in)·O (update-RMS matching to 0.2 at full rank). **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε added to √v̂ outside the square root, as `torch.optim.AdamW`) on every other parameter: `blocks.*.bn1.bias`, `blocks.*.bn1.weight`, `blocks.*.bn2.bias`, `blocks.*.bn2.weight`, `bn_f.bias`, `bn_f.weight`, `head.bias`, `head.weight`, `stem.weight`. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n and L as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂) for parameters on an Adam-type update; for other updates, the ε of their
  normalisation if you think it matters, else say "irrelevant";
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in n and L, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""A small pre-activation ResNet for 32x32 images (CIFAR-10): stem convolution at full resolution, 2x2 average pool,
then a stack of pre-activation residual blocks x + conv(relu(bn(conv(relu(bn(x)))))) at constant width (He et al.
2016, "Identity Mappings"); final BN + ReLU, global average pool, linear head."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class PreActBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)

    def forward(self, x):
        return x + self.conv2(F.relu(self.bn2(self.conv1(F.relu(self.bn1(x))))))


class ResNet(nn.Module):
    def __init__(self, width: int, n_layer: int = 4, classes: int = 10, channels: int = 3):
        super().__init__()
        self.stem = nn.Conv2d(channels, width, 3, padding=1, bias=False)
        self.down = nn.AvgPool2d(2)
        self.blocks = nn.ModuleList([PreActBlock(width) for _ in range(n_layer)])
        self.bn_f = nn.BatchNorm2d(width)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        x = self.down(self.stem(x))
        for block in self.blocks:
            x = block(x)
        return self.head(self.flat(self.pool(F.relu(self.bn_f(x)))))
```

End with the table(s), then the assumptions list.
