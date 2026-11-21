# Derive the hyperparameter scaling rules for this convolutional classifier

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a small two-layer convolutional classifier with BatchNorm. Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `CNN(width=n)`, defaults otherwise: `classes=10`. Reference point: n = 32.
- **Width n.** Grows: the channels of the first convolution (n) and of the second (2n). Fixed: the 3×3 kernels, the
  8×8 spatial grid, the input channels, the classes.
- **Limit.** n → ∞. Batch size, image size, number of steps and the data are fixed. BatchNorm runs in training mode (batch statistics).
- **Training.** Supervised 10-class image classification: the cross-entropy of `model(x)` against the label. A training step sees a batch of 2 images (8×8, 3 channels).

## The optimizers
**Table 1 (report this first).** **Muon** on `conv2.weight` (the weights whose input and output sizes both grow with n). Each weight is viewed as a matrix: a linear weight as its stored (out × in) matrix (a fused weight is one matrix), a convolution kernel of shape (out, in, k, k) as the (out × in·k·k) matrix, so fan_out = out and fan_in = in·k·k. Nesterov momentum with β = 0.95: M ← β·M + G, N = G + β·M; then N is normalised as N / (‖N‖_F + ε) and orthogonalised by a fixed number of Newton–Schulz (quintic) iterations, O ≈ polar(N) (unit singular values); U = 0.2·√max(fan_out, fan_in)·O (update-RMS matching to 0.2 at full rank). **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε added to √v̂ outside the square root, as `torch.optim.AdamW`) on every other parameter: `bn1.bias`, `bn1.weight`, `bn2.bias`, `bn2.weight`, `conv1.bias`, `conv1.weight`, `conv2.bias`, `fc.bias`, `fc.weight`. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n as exact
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
not a single monomial in n, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""A small convolutional classifier: two 3x3 convolutions (widths n and 2n) with BatchNorm and ReLU, global average
pool, linear head."""
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    def __init__(self, width: int, classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, 2 * width, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(2 * width)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(2 * width, classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.fc(self.flat(self.pool(x)))
```

End with the table(s), then the assumptions list.
