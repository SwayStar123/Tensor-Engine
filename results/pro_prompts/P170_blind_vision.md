# Derive the hyperparameter scaling rules for this set of spatial-operation probe networks

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of three small convolutional probe networks, each isolating a spatial operation (2×2 max pooling, nearest-neighbour upsampling, patch extraction). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Models.** Three independent networks, `ProbeMaxPool(width=n)`, `ProbeUpsample(width=n)`, `ProbeUnfold(width=n)`; answer for each one separately (its own table per optimizer, parameters named as in its `named_parameters()`). Reference point: n = 32.
- **Width n.** Grows: the channels n
  of `stem`, `a` and `b` (3×3 kernels; `stem` is 3 → n, `a` and `b` n → n), the 4n inputs of `ProbeUnfold`'s `b`
  (n × 4n), the input of the head. Fixed: the 3 input channels, the 3×3 kernels, the 8×8 grid (4×4 after the pool,
  16×16 after the upsampling, 16 patches of 2×2 positions), the 10 classes.
- **Init.** PyTorch's defaults unless the source sets one: `nn.Embedding` N(0, 1); `nn.Linear` and convolution weights and biases uniform on ±1/√fan_in.
- **Limit.** n → ∞. Batch size, image size, number of steps and the data are fixed.
- **Training.** Supervised 10-class image classification: the cross-entropy of `model(x)` against the label. A training step sees a batch of 2 images (8×8, 3 channels).

## The optimizers
**Table 1 (report this first).** **AdamW** on every parameter: β1 = 0.9, β2 = 0.95, bias correction, and ε **added to √v̂, outside the square root**: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. Decoupled weight decay: every parameter has its own learning rate η and weight decay λ, W ← W − η·λ·W − η·U each step.

**Table 2.** **SGD with heavy-ball momentum** on every parameter: M ← β·M + G with β = 0.9, U = M (no normalisation, no ε). Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂) in Table 1; irrelevant in Table 2 (SGD has none);
- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.

**Table T (per network, Table 1's AdamW rules).** For every tensor marked `# [tN]` in the source (a line may mark
several), give the exponents of n of: (a) its typical entry RMS at init; (b) the typical entry RMS of the loss
gradient ∂ℓ/∂t at init (ℓ the training loss below); (c) the typical entry RMS of its change per training step during
training (from the first steps on) under your Table 1 rules. Name each row by its tag and the expression it marks.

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
"""Three small convolutional classifiers of 8x8 RGB images isolating a spatial operation. Each applies a 3x3 stem
convolution (3 -> n channels, `stem`), a 3x3 convolution `a` (n -> n), the operation under study, a hidden layer `b`, a
global average pool over the spatial positions and a linear head (10 classes). All 3x3 convolutions pad by 1 (the
spatial size is kept). ProbeMaxPool: 2x2 max pooling with stride 2 (8x8 -> 4x4), then `b` a 3x3 convolution.
ProbeUpsample: nearest-neighbour upsampling by 2 (8x8 -> 16x16: each entry copied into a 2x2 block), then `b` a 3x3
convolution. ProbeUnfold: the 2x2 patches (stride 2) of the n-channel map gathered into vectors of 4n entries (16 patch
positions), then `b` a linear map 4n -> n on each patch."""
import torch.nn as nn
import torch.nn.functional as F

CLASSES = 10


def conv(c_in: int, c_out: int) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 3, padding=1)


class ProbeMaxPool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem, self.a = conv(3, width), conv(width, width)
        self.pool = nn.MaxPool2d(2)
        self.b = conv(width, width)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, CLASSES))

    def forward(self, x):
        h = self.a(self.stem(x))                            # [t1]
        p = self.pool(h)                                    # [t2]
        return self.head(self.b(p))                         # b's output: [t3]


class ProbeUpsample(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem, self.a = conv(3, width), conv(width, width)
        self.b = conv(width, width)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, CLASSES))

    def forward(self, x):
        h = self.a(self.stem(x))                            # [t1]
        u = F.interpolate(h, scale_factor=2, mode="nearest")    # [t2]
        return self.head(self.b(u))                         # b's output: [t3]


class ProbeUnfold(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem, self.a = conv(3, width), conv(width, width)
        self.patches = nn.Unfold(kernel_size=2, stride=2)
        self.b = nn.Linear(4 * width, width)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = self.a(self.stem(x))                            # [t1]
        u = self.patches(h).transpose(1, 2)                 # [t2] (B, 16, 4n)
        return self.head(self.b(u).mean(dim=1))             # b's output: [t3]
```

End with the table(s), then the assumptions list.
