# Derive the hyperparameter scaling rules for this Vision Transformer

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of a small Vision Transformer (pre-norm, LayerNorm with bias, GELU MLP, mean pooling). Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
- **Model.** `ViT(width=n, n_layer=L, mlp_ratio=F)`, defaults otherwise: `head_dim=32`, `patch=4`, `image=32`, `channels=3`,
  `classes=10`. Reference point: n = 64, L = 1, F = 4.
- **Width n.** Grows: the model width, the number of heads n/32, the MLP hidden width F·n. Fixed: head_dim, the 64
  patches (positions), the patch size, the input channels, the classes.
- **Depth L.** The number of blocks; each block has two residual branches (attention, MLP), so the network has 2L
  residual branches.
- **Expansion F.** The MLP expansion ratio, independent of model width and depth.
- **Limit.** n, L and F → ∞, independently or together. Batch size, image size, number of steps and the data are
  fixed.
- **Training.** Supervised 10-class image classification: the cross-entropy of `model(x)` against the label. A training step sees a batch of 2 images (32×32, 3 channels).

## The optimizers
**Table 1 (report this first).** **Muon** on `blocks.*.fc1.weight`, `blocks.*.fc2.weight`, `blocks.*.proj.weight`, `blocks.*.qkv.weight` (the weights whose input and output sizes both grow with n). Each weight is viewed as a matrix: a linear weight as its stored (out × in) matrix (a fused weight is one matrix), a convolution kernel of shape (out, in, k, k) as the (out × in·k·k) matrix, so fan_out = out and fan_in = in·k·k. Nesterov momentum with β = 0.95: M ← β·M + G, N = G + β·M; then N is normalised as N / (‖N‖_F + ε) and orthogonalised by a fixed number of Newton–Schulz (quintic) iterations, O ≈ polar(N) (unit singular values); U = 0.2·√max(fan_out, fan_in)·O (update-RMS matching to 0.2 at full rank). **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε added to √v̂ outside the square root, as `torch.optim.AdamW`) on every other parameter: `blocks.*.fc1.bias`, `blocks.*.fc2.bias`, `blocks.*.ln_1.bias`, `blocks.*.ln_1.weight`, `blocks.*.ln_2.bias`, `blocks.*.ln_2.weight`, `blocks.*.proj.bias`, `blocks.*.qkv.bias`, `head.bias`, `head.weight`, `ln_f.bias`, `ln_f.weight`, `patch_embed.bias`, `patch_embed.weight`, `pos_embed.weight`. Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step).

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of n, L and F as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
- **ε**: Adam's ε (added to √v̂) for AdamW parameters and the Frobenius normalisation's ε for Muon parameters;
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
not a single monomial in n, L and F, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
"""A small Vision Transformer for 32x32 images (CIFAR-10): patch embedding by a strided convolution, a learned
position table, pre-norm blocks (multi-head self-attention, GELU MLP), final LayerNorm, mean pool over patches, linear
head. Widening adds heads at a fixed head size."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.n_head, self.head_dim, self.width = width // head_dim, head_dim, width
        self.ln_1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, mlp_ratio * width)
        self.fc2 = nn.Linear(mlp_ratio * width, width)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln_1(x)).split(self.width, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        return x + self.fc2(F.gelu(self.fc1(self.ln_2(x))))


class ViT(nn.Module):
    def __init__(self, width: int, n_layer: int = 4, head_dim: int = 32, patch: int = 4, image: int = 32,
                 channels: int = 3, classes: int = 10, mlp_ratio: int = 4):
        super().__init__()
        self.n_patches = (image // patch) ** 2
        self.patch_embed = nn.Conv2d(channels, width, patch, stride=patch)
        self.pos_embed = nn.Embedding(self.n_patches, width)
        self.blocks = nn.ModuleList([ViTBlock(width, head_dim, mlp_ratio) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        x = self.patch_embed(x)                                  # (B, width, h, w)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).transpose(1, 2)               # (B, patches, width)
        pos = torch.arange(0, H * W, device=x.device)
        x = x + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x).mean(dim=1))
```

End with the table(s), then the assumptions list.
