"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

from typing import Mapping

import torch

from .parameterize import Rule


def multipliers(rules: Mapping[str, Rule], ratios: Mapping[str, float]) -> dict[str, float]:
    """Forward multiplier per parameter; the model must use ``multiplier * W`` in its forward."""
    return {name: r.multiplier.value(ratios) for name, r in rules.items()}


@torch.no_grad()
def init_(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
          base_std: float | Mapping[str, float] = 1.0) -> None:
    """Gaussian init with engine-scaled std. ``base_std`` may be per-parameter."""
    for name, p in params.items():
        if rules[name].init_std is None:
            p.zero_()
            continue
        std = base_std[name] if isinstance(base_std, Mapping) else base_std
        p.normal_(0.0, std * rules[name].init_std.value(ratios))


def param_groups(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
                 base_lr: float, base_eps: float | None = None) -> list[dict]:
    """One optimizer param group per parameter with scaled lr (and eps, for Adam-like optimizers)."""
    groups = []
    for name, p in params.items():
        r = rules[name]
        group = {"params": [p], "name": name, "lr": base_lr * r.lr.value(ratios)}
        if base_eps is not None and r.eps is not None:
            group["eps"] = base_eps * r.eps.value(ratios)
        groups.append(group)
    return groups
