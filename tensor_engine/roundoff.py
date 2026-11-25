"""Monte Carlo arithmetic (Parker 1997) at the working precision: every floating op computed from floating operands,
forward and backward, has its result moved by a random rounding-sized error, so the spread of repeated runs estimates
the roundoff a computation accumulates, its amplification by the computation's conditioning included."""
from __future__ import annotations

import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map


class MonteCarloArithmetic(TorchDispatchMode):
    """Results of ops reading a floating tensor moved by ξ ulp, ξ ~ U(-1, 1) drawn from its own generator (the global
    RNG untouched) and rounded to nearest: one ulp either way with probability 1/4 each, an error of a rounding's size.
    Views, in-place results, factories and non-finite values are left as they are."""

    def __init__(self, seed: int):
        super().__init__()
        self.generator = torch.Generator().manual_seed(seed)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if any(r.alias_info is not None for r in func._schema.returns) or not any(
                isinstance(t, torch.Tensor) and t.is_floating_point() for t in tree_leaves((args, kwargs))):
            return result
        return tree_map(self.perturbed, result)

    def perturbed(self, value):
        if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.numel() == 0:
            return value
        magnitude = value.abs()
        ulp = torch.nextafter(magnitude, torch.full_like(magnitude, math.inf)) - magnitude
        noise = torch.rand(value.shape, generator=self.generator, dtype=value.dtype).to(value.device)
        return torch.where(torch.isfinite(ulp), value + ulp * (2 * noise - 1), value)
