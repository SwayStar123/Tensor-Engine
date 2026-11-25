"""Roundoff told from a real difference by precision scaling: rounded to fewer bits, a difference between two
evaluations of one function that is roundoff grows like the unit roundoff; a real difference, or a discrete decision
(a tie broken differently), does not grow along that line (`explained`)."""
from __future__ import annotations

import math
from typing import Callable

import torch
from scipy.stats import chi2, norm
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

SEEDS = 8                   # emulated runs per precision
FINE, COARSE = 8, 20        # the significand bits the two emulated precisions lose
FALSE_REFUSAL = 1e-6        # each tail below: the chance roundoff falls outside it
INTEGERS = {2: torch.int16, 4: torch.int32, 8: torch.int64}     # a float's bit pattern by its size in bytes


def _rms_quantile(samples: int, upper: bool) -> float:
    """The `FALSE_REFUSAL` quantile of the root mean square of ``samples`` standard normals (chi over sqrt(k))."""
    q = chi2.isf(FALSE_REFUSAL, samples) if upper else chi2.ppf(FALSE_REFUSAL, samples)
    return math.sqrt(q / samples)


# log2 of the ratio of two SEEDS-sample RMS of one normal: within ±log2(hi / lo) (4.1 bits; the coarse precision's
# growth over the fine one is COARSE - FINE = 12 bits, a near tie's flip rate grows half that, an exact tie's none)
SCALING_BAND = math.log2(_rms_quantile(SEEDS, True) / _rms_quantile(SEEDS, False))
# a full-precision roundoff difference |z| sigma with |z| <= norm.isf(FALSE_REFUSAL / 2) (4.9), sigma estimated by the
# 2 * SEEDS pooled emulated runs, under-estimated by at most their lower quantile (0.30): 16.2 sigma-hat
WINDOW = norm.isf(FALSE_REFUSAL / 2) / _rms_quantile(2 * SEEDS, False)


class Emulated(TorchDispatchMode):
    """float64 arithmetic with ``lost`` significand bits fewer: every float64 result of an op reading a floating tensor,
    and every tensor an op writes in place or through ``out=``, stochastically rounded to 53 - ``lost`` bits (unbiased;
    a value on that grid is kept, so copies, indexing and other data movement stay exact). Not rounded: pure views,
    factories, results of ops reading no floating tensor (an integer tensor cast to float), complex tensors, and
    results in another floating dtype (a leaf computing in float32 on purpose): their rounding does not scale, so a
    difference they dominate is refused, not read as roundoff. Discrete decisions see the noise: a tie or near tie
    (top-k, argmax, a comparison) may break otherwise in each run; `explained` refuses what does not scale like
    roundoff rather than reading it. The noise has its own generators, the global RNG untouched."""

    def __init__(self, seed: int, lost: int):
        super().__init__()
        self.seed, self.lost = seed, lost
        self.generators: dict[torch.device, torch.Generator] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if not any(isinstance(t, torch.Tensor) and t.is_floating_point() for t in tree_leaves((args, kwargs))):
            return result
        written = [argument.name for argument in func._schema.arguments
                   if argument.alias_info is not None and argument.alias_info.is_write]
        if written:
            bound = dict(zip((argument.name for argument in func._schema.arguments), args)) | (kwargs or {})
            for tensor in tree_leaves([bound.get(name) for name in written]):
                if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float64:
                    tensor.copy_(self.rounded(tensor))
            return result
        if any(r.alias_info is not None for r in func._schema.returns):
            return result
        return tree_map(lambda value: self.rounded(value)
                        if isinstance(value, torch.Tensor) and value.dtype == torch.float64 else value, result)

    def rounded(self, value: torch.Tensor) -> torch.Tensor:
        """The magnitude's low ``lost`` bits dropped after adding a uniform draw below 2^lost (on the bit pattern:
        unbiased, a carry moves the binade)."""
        if value.numel() == 0:
            return value
        if value.device not in self.generators:
            self.generators[value.device] = torch.Generator(device=value.device).manual_seed(self.seed)
        pattern = value.contiguous().view(INTEGERS[value.element_size()])
        carry = torch.randint(0, 2 ** self.lost, value.shape, generator=self.generators[value.device],
                              dtype=pattern.dtype, device=value.device)
        rounded = ((pattern + carry) & ~(2 ** self.lost - 1)).view(value.dtype)
        return torch.where(torch.isfinite(value), rounded, value)


def emulated_gradients(run: Callable[[], list], projection: torch.Tensor, targets: list, seed: int,
                       lost: int) -> tuple:
    """The gradients of ``run()``'s outputs, flattened and projected on ``projection``, for ``targets`` under
    `Emulated` (None for a target they do not reach)."""
    with Emulated(seed, lost):
        output = torch.cat([value.reshape(-1) for value in run()]).to(projection.dtype)
        return torch.autograd.grad((output * projection).sum(), targets, allow_unused=True)


def explained(difference: torch.Tensor, fine: list[torch.Tensor], coarse: list[torch.Tensor]) -> torch.Tensor:
    """Entrywise: whether ``difference`` (two float64 evaluations) is roundoff, given the same difference in `SEEDS`
    runs `Emulated` at `FINE` and at `COARSE` bits lost. Roundoff grows from the fine to the coarse runs by
    2^(COARSE - FINE) within `SCALING_BAND`, and ``difference`` is within `WINDOW` of their pooled estimate of the
    float64 roundoff (emulated stochastic rounding's variance is at least nearest rounding's; a kernel's internal
    reduction rounds once in emulation, more often in float64, which this assumes covered). An estimate, not a bound:
    a real difference within `WINDOW` times the roundoff passes."""
    def rms(samples):
        return torch.stack(samples).square().mean(0).sqrt()

    growth = torch.log2(rms(coarse) / rms(fine)) - (COARSE - FINE)
    sigma = rms([sample / 2 ** FINE for sample in fine] + [sample / 2 ** COARSE for sample in coarse])
    return (growth.abs() <= SCALING_BAND) & (difference <= WINDOW * sigma)
