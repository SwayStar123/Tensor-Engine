"""Roundoff told from a real difference by precision scaling: rounded to fewer bits, a difference between two
evaluations of one function that is roundoff grows like the unit roundoff; a real difference, or a discrete decision
(a tie broken differently), does not grow along that line (`explained`)."""
from __future__ import annotations

import math
from typing import Callable

import torch
from scipy.stats import chi2, f, norm
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

SEEDS = 8                   # emulated runs per precision
# the significand bits the two emulated precisions lose. Linear only while an entry's roundoff amplification A keeps
# A 2^-(53 - COARSE) << 1 (A = 1e8: 2^-6.4); past it the growth saturates and the entry is falsely refused
FINE, COARSE = 8, 20
PRECISIONS = (FINE, COARSE)
FALSE_REFUSAL = 1e-6        # the chance one `explained` call refuses roundoff (its entries together, Gaussian assumed)
INTEGERS = {2: torch.int16, 4: torch.int32, 8: torch.int64}     # a float's bit pattern by its size in bytes


class Emulated(TorchDispatchMode):
    """float64 with ``lost`` significand bits fewer: every float64 result of an op reading a floating tensor, and every
    tensor written in place or through ``out=``, stochastically rounded to 53 - ``lost`` bits (unbiased; grid values,
    so data movement, stay exact). Unrounded: views, factories, ops reading no floating tensor, complex tensors and
    other floating dtypes (a float32 leaf: its rounding does not scale, so a difference it dominates is refused).
    Ties see the noise and may break otherwise in each run (refused by `explained`). Own generators, global RNG
    untouched."""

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


def seeds(lost: int) -> range:
    """The seeds of the runs at ``lost`` bits: disjoint per precision, so the two RMS `band` compares are independent."""
    start = PRECISIONS.index(lost) * SEEDS
    return range(start, start + SEEDS)


def emulated_gradients(run: Callable[[], list], projection: torch.Tensor, targets: list, seed: int,
                       lost: int) -> tuple:
    """The gradients of ``run()``'s outputs, flattened and projected on ``projection``, for ``targets`` under
    `Emulated` (None for a target they do not reach)."""
    with Emulated(seed, lost):
        output = torch.cat([value.reshape(-1) for value in run()]).to(projection.dtype)
        return torch.autograd.grad((output * projection).sum(), targets, allow_unused=True)


def rms(samples: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(samples).square().mean(0).sqrt()


def growth(fine: list[torch.Tensor], coarse: list[torch.Tensor]) -> torch.Tensor:
    """log2 of the coarse runs' RMS difference over the fine ones', less roundoff's 2^(COARSE - FINE)."""
    return torch.log2(rms(coarse) / rms(fine)) - (COARSE - FINE)


def sigma(fine: list[torch.Tensor], coarse: list[torch.Tensor]) -> torch.Tensor:
    """The float64 roundoff's standard deviation estimated by all runs, each scaled back by its lost bits."""
    return rms([sample / 2 ** FINE for sample in fine] + [sample / 2 ** COARSE for sample in coarse])


def band(level: float) -> float:
    """The growth's two-sided ``level`` band: half log2 of the F(SEEDS, SEEDS) quantile (a ratio of two independent
    RMS^2, `seeds`)."""
    return 0.5 * math.log2(f.isf(level / 2, SEEDS, SEEDS))


def window(level: float) -> float:
    """The float64 difference allowed, in estimated sigmas: |z| at two-sided ``level / 2``, over the lower ``level / 2``
    quantile of the RMS of the pooled runs (chi over sqrt(k)), the sigma under-estimated at most by it."""
    samples = len(PRECISIONS) * SEEDS
    return norm.isf(level / 4) / math.sqrt(chi2.ppf(level / 2, samples) / samples)


def explained(difference: torch.Tensor, fine: list[torch.Tensor], coarse: list[torch.Tensor],
              examined: int) -> torch.Tensor:
    """Entrywise: whether ``difference`` (two float64 evaluations) is roundoff, given the same difference in `SEEDS`
    runs `Emulated` at `FINE` and at `COARSE` bits lost: its `growth` within `band` and ``difference`` within `window`
    times `sigma`, each at half of `FALSE_REFUSAL` / ``examined`` (Bonferroni over the entries this call decides).
    The levels assume Gaussian roundoff, least reliable for heavy-tailed amplified sums; stochastic rounding's variance
    is at least nearest rounding's, and a kernel's internal reductions (rounded once here, more often in float64) are
    taken as covered. An exact tie is a false refusal. An estimate, not a bound: a real difference within the window
    of sigma, itself estimated from the possibly contaminated runs, passes."""
    level = FALSE_REFUSAL / examined
    return (growth(fine, coarse).abs() <= band(level / 2)) & (difference <= window(level / 2) * sigma(fine, coarse))
