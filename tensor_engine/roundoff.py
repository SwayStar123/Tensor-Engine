"""Telling roundoff from a real difference by precision scaling: a difference between two evaluations of one function
that is roundoff grows like the unit roundoff when every op is rounded to fewer bits; a real difference does not.

`Emulated` runs a computation with every floating op's result (forward and backward, in-place writes included)
stochastically rounded to its dtype's precision less `LOST_BITS` bits. A difference ``d`` seen at full precision is
explained as roundoff when the same difference under emulation has grown at least 2^(LOST_BITS/2) times (`explained`):
roundoff predicts growth by 2^LOST_BITS, a real difference none, and the decision sits at their geometric mean, so
either prediction may be off by 2^(LOST_BITS/2) (stochastic against nearest rounding, a kernel's internal reductions
rounded once, the spread of one realisation) before the verdict changes. It is an estimate, not a bound: a real
difference within 2^(LOST_BITS/2) times the full-precision roundoff is accepted."""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

LOST_BITS = 16      # the emulated precision is 2^16 coarser; still linear for a gradient amplifying roundoff 1e8 times
SEEDS = 2           # emulated runs whose root mean square difference is compared
INTEGERS = {2: torch.int16, 4: torch.int32, 8: torch.int64}     # a float's bit pattern by its size in bytes


class Emulated(TorchDispatchMode):
    """Every floating result of an op reading a floating tensor, and every tensor an op writes in place, stochastically
    rounded to its dtype's mantissa bits less `LOST_BITS` (unbiased; a value already on that grid is kept, so copies,
    indexing and other data movement stay exact). Pure views and factories are left as they are; the noise has its own
    generators, the global RNG untouched."""

    def __init__(self, seed: int):
        super().__init__()
        self.seed = seed
        self.generators: dict[torch.device, torch.Generator] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if not any(isinstance(t, torch.Tensor) and t.is_floating_point() for t in tree_leaves((args, kwargs))):
            return result
        written = [argument.name for argument in func._schema.arguments
                   if argument.alias_info is not None and argument.alias_info.is_write]
        if written:
            bound = dict(zip((argument.name for argument in func._schema.arguments), args)) | (kwargs or {})
            for name in written:
                for tensor in tree_leaves(bound.get(name)):
                    if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                        tensor.copy_(self.rounded(tensor))
            return result
        if any(r.alias_info is not None for r in func._schema.returns):
            return result
        return torch.utils._pytree.tree_map(
            lambda value: self.rounded(value) if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value, result)

    def rounded(self, value: torch.Tensor) -> torch.Tensor:
        """Its magnitude's low `LOST_BITS` significand bits dropped after adding a uniform draw below 2^LOST_BITS in
        the last place (on the bit pattern: unbiased, a carry moves the binade)."""
        if value.numel() == 0:
            return value
        if -math.log2(torch.finfo(value.dtype).eps) <= LOST_BITS:
            raise ValueError(f"{value.dtype} has too few significand bits to lose {LOST_BITS}")
        if value.device not in self.generators:
            self.generators[value.device] = torch.Generator(device=value.device).manual_seed(self.seed)
        pattern = value.contiguous().view(INTEGERS[value.element_size()])
        carry = torch.randint(0, 2 ** LOST_BITS, value.shape, generator=self.generators[value.device],
                              dtype=pattern.dtype, device=value.device)
        rounded = ((pattern + carry) & ~(2 ** LOST_BITS - 1)).view(value.dtype)
        return torch.where(torch.isfinite(value), rounded, value)


def emulated_gradients(run: Callable[[], list], projection: torch.Tensor, targets: list, seed: int) -> tuple:
    """The gradients of ``run()``'s outputs, flattened and projected on ``projection``, for ``targets`` under
    `Emulated` (None for a target they do not reach)."""
    with Emulated(seed):
        output = torch.cat([value.reshape(-1) for value in run()]).to(projection.dtype)
        return torch.autograd.grad((output * projection).sum(), targets, allow_unused=True)


def explained(difference: torch.Tensor, emulated: list[torch.Tensor]) -> torch.Tensor:
    """Entrywise: whether ``difference`` (full precision) is roundoff, given the same difference in `SEEDS` emulated
    runs: their root mean square is at least 2^(LOST_BITS/2) times it."""
    grown = torch.stack(emulated).square().mean(0).sqrt()
    return grown >= 2 ** (LOST_BITS / 2) * difference
