"""Declared deterministic buffer laws for width limits."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass(frozen=True)
class BufferFamily:
    """A joint empirical-law contract and its ordered coordinate quadrature ``sample(op, ctx)``.

    Samples must share the input features' coordinate order, including coupled profiles; independent
    resampling is invalid, and a sample holds one value per coordinate of the axes it covers. The stated law
    must converge jointly with those features. ``ctx`` need only provide ``size(dim)``. Modules declare
    families in ``tensor_engine_buffer_families``, keyed by their qualified buffer names; the frontend checks
    each against the recorded buffer at every traced size.
    """

    law: str
    sample: Callable = field(compare=False)    # the frontend checks its values against each buffer

    def __post_init__(self):
        if not self.law.strip() or not callable(self.sample):
            raise ValueError("a buffer family needs a stated joint law and a coordinate sampler")


@dataclass(frozen=True)
class RotaryFrequencies(BufferFamily):
    """The ordered RoPE family base**(-2*i/d): the left-Riemann grid of u ~ U[0, 1) at the virtual width n = d/2,
    so a functional with Lipschitz constant L in u has error at most L·ln(base)/(2n)."""

    law: str = field(init=False, compare=False)
    sample: Callable = field(init=False, compare=False)
    base: float = 10000.0

    def __post_init__(self):
        if not math.isfinite(self.base) or self.base <= 0:
            raise ValueError("a rotary frequency base must be finite and positive")
        object.__setattr__(self, "law", f"rotary frequencies {self.base}**(-u), u uniform on [0, 1), in pair order")
        object.__setattr__(self, "sample", self._sample)

    def _sample(self, op, ctx):
        if op.kind != "rope":
            raise ValueError("RotaryFrequencies requires a rotary position embedding op")
        width = ctx.size(op.attrs["over"])
        return self.base ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
