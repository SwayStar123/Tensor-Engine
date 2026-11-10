"""Declared deterministic buffer laws for width limits (torch is imported where a sample is drawn)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class BufferFamily:
    """A joint empirical-law contract and its ordered coordinate quadrature ``sample(op, ctx)``.

    Samples must share the input features' coordinate order, including coupled profiles; independent
    resampling is invalid, and a sample holds one value per coordinate of the axes it covers. The stated law
    must converge jointly with those features. ``ctx`` provides ``size(dim)`` and, for families over runtime
    positions, ``runtime_size(name, axis)`` (None where there is no run). Modules declare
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
        import torch
        return self.base ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)


@dataclass(frozen=True)
class AlibiSlopes(BufferFamily):
    """The ALiBi bias -m_h (i - j) over query i, key j <= i (Press et al., arXiv 2108.12409, section 3: bias
    m [-(i-1), ..., 0], slopes the geometric sequence from 2^(-8/H) with that ratio), laid out (query, key, head) at
    the run's position count ``positions`` = (input name, axis). m_h = 2^(-span (h+1)/H) is Press et al.'s closed
    form for H a power of two, used here for every H (the paper interleaves otherwise; a traced model with other
    head counts is refused by the frontend's check against its recorded table). The slopes are the right-Riemann
    grid of u ~ U(0, 1], so a functional with Lipschitz constant L in the slope has error at most L span ln(2) / (2H);
    the bias above the diagonal, which the causal mask hides, continues the same formula."""

    law: str = field(init=False, compare=False)
    sample: Callable = field(init=False, compare=False)
    positions: tuple[str, int]
    span: float = 8.0

    def __post_init__(self):
        if not math.isfinite(self.span) or self.span <= 0:
            raise ValueError("an ALiBi slope span must be finite and positive")
        object.__setattr__(self, "law", f"ALiBi slopes 2**(-{self.span} u), u uniform on (0, 1], over the heads, "
                                        "times the position offset j - i")
        object.__setattr__(self, "sample", self._sample)

    def _sample(self, op, ctx):
        if op.kind != "offset" or len(op.output.dims) != 1:
            raise ValueError("AlibiSlopes requires an offset of scores with one head axis")
        if ctx.runtime_size is None:
            raise ValueError("AlibiSlopes needs the run's position extent")
        heads = ctx.size(op.output.dims[0])
        import torch
        slopes = 2.0 ** (-self.span * torch.arange(1, heads + 1, dtype=torch.float64) / heads)
        positions = torch.arange(ctx.runtime_size(*self.positions), dtype=torch.float64)
        return (positions[None, :] - positions[:, None])[..., None] * slopes
