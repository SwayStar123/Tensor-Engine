"""Declared deterministic buffer laws for width limits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class BufferFamily:
    """A joint empirical-law contract and its ordered coordinate quadrature ``sample(op, ctx)``.

    Samples must share the input features' coordinate order, including coupled profiles; independent
    resampling is invalid. The stated law must converge jointly with those features. Modules can expose
    descriptors in ``tensor_engine_buffer_families`` keyed by their qualified buffer names.
    """

    law: str
    sample: Callable

    def __post_init__(self):
        if not self.law.strip() or not callable(self.sample):
            raise ValueError("a buffer family needs a stated joint law and a coordinate sampler")


@dataclass(frozen=True)
class RotaryFrequencies:
    """The ordered RoPE family base**(-2*i/d), jointly sampled with the rotary coordinate pairs."""

    base: float = 10000.0

    def __post_init__(self):
        import math
        if not math.isfinite(self.base) or self.base <= 0:
            raise ValueError("a rotary frequency base must be finite and positive")

    @property
    def law(self):
        return f"rotary frequencies {self.base}**(-u), u uniform on [0, 1), in pair order"

    def sample(self, op, ctx):
        import torch
        if op.kind != "rope":
            raise ValueError("RotaryFrequencies requires a rotary position embedding op")
        width = ctx.size(op.attrs["over"])
        return self.base ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
