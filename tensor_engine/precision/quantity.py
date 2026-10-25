"""A scaled quantity: an exact exponent plus an optional caller-supplied value at the base sizes."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..exponents import Mono


@dataclass(frozen=True)
class Quantity:
    exponent: Mono
    base: float | None = None    # value at the base sizes; None: not supplied, so no crossing is evaluated

    def at(self, ratios: Mapping[str, float]) -> float:
        if self.base is None:
            raise ValueError("no base value supplied")
        return self.base * self.exponent.value(ratios)

    def crossing(self, threshold: float, axis: str, base_size: float) -> float | None:
        """The size along ``axis`` (other axes at their base) where the quantity reaches ``threshold``; None when it
        does not scale along ``axis`` or no base value was supplied."""
        power = self.exponent.get(axis)
        if self.base is None or power == 0:
            return None
        return base_size * (threshold / self.base) ** (1 / float(power))
