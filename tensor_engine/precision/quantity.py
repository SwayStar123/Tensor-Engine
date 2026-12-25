"""A scaled quantity: an exact exponent plus an optional caller-supplied value at the base sizes."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from .. import certified
from ..errors import DerivationError
from ..exponents import Mono, Scale, is_mono
from ..sde import Undetermined


@dataclass(frozen=True)
class Open:
    """Axes along which an exponent is undetermined (it has no part along them), and why."""
    axes: frozenset[str]
    why: Undetermined


@dataclass(frozen=True)
class Quantity:
    exponent: Scale     # a piecewise (envelope) exponent has no value or crossing: its piece constants are unknown
    base: float | None = None    # value at the base sizes; None: not supplied, so no crossing is evaluated
    open: Open | None = None     # axes it has no crossing along

    def at(self, ratios: Mapping[str, float]) -> float:
        if self.base is None:
            raise ValueError("no base value supplied")
        if not is_mono(self.exponent):
            raise DerivationError(f"piecewise ({self.exponent}): a value needs one power law")
        if self.open and any(ratios.get(axis, 1) != 1 for axis in self.open.axes):
            raise DerivationError(f"{', '.join(sorted(self.open.axes))}: {self.open.why.reason}")
        return self.base * self.exponent.value(ratios)

    def crossing(self, threshold: float, axis: str, base_size: float) -> float | None:
        """The size along ``axis`` (other axes at their base) where the quantity reaches ``threshold``, rounded down
        (`certified.bound`: a float size compares with it exactly); None when it does not scale along ``axis``, is
        open along it, is piecewise, or no base value was supplied."""
        power = self.exponent.get(axis)
        if (self.base is None or power == 0 or not is_mono(self.exponent)
                or (self.open and axis in self.open.axes)):
            return None
        return certified.bound([(Fraction(base_size), Fraction(1)),
                                (Fraction(threshold) / Fraction(self.base), 1 / Fraction(power))], False)


def monomial(scale: Scale | Undetermined, what: str) -> Mono | Undetermined:
    """``scale`` as one power law, which a crossing needs: a piecewise (envelope) scale is `Undetermined`."""
    if is_mono(scale) or isinstance(scale, Undetermined):
        return scale
    return Undetermined(f"{what} is piecewise ({scale}), not one power law")


def weight_scale(d, name: str) -> Scale | Undetermined:
    """Parameter ``name``'s trained stored-weight exponent (`ParamScales.trained`), or why there is none."""
    trained = d.scales[name].trained
    return Undetermined("no init or accumulated scale derived") if trained is None else trained


def per_weight(factor: Mono | Undetermined, trained: Mono | Undetermined) -> Mono | Undetermined:
    """A schedule ``factor`` over the trained weight's factor along batch and tokens (`ScheduleExponents.trained`), or
    the first undetermined one."""
    for part in (factor, trained):
        if isinstance(part, Undetermined):
            return part
    return factor - trained


def scheduled(exponent: Scale | Undetermined, factor: Mono | Undetermined, axes: Iterable[str],
              base: float | None = None) -> Quantity | Undetermined:
    """``exponent`` times a schedule ``factor`` along ``axes`` (`ScheduleExponents.axes`): an undetermined factor leaves
    only those axes open, keeping the crossings along the others."""
    if isinstance(exponent, Undetermined):
        return exponent
    if isinstance(factor, Undetermined):
        return Quantity(exponent, base, Open(frozenset(axes), factor))
    return Quantity(exponent + factor, base)
