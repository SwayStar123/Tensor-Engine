"""A gradient reading and what it bounds the gradient by, computed together at its state (`solve._typed_grads`), and
every combinator on readings: a reading is an interval [lower, gradient] whose comparisons fail closed without a lower
end. Downstream of `solve._typed_grads` no gradient is read but through one."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .assumptions import Cause
from .claims.core import Bounds
from .exponents import Scale, mono_max


@dataclass(frozen=True)
class GradReading:
    """``gradient``: the gradient where EXACT, a bound above it where UPPER (None: none reaches, exactly zero);
    ``lower``: where UPPER, a bound below it read on paths both placed and attained (None: none); ``causes``: where
    UPPER, why."""
    gradient: Scale | None
    bound: Bounds
    lower: Scale | None = None
    causes: frozenset[Cause] = frozenset()

    def __post_init__(self):
        if self.bound is Bounds.EXACT and (self.lower is not None or self.causes):
            raise ValueError(f"an exact reading carries no lower end or cause: {self}")
        if self.bound is Bounds.UPPER and not self.causes:
            raise ValueError(f"an upper reading names its cause: {self}")
        if self.bound is Bounds.LOWER:
            raise ValueError("a reading is exact or bounded above (its lower end is `lower`)")

    @property
    def lo(self) -> Scale | None:
        """A bound below the gradient (None: none, or no gradient)."""
        return self.gradient if self.bound is Bounds.EXACT else self.lower


def exact(gradient: Scale | None) -> GradReading:
    return GradReading(gradient, Bounds.EXACT)


def upper(gradient: Scale | None, causes: Iterable[Cause], lower: Scale | None = None) -> GradReading:
    """A reading bounded above, exact where its lower end reaches it."""
    if gradient is None or (lower is not None and gradient.le(lower)):
        return exact(gradient)
    return GradReading(gradient, Bounds.UPPER, lower, frozenset(causes))


def largest(readings: Iterable[GradReading]) -> GradReading:
    """The largest of one gradient's readings (its layers'): bounded above by their largest gradient, below by their
    largest lower end; exact where that lower end reaches it."""
    found = [r for r in readings if r.gradient is not None]
    if not found:
        return exact(None)
    return upper(mono_max(r.gradient for r in found), {c for r in found for c in r.causes},
                 mono_max(r.lo for r in found if r.lo is not None))


def mapped(r: GradReading, f: Callable[[Scale], Scale | None]) -> GradReading:
    """``r`` with both ends mapped by a monotone ``f`` (a limit, a shift); an end mapped to None is lost."""
    if r.gradient is None:
        return r
    if r.bound is Bounds.EXACT:
        return exact(f(r.gradient))
    gradient, lower = f(r.gradient), None if r.lower is None else f(r.lower)
    return exact(None) if gradient is None else upper(gradient, r.causes, lower)


def shifted(r: GradReading, offset: Scale, cause: Cause | None = None) -> GradReading:
    """``r`` times ``offset`` (an exponent sum); with ``cause``, the offset is itself a bound keeping the upper end, so
    the lower end is lost."""
    moved = mapped(r, lambda v: v + offset)
    return moved if cause is None else upper(moved.gradient, moved.causes | {cause})


def at_least(r: GradReading, x: Scale) -> bool:
    """Whether the gradient is at least ``x`` on every ray: read off its lower end, so False without one."""
    return r.lo is not None and x.le(r.lo)


def exceeds(x: Scale, r: GradReading) -> bool:
    """Whether ``x`` is above the gradient on some ray: read off its upper end, so conclusive for any kind."""
    return r.gradient is not None and not x.le(r.gradient)


def dominates(a: GradReading, b: GradReading) -> bool:
    """Whether ``a``'s gradient is at least ``b``'s on every ray: ``a``'s lower end against ``b``'s upper one."""
    return b.gradient is None or at_least(a, b.gradient)


def sizing(r: GradReading) -> Scale | None:
    """The value eps is sized on at ``r``'s state: its lower end, else its upper one (that state is then stated short,
    `bound_types.SIZING`)."""
    return r.gradient if r.lo is None else r.lo


def response_points(r: GradReading, above: int | float, knee: Scale | None = None, below: int | float | None = None
                    ) -> list[Scale | None] | None:
    """The gradients over ``r``'s interval where a response of gradient degree ``above`` (above ``knee``, None: none)
    and ``below`` under it, piecewise linear in log |g|, is largest: the upper end where it never falls, else the ends
    and the knee clamped between them. None where it is unbounded: falling toward a missing lower end."""
    lowest = above if knee is None else below
    if r.gradient is None or (above >= 0 and lowest >= 0):
        return [r.gradient]
    if lowest < 0 and r.lo is None:
        return None
    points = [r.gradient, *(() if r.lo is None else (r.lo,))]
    if knee is not None:
        clamped = knee.min(r.gradient)
        points.append(clamped if r.lo is None else clamped.max(r.lo))
    return points
