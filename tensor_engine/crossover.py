"""Finite-width crossovers: where a claim's dropped term, dominated along an axis only because a count fixed along it
(a base size: a use count, a fixed fan) exceeds 1, still outweighs the leading term at the base build."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .assumptions import Stated
from .exponents import Mono

UNIT_CROSSOVER_CONSTANT = Stated(
    "unit crossover constant",
    "Where a claim fixes its terms only within bounds (no `Claim.squared_constants`), its dropped and leading terms "
    "are read as equal where their exponent readings are, with every count at its base value: the crossover's "
    "constant is 1, not derived. It locates where a derived exponent is measurable, not the exponent.")


@dataclass(frozen=True)
class BaseCount:
    """A count a primitive's rules pass to a claim (`Primitive.base_counts`): ``what`` it is in graph terms, its scale
    ``size`` and its value at the trace's base build (None: unknown). ``bound``: the claim reads a quantity at most
    this count (a P_eff bounded by the hard use count)."""
    what: str
    size: Mono
    base: int | None
    bound: bool = False

    def reads(self, value) -> bool:
        """Whether a claim input of exponent ``value`` is this count (or, for a bound, at most it)."""
        return value.le(self.size) if self.bound else value == self.size


@dataclass(frozen=True)
class Crossover:
    """At op ``tensor``'s ``quantity`` rule, the claim term of exponent ``dropped`` along ``axis`` falls below the one
    of exponent ``leading``, both read with the counts in ``base`` fixed along the axis. ``crossover``: the ratio along
    the axis to the base build where the two are equal (None: a count's base value is unknown); an upper bound when
    ``conservative`` (a bounded count raises it). ``constant``: the leading-to-dropped ratio of the terms' squared
    constants the claim fixes (None: not derived, read as 1, `UNIT_CROSSOVER_CONSTANT`)."""
    tensor: str
    quantity: str
    axis: str
    claim: str
    leading: Fraction
    dropped: Fraction
    base: tuple[BaseCount, ...]
    crossover: float | None
    constant: float | None
    conservative: bool

    def min_ratio(self, tolerance: float) -> float | None:
        """The ratio along the axis above which the local log-log slope e0 - (e0 - e1) w, w the dropped term's share of
        the squared RMS, is within ``tolerance`` of the leading exponent e0 (None: the crossover is unknown)."""
        gap = float(self.leading - self.dropped)
        if gap <= tolerance:
            return 0.0
        if self.crossover is None:
            return None
        return self.crossover * (gap / tolerance - 1) ** (1 / (2 * gap))

    @property
    def stated(self) -> tuple[Stated, ...]:
        return () if self.constant is not None else (UNIT_CROSSOVER_CONSTANT,)

    def __str__(self) -> str:
        counts = ", ".join(f"{c.what} = {'unknown' if c.base is None else c.base}"
                           + (" (an upper bound)" if c.bound else "") for c in self.base)
        at = "unknown" if self.crossover is None else f"{self.crossover:.4g}x the base {self.axis}"
        constant = "unit, not derived" if self.constant is None else f"{self.constant:.4g}"
        return (f"{self.tensor} {self.quantity}: {self.claim}'s term {self.dropped} along {self.axis} crosses its "
                f"leading {self.leading} at {at} (set by {counts}; constant {constant}"
                f"{'' if self.conservative else '; not an upper bound'})")


def crossovers(tensor: str, quantity: str, reads, counts: dict[str, BaseCount]) -> list[Crossover]:
    """The crossovers of the claim readings ``reads`` (`claims.core.claim_reads`) a rule made, ``counts`` its
    primitive's base counts by claim input. A dropped term k and a leading one j along an axis cross at a base size
    when a count fixed along the axis, of base value other than 1 (or unknown), has different coefficients in the two;
    of several leading terms, the earliest crossover is kept (each alone bounds the dropped term's share)."""
    out = []
    for claim, inputs in reads:
        if not claim.counts or len(claim.terms) < 2:
            continue
        inputs = dict(inputs)
        for axis in sorted({a for value in inputs.values() for a in value.axes}):
            ray = {axis: Fraction(1)}
            rates = [sum((c * inputs[name].at(ray) for name, c in term), Fraction(0)) for term in claim.terms]
            top = max(rates)
            for k, rate in enumerate(rates):
                if rate == top:
                    continue
                found = [p for j, r in enumerate(rates) if r == top
                         if (p := _pair(claim, inputs, ray, j, k, top - rate, counts)) is not None]
                if found:
                    out.append(Crossover(tensor, quantity, axis, claim.name, top, rate,
                                         *min(found, key=lambda p: math.inf if p[1] is None else p[1])))
    return list(dict.fromkeys(out))


def _pair(claim, inputs, ray, j: int, k: int, gap: Fraction, counts: dict[str, BaseCount]):
    """(base, crossover, constant, conservative) of leading term j over dropped term k, or None where no count fixed
    along ``ray`` sets it."""
    lead, drop = dict(claim.terms[j]), dict(claim.terms[k])
    diff = {name: lead.get(name, 0) - drop.get(name, 0) for name in sorted(lead.keys() | drop.keys())}
    diff = {name: c for name, c in diff.items() if c}
    read = {name: counts[name] if name in counts and counts[name].reads(inputs[name])
            else BaseCount(f"{claim.name}'s {name} (no base count from its primitive)", inputs[name], None)
            for name in diff if name in claim.counts}
    fixed = tuple(c for name, c in read.items() if inputs[name].at(ray) == 0 and c.base != 1)
    if not fixed:
        return None
    derived = claim.squared_constants is not None and set(diff) <= set(claim.counts)
    constant = claim.squared_constants[j] / claim.squared_constants[k] if derived else None
    crossover = None
    if all(c.base is not None for c in read.values()):
        log_gap = sum(float(diff[name]) * math.log(c.base) for name, c in read.items())
        crossover = math.exp(-(log_gap + math.log(constant or 1.0) / 2) / float(gap))
    conservative = derived and all(diff[name] < 0 for name, c in read.items() if c.bound)
    return fixed, crossover, constant, conservative
