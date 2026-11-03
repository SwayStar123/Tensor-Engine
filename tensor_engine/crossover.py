"""Finite-width crossovers: where a claim's dropped term, dominated along an axis only because a count fixed along it
(a base size: a use count, a fixed fan) exceeds 1, still outweighs the leading term at the base build."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .assumptions import Stated
from .exponents import Mono

UNIT_CROSSOVER_CONSTANT = Stated(
    "unit crossover constant",
    "Where a claim does not fix its terms' constants (no `Claim.term_constants`), or its leading and dropped terms "
    "differ in an argument that is not a count (a scale, a built share), that part of a crossover is read at 1: the "
    "terms are taken equal where their exponent readings are, with every count at its base value and every other "
    "argument at 1. It locates where a derived exponent is measurable, not the exponent.")

Key = tuple[str, str]      # (quantity, tensor): a derivation row


@dataclass(frozen=True)
class BaseCount:
    """A count a primitive's rules pass to a claim as its argument ``input`` (`Primitive.base_counts`): ``what`` it is
    in graph terms, its scale ``size`` and its value at the trace's base build (None: unknown). ``bound``: the claim
    reads a quantity at most this count (a P_eff bounded by the hard use count)."""
    input: str
    what: str
    size: Mono
    base: int | None
    bound: bool = False

    def reads(self, name: str, value) -> bool:
        """Whether the claim argument ``name`` of exponent ``value`` is this count (or, for a bound, at most it)."""
        return name == self.input and (value.le(self.size) if self.bound else value == self.size)


@dataclass(frozen=True)
class Crossover:
    """At op ``tensor``'s ``quantity`` rule, the claim term of exponent ``dropped`` along ``axis`` falls below the one
    of exponent ``leading``, both read with the counts in ``base`` fixed along the axis. ``crossover``: the ratio along
    the axis to the base build where the two are equal (None: a count's base value is unknown). ``kind``: the claim's
    `Claim.terms_kind`. The terms add as their ``power``-th powers (`Claim.power`); ``constant``: the
    leading-to-dropped ratio of their constants there (None: not derived, read as 1); ``unit``: the arguments other
    than counts the two terms differ in, read at 1. Either reading at 1 is `UNIT_CROSSOVER_CONSTANT`.
    ``conservative``: ``crossover`` is an upper bound (an identity claim, derived constants, no argument read at 1, a
    bounded count only raising it)."""
    tensor: str
    quantity: str
    axis: str
    claim: str
    kind: str
    leading: Fraction
    dropped: Fraction
    base: tuple[BaseCount, ...]
    crossover: float | None
    power: int
    constant: float | None
    unit: tuple[str, ...]
    conservative: bool

    def error(self, ratio: float) -> float:
        """How much the dropped term alone lowers the local log-log slope below the leading exponent e0 at ``ratio``
        along the axis: (e0 - e1) w, w = 1 / (1 + (ratio / crossover)^(power (e0 - e1))) its share of the terms' powers'
        sum (inf: an unknown crossover)."""
        gap = float(self.leading - self.dropped)
        return math.inf if self.crossover is None else gap / (1 + (ratio / self.crossover) ** (self.power * gap))

    def min_ratio(self, tolerance: float) -> float | None:
        """The ratio along the axis above which this crossover alone lowers the local slope by at most ``tolerance``
        (None: the crossover is unknown)."""
        gap = float(self.leading - self.dropped)
        if gap <= tolerance:
            return 0.0
        if self.crossover is None:
            return None
        return self.crossover * (gap / tolerance - 1) ** (1 / (self.power * gap))

    @property
    def stated(self) -> tuple[Stated, ...]:
        return (UNIT_CROSSOVER_CONSTANT,) if self.constant is None or self.unit else ()

    def __str__(self) -> str:
        counts = ", ".join(f"{c.what} = {'unknown' if c.base is None else c.base}"
                           + (" (an upper bound)" if c.bound else "") for c in self.base)
        at = "unknown" if self.crossover is None else f"{self.crossover:.4g}x the base {self.axis}"
        constant = "unit, not derived" if self.constant is None else f"{self.constant:.4g}"
        unit = f"; {', '.join(self.unit)} read at 1" if self.unit else ""
        kind = "" if self.kind == "identity" else f"; its terms are {self.kind}"
        return (f"{self.tensor} {self.quantity}: {self.claim}'s term {self.dropped} along {self.axis} crosses its "
                f"leading {self.leading} at {at} (set by {counts}; constant {constant}{unit}{kind}"
                f"{'' if self.conservative else '; not an upper bound'})")


def stated(found: Iterable[Crossover]) -> tuple[Stated, ...]:
    """The assumptions the crossovers ``found`` rest on."""
    return tuple(dict.fromkeys(s for c in found for s in c.stated))


def crossovers(tensor: str, quantity: str, reads, counts: tuple[BaseCount, ...]) -> list[Crossover]:
    """The crossovers of the claim readings ``reads`` (`claims.core.claim_reads`) a rule made, ``counts`` its
    primitive's base counts. A dropped term k and a leading one j along an axis cross at a base size when a count fixed
    along the axis, of base value other than 1 (or unknown), has different coefficients in the two; of several leading
    terms, the earliest crossover is kept (each alone bounds the dropped term's share). A claim's count its primitive
    gives no base for has an unknown one."""
    out = []
    for claim, inputs in reads:
        if len(claim.terms) < 2:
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
                    out.append(Crossover(tensor, quantity, axis, claim.name, claim.terms_kind, top, rate,
                                         *min(found, key=lambda p: math.inf if p[1] is None else p[1])))
    return list(dict.fromkeys(out))


def _pair(claim, inputs, ray, j: int, k: int, gap: Fraction, counts: tuple[BaseCount, ...]):
    """(base, crossover, power, constant, unit, conservative) of leading term j over dropped term k, or None where no
    count fixed along ``ray`` sets it."""
    lead, drop = dict(claim.terms[j]), dict(claim.terms[k])
    diff = {name: lead.get(name, 0) - drop.get(name, 0) for name in sorted(lead.keys() | drop.keys())}
    diff = {name: c for name, c in diff.items() if c}
    read = {name: next((c for c in counts if c.reads(name, inputs[name])),
                       BaseCount(name, f"{claim.name}'s {name} (no base count from its primitive)", inputs[name], None))
            for name in diff if name in claim.counts}
    fixed = tuple(c for name, c in read.items() if inputs[name].at(ray) == 0 and c.base != 1)
    if not fixed:
        return None
    constant = None if claim.term_constants is None else claim.term_constants[j] / claim.term_constants[k]
    unit = tuple(name for name in diff if name not in claim.counts)
    crossover = None
    if all(c.base is not None for c in read.values()):
        log_gap = sum(float(diff[name]) * math.log(c.base) for name, c in read.items())
        crossover = math.exp(-(log_gap + math.log(constant or 1.0) / claim.power) / float(gap))
    conservative = (claim.terms_kind == "identity" and constant is not None and not unit
                    and all(diff[name] < 0 for name, c in read.items() if c.bound))
    return fixed, crossover, claim.power, constant, unit, conservative
