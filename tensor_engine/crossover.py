"""Finite-width crossovers: where a claim's dropped term, dominated along an axis only because a count fixed along it
(a base size: a use count, a fixed fan) exceeds 1, still outweighs the leading term at the base build (the derived
exponent holds above the crossover); and where a count read at the base stops being the smallest of a min (the
gradient's rank, `calculus.read_rank`: the derived exponent holds below it)."""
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
# the optimizer steps a crossover bounds: every one, the first only, or the later ones only (the rank reading's, whose
# R a momentum history lifts past step one, `calculus.LAG_LIFT`)
REGIMES = ("any", "step one", "past step one")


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
    of exponent ``leading`` while the counts in ``base`` are fixed along it: ``leading`` holds above ``crossover``
    (``holds`` "above"). ``holds`` "below": a min's exponent ``leading`` holds only below it and is ``dropped`` past it
    (the rank reading's: kind "alternatives", per side the more conservative of its step-one and lag-lifted
    crossings, ``constant`` the lift L the R term was multiplied by there, counts unlifted, `calculus.LAG_LIFT`;
    ``regime`` the optimizer steps it bounds, `REGIMES`, `applies`).
    ``crossover``: the ratio to the base build
    where they are equal (None: a base unknown); ``kind``: `Claim.terms_kind`; ``constant``: the terms' constants'
    ratio there (None: not derived, read as 1); ``unit``: the non-count arguments the terms differ in, read at 1 (both
    `UNIT_CROSSOVER_CONSTANT`); ``under``: the claim's `Claim.identity_under`; ``conservative``: ``crossover`` is an
    upper bound."""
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
    under: tuple[Stated, ...] = ()
    holds: str = "above"
    regime: str = "any"

    def __post_init__(self):
        if self.holds not in ("above", "below"):
            raise ValueError(f"crossover holds {self.holds!r}: 'above' or 'below'")
        if self.regime not in REGIMES:
            raise ValueError(f"crossover regime {self.regime!r}: one of {REGIMES}")

    def applies(self, step: int) -> bool:
        """Whether it bounds a measurement of the update at optimizer step ``step`` or of the change through it: a "step
        one" crossover step 1's only, a "past step one" one later ones (its L the stationary one, which bounds steps 2
        to k where the partial L_t lies between L(1) and it; a change through k includes step 1, whose crossing the
        past-step-one one is the more conservative of)."""
        if step < 1:
            raise ValueError(f"crossover: optimizer step {step} (steps count from 1)")
        return self.regime == "any" or (self.regime == "step one") == (step == 1)

    def min_ratio(self, tolerance: float) -> float | None:
        """The ratio along the axis above which this crossover alone moves the local slope by at most ``tolerance``
        (None: the crossover is unknown): 0 for a "below" one (it bounds the ratio from above, `max_ratio`) or a gap
        within ``tolerance``; the crossover itself for alternatives (a max or min: past it the leading term is all of
        it)."""
        gap = float(self.leading - self.dropped)
        if self.holds == "below" or abs(gap) <= tolerance:
            return 0.0
        if self.kind == "alternatives" or self.crossover is None:
            return self.crossover
        if gap < 0:
            raise ValueError(f"{self}: an above crossover of {self.kind} terms whose dropped exponent exceeds the "
                             "leading one has no minimum ratio")
        return self.crossover * (gap / tolerance - 1) ** (1 / (self.power * gap))

    def max_ratio(self) -> float | None:
        """The ratio along the axis up to which the derived exponent holds: the crossover of a "below" one (None:
        unknown), unbounded for an "above" one."""
        return self.crossover if self.holds == "below" else math.inf

    def crossed_by(self, lowest: float, widest: float) -> bool:
        """Whether ratios from ``lowest`` to ``widest`` reach where the derived exponent does not hold (unknown: they
        may): past a "below" one (`max_ratio`), or before an "above" one of alternatives (a max or min: below it the
        other term is all of it, `min_ratio`). An "above" identity's dropped term only fades: a finite-size bias."""
        if self.holds == "below":
            return (high := self.max_ratio()) is None or widest > high
        return self.kind == "alternatives" and (self.crossover is None or lowest < self.crossover)

    @property
    def stated(self) -> tuple[Stated, ...]:
        return self.under + ((UNIT_CROSSOVER_CONSTANT,) if self.constant is None or self.unit else ())

    def __str__(self) -> str:
        counts = ", ".join(f"{c.what} = {'unknown' if c.base is None else c.base}"
                           + (" (an upper bound)" if c.bound else "") for c in self.base)
        at = "unknown" if self.crossover is None else f"{self.crossover:.4g}x the base {self.axis}"
        constant = "unit, not derived" if self.constant is None else f"{self.constant:.4g}"
        unit = f"; {', '.join(self.unit)} read at 1" if self.unit else ""
        kind = (f"; its terms are {self.kind}" if self.kind != "identity"
                else "".join(f"; identity under {a.name}" for a in self.under))
        steps = "" if self.regime == "any" else f", {self.regime}"
        if self.holds == "below":
            return (f"{self.tensor} {self.quantity}: {self.claim}'s exponent {self.leading} along {self.axis} holds "
                    f"below {at}, {self.dropped} past it (set by {counts}; constant {constant}{steps})")
        return (f"{self.tensor} {self.quantity}: {self.claim}'s term {self.dropped} along {self.axis} crosses its "
                f"leading {self.leading} at {at} (set by {counts}; constant {constant}{unit}{kind}"
                f"{'' if self.conservative else '; not an upper bound'}{steps})")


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
                                         *min(found, key=lambda p: math.inf if p[1] is None else p[1]),
                                         under=(claim.identity_under,) if claim.identity_under else ()))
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
