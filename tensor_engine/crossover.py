"""Finite-width crossovers: where a claim's dropped term, dominated along an axis only because a count fixed along it
(a base size: a use count, a fixed fan) exceeds 1, still outweighs the leading term at the base build (the derived
exponent holds above the crossover); where a count read at the base stops being the smallest of a min (the gradient's
rank, `calculus.read_rank`: the derived exponent holds below it); which rows a crossover reaches and in which direction
(`Reach`, `probe`); and the finite-size factors (`Rise`) a rule reads at their asymptote."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from fractions import Fraction

from .assumptions import Stated
from .exponents import Mono
from .graph import Dim, Op, Tensor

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
    (``holds`` "above"); "below": a min's exponent ``leading`` holds only below it (the rank reading's,
    `calculus.RankReading.bounds`), or a coverage's (``kind`` "coverage": 1 - (1 - q)^P, P draws each covering with
    chance q, terms 1 and P q, ``base`` the counts (P q, P), `coverage_max_ratio`). ``crossover``: the ratio to the base
    build where they are equal (None: unknown); ``kind``: `Claim.terms_kind` or "coverage"; ``constant``: the terms'
    constants' ratio there (the rank reading's: the lag lift L, `calculus.LAG_LIFT`; None: not derived, read as 1);
    ``unit``: the non-count arguments the terms differ in, read at 1
    (both `UNIT_CROSSOVER_CONSTANT`); ``under``: what it rests on; ``conservative``: ``crossover`` is an upper bound;
    ``regime``: the optimizer steps it bounds (`REGIMES`, `applies`)."""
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
        if self.holds == "below" and self.kind not in ("alternatives", "coverage"):
            raise ValueError(f"a below crossover's terms are alternatives or a coverage, not {self.kind!r}")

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

    def max_ratio(self, tolerance: float | None = None) -> float | None:
        """The ratio along the axis up to which the derived exponent holds: unbounded for an "above" one; for a "below"
        one its crossover (None: unknown), or, for a coverage given a slope ``tolerance``, where its exact local slope
        departs from ``leading`` by it (`coverage_max_ratio`)."""
        if self.holds != "below":
            return math.inf
        if self.kind == "alternatives" or self.crossover is None or tolerance is None:
            return self.crossover
        return coverage_max_ratio(self, tolerance)

    def crossed_by(self, lowest: float, widest: float, tolerance: float | None = None) -> bool:
        """Whether ratios from ``lowest`` to ``widest`` reach where the derived exponent does not hold (unknown: they
        may): past a "below" one (`max_ratio` at ``tolerance``), or before an "above" one of alternatives (a max or
        min: below it the other term is all of it, `min_ratio`). An "above" identity's dropped term only fades: a
        finite-size bias."""
        if self.holds == "below":
            return (high := self.max_ratio(tolerance)) is None or widest > high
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


LOWERS, RAISES, MIXED = "lowers", "raises", "mixed"
PROBE = Fraction(1, 1024)     # the infinitesimal probe's share of a crossover's gap (`probe`)
CROSSOVER_PROBE = Stated(
    "crossover probe",
    "A crossover's reach (`Derivation.crossover_reach`) is read off the derivation's sweep with the claim's value "
    "probed down and up by 1/1024 of its gap and down by the whole gap: a row's response is taken monotone between "
    "the probes and linear over the small ones, so their signs give its direction and their common slope its "
    "coefficient; a raised sweep that does not settle is hopped (`CYCLE_RATE`), or, where its rows do not grow "
    "periodically, read for its sign only. Where the two small probes move a row by different amounts (a breakpoint), "
    "the coefficient is not derived.")
CYCLE_RATE = Stated(
    "crossover cycle rate",
    "A raised probe lifting a cycle of gain 1 has no fixed point; hopped from the derived one, a row on the cycle "
    "grows by mu per hop, recorded by convention as its coefficient. The row sums its passes through the cycle "
    "(`PATH_MIX`), whose law reads the gaps, not mu.")
PATH_MIX = Stated(
    "crossover path mix",
    "A tied or cyclic row (`Reach.mixed`) sums paths V_k reading the claim with coefficients 0, kappa, 2 kappa, ... (a "
    "path passes each of the row's M cycle mixers at most once per forward pass, a tie's at most once): RMS^2 = "
    "sum_ij <V_i, V_j> z^(i+j), z = y^(kappa / p), y the claim's power-p value over its leading term, with a path Gram "
    "matrix not derived (it depends on more than the initialization). It is read as RMS^2 = a + sum_j c_j u^j in the "
    "dropped term's ratio u = n^(-p gap), analytic at u = 0, to the highest order the widths identify with a "
    "lack-of-fit df, at least the second, where a mix first departs from a pure power. Its lack-of-fit F is calibrated "
    "on a stated family: y = 1 + beta u, 0 < beta <= the crossover's ratio^(p gap) (the dropped term at most what the "
    "unit-constant crossover reads at the base width; the bound needs no convergent series: the residuals are "
    "least-squares ones), and nonnegative path correlations <V_i, V_j> >= 0. There RMS^2 is a nonnegative sum "
    "of (1 + beta u)^(s kappa / p), s <= 2 max(1, M), so its relative residual off the law is within the largest of "
    "theirs at every width, and the F is tested against the noncentral F at that bound (one gap only; factors of "
    "several claims of distinct beta in one path checked on a grid, not derived). Outside the family (cancelling "
    "paths, a larger beta) no measured quantity bounds the remainder. a = |sum_k V_k|^2 at the asymptote is positive "
    "only where the paths do not cancel there, and the slope check's side is the probe's: paths cancelling enough to "
    "reverse it fail the row. The remainder also biases a, unsigned, by at most the law fit's constant-term gain times "
    "the family's Taylor remainder; that bias is not added to the t-test's threshold. A tie from a hard min or max "
    "switching within the measured widths is not such a mix; the probe cannot tell it apart (stated, not checked).")


@dataclass(frozen=True)
class Reach:
    """A crossover reaching a row (`Derivation.crossover_reach`): its dropped term ``direction`` "lowers" or "raises"
    the row's local slope along the crossover's axis, or moves it both ways ("mixed": no one-sided reading).
    ``coefficient``: d(row exponent) / d(claim's value exponent) along the axis, on the side that moves it (None:
    mixed, or not derived, `reach`). ``why``: the cause, where it is mixed or its coefficient is not derived.
    ``tied``: only one small probe moves it, so a part not reading the claim ties with one reading it. ``cycle``: the
    coefficient is a gain-1 cycle's growth per hop (`CYCLE_RATE`), the claim coefficient of one pass."""
    crossover: Crossover
    direction: str
    coefficient: Fraction | None
    why: str | None = None
    tied: bool = False
    cycle: bool = False

    def __post_init__(self):
        if (self.direction == MIXED or self.coefficient is None) != (self.why is not None):
            raise ValueError(f"a reach states why exactly where it is mixed or has no coefficient: {self}")
        if self.cycle and self.coefficient is None:
            raise ValueError(f"a cycle's reach has its growth per hop: {self}")
        if self.tied and self.coefficient is None:
            raise ValueError(f"a tie's reach has the coefficient of the side that moves: {self}")

    @property
    def mixed(self) -> bool:
        """Whether the row mixes paths reading the claim with different coefficients (`PATH_MIX`)."""
        return self.tied or self.cycle

    def law(self) -> tuple[Fraction, Fraction]:
        """(q, g) of the row's two-term law RMS^q = a r^(q e) + b r^(q (e - g)): the claim's power-p sum of terms
        ``gap`` apart read through the row's power law RMS ~ value^coefficient (q = p / coefficient, g = coefficient
        gap; q < 0 where the dropped term raises the row). A mixed reach has none: its row is a path mix
        (`PATH_MIX`)."""
        if self.mixed:
            raise ValueError(f"a tied or cyclic reach's row is a path mix, not one power law (PATH_MIX): {self}")
        c = self.crossover
        return Fraction(c.power) / self.coefficient, self.coefficient * (c.leading - c.dropped)


def probe(carried: set, tensor: str, quantity: str, share: Fraction, counts: tuple[BaseCount, ...],
          axis: str = "t") -> Callable:
    """`claims.core.shifted`'s shift of op ``tensor``'s ``quantity`` rule's readings that carry a crossover in
    ``carried`` ((claim, leading, dropped) exponents) along ``axis`` (the ray they are evaluated on,
    `provenance.along_axis`): ``share`` > 0 caps every term at the top rate minus ``share`` of the gap (the claim's
    value lowered, as its dropped term lowers its local slope at a finite size), < 0 raises the top terms by -``share``
    of it. ``counts``: the rule's primitive's base counts."""
    ray = {axis: Fraction(1)}

    def shifted(claim, inputs, terms):
        kinds = {(c.claim, c.leading, c.dropped)
                 for c in crossovers(tensor, quantity, ((claim, tuple(inputs.items())),), counts)} & carried
        if not kinds:
            return terms
        rates = [term.at(ray) for term in terms]
        top = max(rates)
        gap = min(leading - dropped for _, leading, dropped in kinds)
        if share < 0:
            return [term + Mono.of(**{axis: -share * gap}) if rate == top else term for term, rate in zip(terms, rates)]
        cap = top - share * gap
        return [term + Mono.of(**{axis: cap - rate}) if rate > cap else term for term, rate in zip(terms, rates)]
    return shifted


def reach(target: Crossover, base, lowered, raised, far, diverging: bool = False) -> Reach | None:
    """How ``target`` reaches a row of slope ``base``, which reads ``lowered`` / ``raised`` with the claim's value moved
    down / up by `PROBE` of its gap and ``far`` with it lowered by the whole gap (each None: no row): None where none
    moves it (`CROSSOVER_PROBE`). The coefficient is the side that moves (a tie moves on one side only: ``tied``,
    `PATH_MIX`); where both move by different amounts (a breakpoint: the row carries both sides' terms, which one law
    does not describe), it is not derived. ``diverging``: the raised sweep did not settle (`solve.PROBE_SWEEPS`) nor
    its hops grow periodically (`CYCLE_RATE`): ``raised`` gives only the sign of the response, and the coefficient is
    not derived."""
    if base is None or None in (lowered, raised, far):
        if (base, lowered, raised, far) == (None,) * 4:
            return None
        return Reach(target, MIXED, None, "it changes under some probes of the claim and not under others")
    step = PROBE * (target.leading - target.dropped)
    down, up = (base - lowered) / step, (raised - base) / step
    if down == up == far - base == 0:
        return None
    why = (f"the raised probe's sweep does not settle and its hops do not grow periodically, so its response {up} "
           "gives the sign only" if diverging
           else f"a breakpoint: the probes move it by {down} lowered and {up} raised per unit of the claim"
           if down and up and down != up else None)
    coefficient = None if why else down or up
    tied = coefficient is not None and (down == 0) != (up == 0)
    if down >= 0 and up >= 0 and max(down, up) > 0 and far <= base:
        return Reach(target, LOWERS, coefficient, why, tied)
    if down <= 0 and up <= 0 and min(down, up) < 0 and far >= base:
        return Reach(target, RAISES, coefficient, why, tied)
    if down == up == 0:
        return Reach(target, MIXED, None, f"only the whole-gap probe moves it (by {far - base}): the small probes give "
                                          "no direction or coefficient")
    return Reach(target, MIXED, None, f"the probes disagree in direction: per unit of the claim it falls by {down} "
                                      f"when the claim is lowered and rises by {up} when raised, and moves by "
                                      f"{far - base} with the whole gap lowered")


@dataclass(frozen=True)
class Rise:
    """A factor at most 1 that op ``op``'s rules read at its asymptote 1 (``stated``, with its closed form
    `Stated.rise`): at a finite size the changes resting on it sit below the rules by the factor, so they rise toward
    them as it grows (by at most it only where its statement derives every part it reads at 1). ``degrees``: the
    degrees in the gradient of the trained updates upstream of a tensor (a factor the gradient carries enters an
    update that often)."""
    stated: Stated
    op: Op = field(compare=False)
    degrees: Callable[[Tensor], frozenset[int]] = field(compare=False)

    def factor(self, size: Callable[[Dim | Mono], float], uses: int) -> float:
        """Its value with ``uses`` positions per step and ``size`` a dim's size (a `Mono`'s: its factor over the
        base)."""
        return self.stated.rise(self.op, size, uses, self.degrees)


def coverage_max_ratio(c: Crossover, tolerance: float) -> float | None:
    """The ratio along ``c``'s axis up to which its coverage 1 - (1 - q)^P keeps its local slope within ``tolerance``
    of 0 (None: P moves along the axis, not derived). With P fixed and q ~ ratio^b (b = ``c.dropped`` < 0) the slope
    is b h(y), y = -log(1 - q), h = P (e^y - 1) / (e^(P y) - 1): h falls from 1 to 0 as y grows (P > 1: d log h / dy =
    (phi(y) - phi(P y)) / y, phi(z) = z / (1 - e^-z) increasing), so its crossing is one y, found by bisection; for
    P = 1 (h = 1) the slope is b down to q = 1."""
    covered, draws = c.base
    if draws.size.get(c.axis) != 0 or draws.base is None:
        return None
    b = float(c.dropped)
    if -b <= tolerance:
        return math.inf
    target = math.log(tolerance / -b)

    def log_expm1(z):   # log(e^z - 1), finite for every z > 0
        return z + math.log(-math.expm1(-z))

    def log_h(y):
        return math.log(draws.base) + log_expm1(y) - log_expm1(draws.base * y)

    q = 1.0
    if draws.base > 1:
        low, high = 0.0, 1.0
        while log_h(high) > target:
            low, high = high, 2 * high
        for _ in range(200):
            mid = (low + high) / 2
            low, high = (mid, high) if log_h(mid) > target else (low, mid)
        q = -math.expm1(-(low + high) / 2)
    return (covered.base / draws.base / q) ** (1 / -b)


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
