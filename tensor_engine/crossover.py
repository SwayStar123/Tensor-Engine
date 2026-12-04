"""Finite-width crossovers: where a claim's dropped term, dominated along an axis only because a count fixed along it
(a base size: a use count, a fixed fan) exceeds 1, still outweighs the leading term at the base build (the derived
exponent holds above the crossover); where the limit's smallest term of a min becomes the smallest (the gradient's
rank, `calculus.read_rank`: the derived exponent holds above it); which rows a crossover reaches and in which direction
(`Reach`, `probe`); and the finite-size factors (`Rise`) a rule reads at their asymptote."""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from functools import cache

import numpy as np

from . import certified
from .assumptions import PREMISE_CHECKS, Stated
from .errors import DerivationError
from .exponents import Mono
from .graph import Dim, Graph, Op, Tensor
from .intervals import DOWN, INF, ONE, UP, ZERO, I, exp, exp_bounds, expm1_bounds, ln_bounds, neg_log1m_bounds

UNIT_CROSSOVER_CONSTANT = Stated(
    "unit crossover constant",
    "Where a claim does not fix its terms' constants (no `Claim.term_constants`), or its leading and dropped terms "
    "differ in an argument that is not a count (a scale, a built share), that part of a crossover is read at 1: the "
    "terms are taken equal where their exponent readings are, with every count at its base value and every other "
    "argument at 1. It locates where a derived exponent is measurable, not the exponent.")

Key = tuple[str, str]      # (quantity, tensor): a derivation row
FLOORED_DIVISOR = "floored divisor"     # `Crossover.claim` of a divisor's branch change (`solve._eps_crossovers`)
SATURATED = "saturated change"      # `Crossover.claim` of a change read at its cap (`saturated`)
SATURATED_CHANGE = Stated(
    SATURATED,
    "A change read at its cap (`rulelang.Saturate`) where the uncapped term grows faster holds its capped exponent "
    "only past their unlocated meeting. Before it a row it moves is gated only where each cap's slope is bounded "
    "(`Crossover.slope`): the caps' shifts, 0 to slope times gap, read jointly at their box's corners (the row "
    "monotone in each). The band bounds a row as the derivation composes it: a branch no cap reaches that departs "
    "inside it passes unseen.")
# the optimizer steps a crossover bounds: every one, the first only, or the later ones only (the rank reading's, whose
# R a momentum history lifts past step one, `calculus.LAG_LIFT`)
REGIMES = ("any", "step one", "past step one")


@dataclass(frozen=True)
class BaseCount:
    """A count a primitive's rules pass to a claim as its argument ``input`` (`Primitive.base_counts`): ``what`` it is
    in graph terms, its scale ``size`` and its value at the trace's base build (None: unknown; a float: a declared
    count, `finite_width.declare`, inf for none; a Fraction: an exact mean, a routed member's terms per step).
    ``bound``: the claim reads a quantity at most this count (a P_eff bounded by the hard use count)."""
    input: str
    what: str
    size: Mono
    base: float | Fraction | None
    bound: bool = False

    def reads(self, name: str, value) -> bool:
        """Whether the claim argument ``name`` of exponent ``value`` is this count (or, for a bound, at most it)."""
        return name == self.input and (value.le(self.size) if self.bound else value == self.size)


@dataclass(frozen=True)
class Crossover:
    """At op ``tensor``'s ``quantity`` rule, the claim term of exponent ``dropped`` along ``axis`` falls below the one
    of exponent ``leading`` while the counts in ``base`` are fixed along it: ``leading`` holds above ``crossover``
    (``holds`` "above", as where a min's smallest term in the limit takes over, `calculus.RankReading.bounds`);
    "below": ``leading`` holds only below it: a min's (a lifted or shrinking rank reading's), a sum's whose leading
    term falls to the dropped one (a norm's eps, `solve._eps_crossovers`), or a coverage's (``kind`` "coverage":
    1 - (1 - q)^P, P draws each covering with chance q, terms 1 and P q, ``base`` the counts (P q, P),
    `coverage_max_ratio`: its law is exact, so ``power`` is not read and ``constant`` is 1), or, above, a rotation's
    (``kind`` "rotation": a direction read of a change, `rotation_ratio`, ``base`` the terms of its relative change's
    square R^2, ``constant`` 1, the cap R = 1; advisory, crossed at every ratio). ``crossover``: the ratio
    to the base build where they are equal (None: unknown; inf: saturated, past the largest float);
    ``kind``: `Claim.terms_kind`, "coverage" or "rotation"; ``constant``: the terms' constants' ratio there (the
    rank reading's: the lag lift L, `calculus.LAG_LIFT`; None: not derived, read as 1); ``unit``: the non-count
    arguments the terms differ in, read at 1 (both `UNIT_CROSSOVER_CONSTANT`); ``under``: what it rests on;
    ``conservative``: ``crossover`` is an upper bound; ``regime``: the optimizer steps it bounds (`REGIMES`, `applies`); ``span``: a finite law's step-one
    interval for it (`finite_width.declare`; (0, inf): undetermined, ``crossover`` None, else its upper end), ratios
    before which are crossed (`crossed_by`); ``others``: the other counts its location reads (moving along ``axis``,
    or of base 1; `located_by`); ``slope``: a saturation's bound on its capped change's local log-slope, a multiple of
    its gap above ``leading`` (`chord_slope`; None: not bounded)."""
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
    constant: Fraction | None
    unit: tuple[str, ...]
    conservative: bool
    under: tuple[Stated, ...] = ()
    holds: str = "above"
    regime: str = "any"
    span: tuple[float, float] | None = None
    others: tuple[BaseCount, ...] = ()
    slope: Fraction | None = None

    def __post_init__(self):
        if self.holds not in ("above", "below"):
            raise ValueError(f"crossover holds {self.holds!r}: 'above' or 'below'")
        if self.regime not in REGIMES:
            raise ValueError(f"crossover regime {self.regime!r}: one of {REGIMES}")
        if self.holds == "below" and self.kind not in ("alternatives", "identity", "coverage"):
            raise ValueError(f"a below crossover's terms are alternatives, an identity or a coverage, not {self.kind!r}")
        if self.kind == "rotation" and (self.holds != "above" or not self.base or self.dropped <= self.leading
                                        or self.constant != 1 or self.unit
                                        or any(b.base is None or b.size.get(self.axis) < 0 for b in self.base)):
            raise ValueError(f"{self.tensor} {self.quantity}: a rotation holds above, its dropped exponent past its "
                             "leading one, its cap R = 1 (constant 1, no unit), its R^2 terms known at the base and "
                             "none falling along its axis")
        if self.slope is not None and (self.claim != SATURATED or not self.slope >= 1):
            raise ValueError(f"{self.tensor} {self.quantity}: a slope bounds a saturation's cap, and is at least 1 "
                             "(a vanishing step's chord moves as its relative change)")
        if self.span is not None:
            low, high = self.span
            if (self.kind != "identity" or self.holds != "above" or self.regime != "step one" or self.unit
                    or any(c.bound for c in self.base) or not 0 <= low <= high
                    or self.crossover != (None if high == math.inf and low == 0 else high)
                    or (self.constant is None) != (self.crossover is None) or self.conservative == self.exact):
                raise ValueError(f"{self.tensor} {self.quantity}: a law's crossover is a step-one above identity with "
                                 "no unit argument or bounded count, its crossover its span's upper end (None: "
                                 "undetermined), with a constant where determined, conservative unless exact")

    @property
    def exact(self) -> bool:
        """Whether a finite law places it at one value (`span` a point)."""
        return self.span is not None and self.span[0] == self.span[1]

    @property
    def located_by(self) -> tuple[BaseCount, ...]:
        """Every count its location is computed from."""
        return self.base + self.others

    def unlocated(self) -> "Crossover":
        """It with its location unknown (a law's: undetermined, `span` (0, inf))."""
        if self.span is None:
            return replace(self, crossover=None)
        return replace(self, crossover=None, constant=None, span=(0.0, math.inf), conservative=True)

    def applies(self, step: int) -> bool:
        """Whether it bounds a measurement of the update at optimizer step ``step`` or of the change through it: a "step
        one" crossover step 1's only (a law's included: later steps may dominate or cancel step one's update, so for a
        change through them it is advisory), a "past step one" one later ones (its L the stationary one, which bounds
        steps 2 to k where the partial L_t lies between L(1) and it; a change through k includes step 1, whose crossing
        the past-step-one one is the more conservative of)."""
        if step < 1:
            raise ValueError(f"crossover: optimizer step {step} (steps count from 1)")
        return self.regime == "any" or (self.regime == "step one") == (step == 1)

    def _scaled(self, base: Fraction, exponent: Fraction) -> float | None:
        """A conservative bound on ``crossover * base ** exponent``, not its rounding: the crossover is itself already
        rounded outward, so the product, rounded outward again (`certified.bound`: up for an "above" crossover, down
        for a "below" one), stays on the conservative side of the exact ratio by up to two roundings. None where a
        saturated (inf) crossover meets a factor below 1: its magnitude is lost, so the product may be finite."""
        if self.crossover == math.inf:
            return None if certified.sign_of_log([(base, exponent)]) < 0 else math.inf
        if self.crossover == 0:
            return 0.0
        return certified.bound([(Fraction(self.crossover), Fraction(1)), (base, exponent)], self.holds == "above")

    def min_ratio(self, tolerance: float) -> float | None:
        """The ratio along the axis above which this crossover alone moves the local slope by at most ``tolerance``
        (None: the crossover is unknown): 0 for a "below" one (it bounds the ratio from above, `max_ratio`) or a gap
        within ``tolerance``; the crossover itself for alternatives (a max or min: past it the leading term is all of
        it). A scaled ratio is a conservative bound (`_scaled`), not exact."""
        gap, tolerance = self.leading - self.dropped, Fraction(tolerance)
        if self.holds == "below" or abs(gap) <= tolerance:
            return 0.0
        if self.kind == "alternatives" or self.crossover is None:
            return self.crossover
        if gap < 0:
            raise ValueError(f"{self}: an above crossover of {self.kind} terms whose dropped exponent exceeds the "
                             "leading one has no minimum ratio")
        return self._scaled(gap / tolerance - 1, 1 / (self.power * gap))

    def max_ratio(self, tolerance: float | None = None) -> float | None:
        """The ratio along the axis up to which the derived exponent holds: unbounded for an "above" one; for a "below"
        one its crossover (None: unknown), or, given a slope ``tolerance``, where the local slope departs from
        ``leading`` by it: an identity's with derived constants (a sum whose leading term falls below the dropped one,
        `min_ratio` mirrored; with a unit constant its crossover), a coverage's exact one (`coverage_max_ratio`). A
        scaled ratio is a conservative bound (`_scaled`), not exact."""
        if self.holds != "below":
            return math.inf
        if self.kind == "alternatives" or self.crossover is None or tolerance is None:
            return self.crossover
        if self.kind == "coverage":
            return coverage_max_ratio(self, tolerance)
        if self.constant is None or self.unit:      # a sum's slope needs its constants: unit ones give no slope
            return self.crossover
        gap, tolerance = self.leading - self.dropped, Fraction(tolerance)
        if gap > -tolerance:        # the leading term never falls far enough below the dropped one
            return math.inf
        return self._scaled(-gap / tolerance - 1, 1 / (self.power * gap))

    def crossed_by(self, lowest: float, widest: float, tolerance: float | None = None) -> bool:
        """Whether ratios from ``lowest`` to ``widest`` reach where the derived exponent does not hold (unknown: they
        may): past a "below" one (`max_ratio` at ``tolerance``), or before an "above" one of alternatives (a max or
        min: below it the other term is all of it, `min_ratio`), a law's (`span`: below `min_ratio` at ``tolerance`` its
        slope may depart by more; no tolerance: below the crossover), or at every ratio a rotation's (advisory). Any
        other "above" identity's dropped term only fades: a finite-size bias under an upper bound."""
        if self.holds == "below":
            return (high := self.max_ratio(tolerance)) is None or widest > high
        return (low := self.past_ratio(tolerance)) is None or lowest < low

    def past_ratio(self, tolerance: float | None = None) -> float | None:
        """For an "above" one, the least ratio from which ratios no longer cross it (`crossed_by`; None: unknown): a
        law's `min_ratio` at ``tolerance`` (no tolerance: its crossover), alternatives' crossover, none for a rotation
        (advisory: `finite_width.SATURATION_OWN_STEP`); 0 for any other."""
        if self.kind == "rotation":
            return None
        if self.span is not None:
            return self.crossover if tolerance is None else self.min_ratio(tolerance)
        return self.crossover if self.kind == "alternatives" else 0.0

    @property
    def premised(self) -> bool:
        """Whether its location rests on premised base values (`assumptions.lower_premise`)."""
        return any(s.check in PREMISE_CHECKS for s in self.under)

    @property
    def probed(self) -> bool:
        """A claim reading's or a saturation's (`probe`, `solve._EvalContext.saturate`), not a floored divisor's
        branch change."""
        return self.claim != FLOORED_DIVISOR

    @property
    def stated(self) -> tuple[Stated, ...]:
        unit = self.span is None and (self.constant is None or self.unit)
        return self.under + ((UNIT_CROSSOVER_CONSTANT,) if unit else ())

    def __str__(self) -> str:
        def base(c):
            return "unknown" if c.base is None else c.base if isinstance(c.base, int) else format(c.base, ".6g")
        counts = ", ".join(f"{c.what} = {base(c)}"
                           + (" (an upper bound)" if c.bound else "") for c in self.base) or "no count"
        if self.crossover is None:
            at = "unknown"
        elif self.crossover == math.inf:
            at = f"inf (past the float range) times the base {self.axis}"
        elif not self.unit or self.crossover == 0:
            at = f"{self.crossover:.4g}x the base {self.axis}"
        else:
            at = f"~1e{round(math.log10(self.crossover))}x the base {self.axis}"    # a unit reading: its magnitude
        constant = "unit, not derived" if self.constant is None else f"{float(self.constant):.4g}"
        unit = f"; {', '.join(self.unit)} read at 1" if self.unit else ""
        if self.span is not None:
            under = ", ".join(a.name for a in self.under)
            low, high = self.span
            kind = (f"; exact under {under}" if self.exact else f"; undetermined under {under}"
                    if self.crossover is None else f"; between {low:.4g}x and {high:.4g}x under {under}")
        elif self.kind == "rotation":
            kind = "; where its own step's relative change reaches 1 (a rotation), at most: advisory"
        elif self.kind != "identity":
            kind = f"; its terms are {self.kind}"
        else:
            kind = "".join(f"; identity under {a.name}" for a in self.under)
        steps = "" if self.regime == "any" else f", {self.regime}"
        if self.holds == "below":
            return (f"{self.tensor} {self.quantity}: {self.claim}'s exponent {self.leading} along {self.axis} holds "
                    f"below {at}, {self.dropped} past it (set by {counts}; constant {constant}{unit}{steps})")
        return (f"{self.tensor} {self.quantity}: {self.claim}'s term {self.dropped} along {self.axis} crosses its "
                f"leading {self.leading} at {at} (set by {counts}; constant {constant}{unit}{kind}"
                f"{'' if self.conservative or self.exact else '; not an upper bound'}{steps})")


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
    "A tied or cyclic row (`Reach.mixed`) sums paths V_i, each reading every crossover k reaching the row (a tie's "
    "claim, a cycle mixer's) at most once per forward pass, through z_k = y_k^(kappa_k / p), y_k the claim's power-p "
    "value over its leading term: RMS^2 = sum_ij <V_i, V_j> prod_k z_k^(a_ik + a_jk), a_ik in {0, 1}, with a path Gram "
    "matrix not derived. Its law is RMS^2 = a + sum_j c_j u^j in u = n^(-p gap), to the highest order the widths "
    "identify with one lack-of-fit df (at least the second). The lack-of-fit null is a stated family: y_k = 1 + beta_k "
    "u, each 0 <= beta_k <= its crossover's ratio^(p gap) on its own, nonnegative path correlations, so RMS^2 is a "
    "nonnegative sum of atoms prod_k (1 + beta_k u)^(s_k kappa_k / p), s_k = 0..2; the test keeps the amplitude "
    "beside the lack-of-fit coordinate, whose mean lies in the cone K over the atoms, and rejects only where a "
    "certified lower bound on the two-cone distance n min(d^2(Z, K), d^2(-Z, K)) exceeds Hotelling's p-dimensional "
    "threshold (one gap only). Outside it (cancelling paths, a larger beta, a path reading one crossover twice) the "
    "test may fail a correct mix. a = |sum_i V_i|^2 at the asymptote is positive only where the paths do not cancel "
    "there; the omitted orders bias a, unsigned, and that bias is not in the t-test's threshold. "
    "A tie from a hard min or max switching within the measured widths is not such a mix; the probe cannot tell it "
    "apart (stated, not checked).")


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


MAX_TERMS = 12      # `slope_shift`'s box over a joined law has 2^terms vertices


def slope_shift(reached: Iterable[Reach], ratios, x) -> tuple[float, float] | None:
    """The range a row's crossovers add to its least-squares slope over abscissa ``x`` (at ``ratios`` along their axis),
    each dropped term's coefficient b_k between 0 and its value at its crossover, ratio_k^(p gap_k). Unmixed: the joined
    law RMS^q = a r^(q e) (1 + Sum_k b_k r^(-q g_k)) (`Reach.law`), exact for one crossover; with several, each
    interval's change is extremised over the box's vertices (it is linear-fractional in b). A path mix (`PATH_MIX`):
    RMS^2 is a nonnegative sum of atoms prod_k (1 + b_k u_k)^(s_k kappa_k / p), s_k in {0, 1, 2}, so each interval's
    change of log RMS lies between its atoms' extremes, each k adding at most (kappa_k / p) of its own. The slope is a
    nonnegative combination of the intervals' changes (``x`` ascending). None where no range is derived: a claim that
    is not an identity, a coefficient or crossover not derived, a term past the float range, unmixed laws of different
    powers, over `MAX_TERMS`, or ``x`` not ascending."""
    reached = list(reached)
    if not reached:
        return 0.0, 0.0
    if any(r.crossover.kind != "identity" or r.coefficient is None or r.crossover.crossover is None
           or not math.isfinite(r.crossover.crossover) for r in reached) or len(reached) > MAX_TERMS:
        return None
    x, r = (np.asarray(v, dtype=float) for v in (x, ratios))
    if np.any(np.diff(x) <= 0):
        return None
    weights = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    k = np.cumsum(weights[::-1])[::-1][1:]          # slope = Sum_j k_j (y_j+1 - y_j), k_j = Sum_{i > j} w_i >= 0
    rates = np.array([float(c.crossover.power * (c.crossover.leading - c.crossover.dropped)) for c in reached])
    caps = np.array([c.crossover.crossover for c in reached]) ** rates
    u = np.power.outer(r, -rates)                   # ratios x crossovers
    if not (np.isfinite(caps).all() and np.isfinite(u).all()):
        return None
    if any(c.mixed for c in reached):
        kappas = np.array([float(c.coefficient / c.crossover.power) for c in reached])
        steps = kappas * np.diff(np.log1p(caps * u), axis=0)          # each in both amplitudes (s = 2) at its cap
        return float(k @ np.minimum(steps, 0).sum(axis=1)), float(k @ np.maximum(steps, 0).sum(axis=1))
    laws = {c.law()[0] for c in reached}
    if len(laws) > 1:
        return None
    (q,) = laws
    vertices = np.array(list(itertools.product(*((0.0, c) for c in caps))))
    steps = np.diff(np.log1p(u @ vertices.T) / float(q), axis=0)     # intervals x vertices
    return float(k @ steps.min(axis=1)), float(k @ steps.max(axis=1))


def probe(carried: dict, tensor: str, quantity: str, counts: tuple[BaseCount, ...], axis: str = "t") -> Callable:
    """`claims.core.shifted`'s shift of op ``tensor``'s ``quantity`` rule's readings that carry a crossover in
    ``carried`` ((claim, leading, dropped) exponents, each with its share) along ``axis`` (the ray they are evaluated
    on, `provenance.along_ray`): a share > 0 caps every term at the top rate minus that share of the gap (the claim's
    value lowered, as its dropped term lowers its local slope at a finite size), < 0 raises the top terms by minus it.
    ``counts``: the rule's primitive's base counts."""
    ray = {axis: Fraction(1)}

    def shifted(claim, inputs, terms):
        kinds = {(c.claim, c.leading, c.dropped)
                 for c in crossovers(tensor, quantity, ((claim, tuple(inputs.items())),), counts)} & carried.keys()
        if not kinds:
            return terms
        (share,) = {carried[k] for k in kinds}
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
    not derived. A dropped term above the leading one (a saturation's) raises a row its probes move up."""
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
    below = 1 if step > 0 else -1       # the dropped term below the leading one: moving to it lowers the claim
    if down >= 0 and up >= 0 and max(down, up) > 0 and below * (far - base) <= 0:
        return Reach(target, LOWERS if below > 0 else RAISES, coefficient, why, tied)
    if down <= 0 and up <= 0 and min(down, up) < 0 and below * (far - base) >= 0:
        return Reach(target, RAISES if below > 0 else LOWERS, coefficient, why, tied)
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


CAP = Decimal(10_000)       # beyond it psi and phi are read at the cap (both monotone, e^z past it unused)


def _psi(z: I) -> I:
    """z / (e^z - 1) over z >= 0: 1 at 0, falling."""
    def upper(x):
        if x.is_infinite():
            return ZERO
        x = min(x, CAP)
        return ONE if x == 0 else min(ONE, UP.divide(x, expm1_bounds(x).lo))

    def lower(x):
        return ONE if x == 0 else ZERO if x > CAP else DOWN.divide(x, expm1_bounds(x).hi)
    return I(lower(z.hi), upper(z.lo))


def _phi(y: I) -> I:
    """(e^y - 1) / y over y >= 0: 1 at 0, rising."""
    def lower(x):
        x = min(x, CAP)
        return ONE if x == 0 else max(ONE, DOWN.divide(expm1_bounds(x).lo, x))

    def upper(x):
        return ONE if x == 0 else INF if x > CAP else UP.divide(expm1_bounds(x).hi, x)
    return I(lower(y.lo), upper(y.hi))


def _h_upper(draws: Decimal, y: Decimal) -> Decimal:
    """An upper bound on h = P (e^y - 1) / (e^(P y) - 1) <= 1 at (P, y) (it falls in both: an upper bound over a box
    from its least corner)."""
    if y == 0 or draws == 1:
        return ONE
    z = min(DOWN.multiply(draws, y), CAP)
    return min(ONE, UP.divide(UP.multiply(draws, expm1_bounds(y).hi), expm1_bounds(z).lo))


def _ratio(u: float | Decimal) -> float:
    """e^u rounded down to a float; inf where e^u exceeds the largest float."""
    bound = exp_bounds(Decimal(u)).lo
    ratio = float(bound)
    return ratio if ratio == math.inf or Decimal(ratio) <= bound else math.nextafter(ratio, 0)


COVERAGE_STEPS = 100_000        # a search that neither departs nor certifies within it is undetermined
COVERAGE_RESOLUTION = 1e-12     # in log ratio: the search's last undecided interval


def coverage_max_ratio(c: Crossover, tolerance: float) -> float | None:
    """The ratio along ``c``'s axis up to which its coverage p = 1 - (1 - q)^P keeps its local slope within
    ``tolerance`` of 0 (None: a base unknown, or the search undetermined within `COVERAGE_STEPS` / its left tail
    uncertified; inf: certified beyond every representable ratio; below 1: the base is already past the departure).
    On the ray r (log r = u) P = P0 r^a, q = q0 r^b (a: P's exponent, b = ``c.dropped`` - a, P q shrinking: a + b < 0),
    y = -log(1 - q), the slope d log p / du = a psi(P y) + b h = psi(P y) (a + b phi(y)) (h = phi(y) psi(P y), psi(P y)
    <= h <= 1; d log(P y) / du = a + b phi(y)), over the ray where q <= 1 and P >= 1. It is not monotone in general,
    so the first departure is found left to right: float points propose intervals, and an interval is certified where
    an outward-rounded bound on |slope| over it (`intervals`: P and y monotone in u, psi falling and phi rising) stays
    within ``tolerance``, an infinite end by its limit bound. The result is the certified prefix's end, rounded down: at
    a point whose |slope| provably exceeds the tolerance, or after an undecided interval narrower than
    `COVERAGE_RESOLUTION` (conservative)."""
    covered, draws = c.base
    if covered.base is None or draws.base is None:
        return None
    a, b = Fraction(draws.size.get(c.axis)), Fraction(c.dropped) - Fraction(draws.size.get(c.axis))
    if draws.base < 1 or covered.base > draws.base or a + b >= 0:
        raise DerivationError(f"{c}: a coverage needs P >= 1 and q <= 1 at the base and P q shrinking along its axis")
    A, B, P0, Q0 = I.of(a), I.of(b), I.of(draws.base), I.of(Fraction(covered.base) / Fraction(draws.base))
    bound = Decimal(tolerance)

    @cache
    def at(u: float | I) -> tuple[I, I]:        # (P, y); endpoint boxes intersect the exact ray's domain
        point = start if lows and u == low else u
        point = point if isinstance(point, I) else I.of(point)
        P, q = P0 * exp(A * point), Q0 * exp(B * point)
        if isinstance(u, I) or (lows and u == low):
            P, q = I(max(P.lo, ONE), P.hi), I(q.lo, min(q.hi, ONE))
            if P.lo > P.hi or q.lo > q.hi:
                raise ArithmeticError("coverage endpoint enclosure misses the ray")
        return P, I(neg_log1m_bounds(q.lo).lo, neg_log1m_bounds(q.hi).hi)

    def parts(P: I, y: I) -> tuple[I, I]:   # psi(P y) and a + b phi(y)
        return _psi(P * y), A + B * _phi(y)

    def most(u1: float, u2: float | I) -> Decimal:        # an upper bound on |slope| over [u1, u2]
        (p1, y1), (p2, y2) = at(u1), at(u2)
        P, y = I(min(p1.lo, p2.lo), max(p1.hi, p2.hi)), I(min(y1.lo, y2.lo), max(y1.hi, y2.hi))
        # b < 0 and a + b < 0 imply d log(P y) / du = a + b phi(y) < 0.
        z = I((p2 * y2).lo, (p1 * y1).hi) if b < 0 else P * y
        psi, rate = _psi(z), A + B * _phi(y)
        return min((psi * rate).magnitude(), (A * psi + B * I(psi.lo, _h_upper(P.lo, y.lo))).magnitude())

    def departs(u: float) -> bool:
        psi, rate = parts(*at(u))
        return (psi * rate).distance() > bound

    def left_tail_holds(u: float) -> bool:
        # b >= 0 > a: where a + b phi(y) < 0, P y falls in u, so on (-inf, u] |slope| <= max(-a, b e^y) psi(P y) at u
        # (h <= psi(P y) e^y)
        P, y = at(u)
        psi, rate = parts(P, y)
        factor = max(A.lo.copy_negate(), (B * exp(y)).hi)
        return rate.hi < 0 and (I(ZERO, factor) * psi).hi <= bound

    def holds_beyond(u: float) -> bool:
        # b < 0 <= a: where a + b phi(y) <= 0, P y falls for good, so beyond u psi(P y) >= psi at u and h in [psi, 1]:
        # the slope lies in [a psi + b, a + b psi]
        psi, rate = parts(*at(u))
        least = I(psi.lo, psi.lo)
        return rate.hi <= 0 and max((A * least + B).magnitude(), (A + B * least).magnitude()) <= bound

    # Enclose the exact ray ends before proposing float search points inside them.
    lp0 = I(ln_bounds(P0.lo).lo, ln_bounds(P0.hi).hi)
    lq0 = I(ln_bounds(Q0.lo).lo, ln_bounds(Q0.hi).hi) if Q0 != I(ONE, ONE) else I(ZERO, ZERO)
    lows, highs = [], []
    for end, rate in ((-lq0, b), (lp0, -a)):
        if rate:
            (lows if rate < 0 else highs).append(end * I.of(1 / rate))
    lower = I(max(e.lo for e in lows), max(e.hi for e in lows)) if lows else I(-INF, -INF)
    upper = I(min(e.lo for e in highs), min(e.hi for e in highs)) if highs else I(INF, INF)
    low, high = float(lower.hi), float(upper.lo)
    if math.isfinite(low) and Decimal(low) < lower.hi:
        low = math.nextafter(low, math.inf)
    if math.isfinite(high) and Decimal(high) > upper.lo:
        high = math.nextafter(high, -math.inf)
    start = I(lower.lo, Decimal(low))
    finish = I(Decimal(high), upper.hi)
    if low == -math.inf:
        low = min(high, 0.0) - 1
        for _ in range(COVERAGE_STEPS):
            if left_tail_holds(low):
                break
            low = 2 * low
        else:
            return None
    u, width = low, 1.0
    for _ in range(COVERAGE_STEPS):
        if high == math.inf and holds_beyond(u):
            return math.inf
        end = min(u + width, high)
        if most(u, finish if end == high else end) <= bound:
            if end == high:
                return _ratio(upper.lo)
            u, width = end, 2 * width
        elif departs(u) or end - u < COVERAGE_RESOLUTION:
            return _ratio(lower.lo if lows and u == low else u)
        else:
            width = (end - u) / 2
    return None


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
                    *located, others = min(found, key=lambda p: math.inf if p[1] is None else p[1])
                    out.append(Crossover(tensor, quantity, axis, claim.name, claim.terms_kind, top, rate, *located,
                                         under=(claim.identity_under,) if claim.identity_under else (),
                                         others=others))
    return list(dict.fromkeys(out))


def parallel_share(share: Fraction) -> Stated:
    """The premise a cap's slope rests on (`chord_slope`, `assumptions.Assumptions.parallel_share`)."""
    return Stated("parallel share", (
        f"Every saturating op's input u steps by v with |u . v| / (|u| |v|) <= {share}, the same share at every size, "
        f"its divisor has no floor and any gain is uniform (its init, at a first step): the direction turns by a chord "
        f"of log-slope in (0, {float(chord_slope(share)):.6g}] in the relative change (`chord_slope`). Not derived: "
        "each example's gradient is transverse, a batch's summed step and upstream steps need not be; refused where a "
        "step not linear in its gradient moves u (`nonlinearly_moved`)."))


def nonlinearly_moved(op: Op, assumptions) -> bool:
    """Whether a step not linear in its gradient may move ``op``'s inputs (`Assumptions.nonlinear_steps`): their
    share along the input is then not bounded by a declared one (a sign step is not transverse)."""
    moving = {o.param.name for o in Graph.upstream_ops(op.inputs) if o.param is not None and o.param.trainable}
    return bool(moving) and (assumptions.nonlinear_steps is None or bool(moving & set(assumptions.nonlinear_steps)))


def saturated(tensor: str, quantity: str, term, cap, slope: Fraction | None = None,
              share: Fraction | None = None) -> list[Crossover]:
    """Per axis on which ``term`` grows faster than ``cap``, the crossover of a change read at ``cap`` (`SATURATED`):
    a min of the two whose meeting is unlocated, its cap's ``slope`` (`Crossover.slope`) resting on the parallel
    ``share`` its op bounds it at. Exact on each axis's ray; a joint-only binding (a term min(width,
    depth) under cap 1) is not recorded, and nothing here shows the cap binds at the sizes measured. A norm's is a
    rotation's; a route's caps a margin-based flip probability (a shift common to every score flips nothing): the
    symbolic minimum is what they share."""
    under = (SATURATED_CHANGE,) + (() if slope is None else (parallel_share(share),))
    return [Crossover(tensor, quantity, axis, SATURATED, "alternatives", cap.get(axis), term.get(axis), (), None, 1,
                      None, (), False, under, slope=slope)
            for axis in sorted(term.axes | cap.axes) if term.get(axis) > cap.get(axis)]


def rotation_ratio(c: Crossover) -> float | None:
    """The least ratio along ``c``'s axis from which its relative change, sqrt(sum_b b.base r^b.size) over its R^2
    terms, is at least 1 (rounded up; 0: at the base already or below; inf: never). The terms grow along the axis, so
    the root is bracketed and bisected on log r, its upper end kept."""
    terms = [(Fraction(b.base), Fraction(b.size.get(c.axis))) for b in c.base]

    def reaches(r: Fraction) -> bool:
        return sum(base * Fraction(certified.bound([(r, size)], False)) for base, size in terms) >= 1
    if reaches(Fraction(1, 2 ** 60)):
        return 0.0
    if not any(size > 0 and base > 0 for base, size in terms):
        return math.inf
    low, high = Fraction(1, 2 ** 60), Fraction(1)
    while not reaches(high):
        low, high = high, high * 2 ** 16
        if high > 2 ** 1000:
            return math.inf
    while high / low > 1 + Fraction(1, 2 ** 20):
        middle = Fraction(certified.bound([(low * high, Fraction(1, 2))], True))
        low, high = (low, middle) if reaches(middle) else (middle, high)
    return float(certified.bound([(high, Fraction(1))], True))


SLOPE_GRID = Fraction(1, 10**9)     # `chord_slope`'s outward rounding


def chord_slope(share: float | Fraction) -> Fraction:
    """The supremum over R > 0 and |p| <= ``share`` < 1 of d log|dy| / d log R, dy the change of the direction u / |u|
    (|u| = 1) under a step R v (|v| = 1, u . v = p): |dy|^2 = 2 (1 - (1 + R p) / D), D = sqrt(1 + 2 R p + R^2), whose
    log-slope (D + 1 + R p) / (2 D^2) is positive and falls to 0 as R grows; transverse (p = 0) at most 1, its value as
    R -> 0. Its p-derivative has the sign of R^2 - 1 - D, so a maximum inside p's range lies on D = R^2 - 1, where the
    slope is (D + 1) / (4 D), largest at the least D, on p = -share: the supremum is the largest of 1 and the slope at
    p = -share's stationary points, the real roots t = (R - share) / s (s^2 = 1 - share^2) of
    (share (t^2 - 1) - 2 s t)^2 = t^2 (1 + t^2) with R > 0 (a squared root's spurious ones read a slope, no more),
    rounded up past `SLOPE_GRID` (stationary, a root's float error moves it to second order)."""
    if not 0 <= share < 1:
        raise ValueError(f"parallel share {share}: in [0, 1) (at 1 the step may cancel its input)")
    share = float(share)
    s = math.sqrt(1 - share * share)
    side = np.poly1d([share, -2 * s, -share])
    best = Fraction(1)
    for t in (side * side - np.poly1d([1, 0, 1, 0, 0])).roots:
        r = share + s * t.real
        if abs(t.imag) < 1e-9 and r > 0:
            d = math.sqrt(1 - 2 * r * share + r * r)
            best = max(best, Fraction(math.floor((d + 1 - r * share) / (2 * d * d) / SLOPE_GRID) + 2) * SLOPE_GRID)
    return best


def _end(c, high: bool) -> Fraction:
    """A term constant, or the high or low end of its `claims.core.Enclosure`."""
    return Fraction(c) if isinstance(c, Fraction | int) else c.hi if high else c.lo


def _read(claim, name: str, value, counts: tuple[BaseCount, ...]) -> BaseCount:
    """The count ``claim``'s argument ``name`` of exponent ``value`` reads: the one the primitive gives, unknown where
    none or several with different base values read it."""
    found = [c for c in counts if c.reads(name, value)]
    if len({c.base for c in found}) == 1:
        return found[0]
    why = "no base count from its primitive" if not found else f"read by {len(found)} counts of different base values"
    return BaseCount(name, f"{claim.name}'s {name} ({why})", value, None)


def _pair(claim, inputs, ray, j: int, k: int, gap: Fraction, counts: tuple[BaseCount, ...]):
    """(base, crossover, power, constant, unit, conservative, others) of leading term j over dropped term k, or None
    where no count fixed along ``ray`` sets it; ``others``: the rest of the counts the location reads."""
    lead, drop = dict(claim.terms[j]), dict(claim.terms[k])
    diff = {name: lead.get(name, 0) - drop.get(name, 0) for name in sorted(lead.keys() | drop.keys())}
    diff = {name: c for name, c in diff.items() if c}
    read = {name: _read(claim, name, inputs[name], counts) for name in diff if name in claim.counts}
    fixed = tuple(c for name, c in read.items() if inputs[name].at(ray) == 0 and c.base != 1)
    if not fixed:
        return None
    # the smallest ratio of the terms' constants (an enclosure's low end leading, high end dropped): the latest crossover
    constant = None if claim.term_constants is None else _end(claim.term_constants[j], False) / _end(
        claim.term_constants[k], True)
    unit = tuple(name for name in diff if name not in claim.counts)
    crossover = None
    if all(c.base is not None for c in read.values()):      # prod base^-diff/gap constant^-1/(power gap), rounded up
        terms = [(Fraction(c.base), -Fraction(diff[name]) / gap) for name, c in read.items()]
        crossover = certified.bound([*terms, (constant or Fraction(1), -1 / (claim.power * gap))], True)
    conservative = (claim.terms_kind == "identity" and constant is not None and not unit
                    and all(diff[name] < 0 for name, c in read.items() if c.bound))
    others = tuple(dict.fromkeys(c for c in read.values() if c not in fixed))
    return fixed, crossover, claim.power, constant, unit, conservative, others
