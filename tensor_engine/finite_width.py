"""The finite-width law of a sign or first-step Adam update's action on its own input (P300 (8), (10)), and per read
of a derivation (`Transform.action_law`): where its two terms meet, and per width the side, lr drift and step.

For U = G / (|G| + eps), fan-in n, conditionally Gaussian columns, P_eff declared (`effective_positions`),
u = eps / sqrt(Var G) and r the share of moving rows:

    A^2 = E ||U x||^2 / m = r <s> (C n^2 + V n),   C = m1^2 / P_eff,   V = m2 + (m3 - m2 - m1^2) / P_eff,

m1 = E[Z F], m2 = E[F^2], m3 = E[Z^2 F^2], F = Z / (|Z| + u), Z ~ N(0, 1). At u = 0 the terms have equal energy at
h = pi P_eff / 2 - 1 (slope 3/4). The derived lr holds the term leading along the axis (the coherent one where the
fan-in grows, the own one where it shrinks: the read's crossover says which), within a tolerance from that side's onset
(P300 (14)). A conditional step-one prediction: it moves no exponent or coefficient."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from typing import ClassVar, NamedTuple

from scipy import integrate

from . import primitives, provenance
from .assumptions import Stated
from .claims import SIGN_UPDATE_COHERENCE
from .crossover import BaseCount, Crossover
from .effective_positions import EffectivePositions
from .errors import DerivationError
from .param_geometry import tied_streams
from .roles import containing

FIRST_STEP_SIGN_LAW = Stated(
    "first-step sign action law",
    "A conditional prediction of step one: a sign or first-step Adam update's action on its own input is its "
    "conditionally Gaussian law at init (`finite_width.SignAction`) at the declared input law's P_eff (or bracket) "
    "and the declared damping u = eps / sqrt(Var G), one value for every row, both fixed along the axis: u is where "
    "eps tracks the row gradient's RMS (the derived eps tracks its exponent; the RMS's finite-size departure from it, "
    "under which a ratio u_0 is crossed, is not derived). Advisory past step one (P_eff not derived past init, P300 "
    "T1); no error bound for non-Gaussian inputs. Not derived for a parameter kept on a manifold, whose step adds a "
    "projection and retraction the law does not read.")

BEFORE, AFTER, UNDETERMINED_SIDE = "before", "after", "undetermined side"
COHERENT, OWN = Fraction(1), Fraction(1, 2)     # the exponents in the fan-in of A's two terms


def _moment(f, u: float) -> float:
    """E f(|Z|, u) over Z ~ N(0, 1), by quadrature."""
    value, _ = integrate.quad(lambda z: f(z, u) * math.exp(-z * z / 2), 0, math.inf, epsabs=0, epsrel=1e-13)
    return value * math.sqrt(2 / math.pi)


class Onsets(NamedTuple):
    """The fan-ins from which (the coherent term held) or up to which (the own term) the action is within a tolerance
    of the held term (P300 (14)): in amplitude, in the lr that holds the step, and in local slope."""
    amplitude: float
    lr: float
    slope: float


@dataclass(frozen=True)
class SignAction:
    """The law at ``positions`` (P_eff) and ``damping`` u = eps / sqrt(Var G) (0: the sign limit). As a first-step
    law (`Transform.action_law`) it reads ``claim``'s crossover, replacing its count ``reads`` by P_eff; a bounded
    input law bounds P_eff by that count (a use selects a routed member at most once). Its point methods (meeting,
    side, ...) are at ``positions.inverse``, which an approximate one (a bracket's midpoint) refuses; `report` and
    `declare` read the law at its `ends`, bounds where `bounds` says."""
    positions: EffectivePositions
    damping: float = 0.0
    claim: ClassVar[str] = SIGN_UPDATE_COHERENCE.name
    reads: ClassVar[str] = "positions"
    terms: ClassVar[tuple[Fraction, Fraction]] = (COHERENT, OWN)

    def __post_init__(self):
        if not (math.isfinite(self.damping) and self.damping >= 0):
            raise ValueError(f"damping {self.damping}: eps / sqrt(Var G) is finite and nonnegative")

    @cached_property
    def moments(self) -> tuple[float, float, float]:
        """(m1, m2, m3) = (E[Z F], E[F^2], E[Z^2 F^2])."""
        if self.damping == 0:
            return math.sqrt(2 / math.pi), 1.0, 1.0
        return (_moment(lambda z, u: z * z / (z + u), self.damping),
                _moment(lambda z, u: (z / (z + u)) ** 2, self.damping),
                _moment(lambda z, u: z ** 4 / (z + u) ** 2, self.damping))

    @property
    def coherent(self) -> float:
        """C P_eff = m1^2: the n^2 term's constant per effective position."""
        return self.moments[0] ** 2

    @property
    def own(self) -> float:
        """V: the n term's constant."""
        if self.positions.approximate:
            raise ValueError("P_eff is known only to its bracket: read the law at its ends (`SignAction.ends`)")
        m1, m2, m3 = self.moments
        return m2 + (m3 - m2 - m1 * m1) * self.positions.inverse

    @property
    def ends(self) -> tuple[SignAction, SignAction]:
        """The law at the ends of P_eff's interval (`EffectivePositions.span`: an estimate's unless `certified`), lower
        meeting first."""
        low, high = self.positions.span
        return tuple(replace(self, positions=replace(self.positions, inverse=x, error=0.0, approximate=False))
                     for x in (high, low))

    @property
    def fixed_rms(self) -> bool:
        """Whether the step's RMS is fixed under the law: a sign step's (every moving entry +-1)."""
        return self.damping == 0

    @property
    def bounded(self) -> bool:
        """Whether its input law establishes P_eff <= the read's ``reads`` count (`EffectivePositions.bounded`)."""
        return self.positions.bounded

    @property
    def bounds(self) -> tuple[bool, bool]:
        """Which of its `ends` bound P_eff (`EffectivePositions.bounds`), in their order."""
        return self.positions.bounds[::-1]

    @property
    def certified(self) -> bool:
        """Whether its `ends` bound P_eff (`EffectivePositions.certified`)."""
        return self.positions.certified

    def constant(self, held: Fraction = COHERENT) -> float:
        """The ``held`` term's constant over the other's, C P_eff / V or its inverse (`Crossover.constant`)."""
        return (self.coherent / self.own) ** (1 if held == COHERENT else -1)

    @property
    def count(self) -> float:
        return self.positions.value

    @property
    def what(self) -> str:
        return f"P_eff ({self.positions.law})"

    @property
    def stated(self) -> tuple[Stated, ...]:
        return self.positions.stated + (FIRST_STEP_SIGN_LAW,)

    def misses(self, graph, op, init: dict) -> str | None:
        """Why the law is not derived for the read ``op`` at init ``init`` (`EffectivePositions.misses`), or None."""
        return self.positions.misses(graph, op, init)

    def at(self, graph, op, init: dict) -> SignAction:
        """The law as it reads the covered read ``op``, its premises that read's (`EffectivePositions.at`)."""
        return replace(self, positions=self.positions.at(graph, op, init))

    @property
    def meeting(self) -> float:
        """h = V / C: the fan-in at which the two terms are equal (inf: no coherent term)."""
        return math.inf if self.positions.inverse == 0 else self.own / (self.coherent * self.positions.inverse)

    def action_sq(self, fan_in: float, s: float = 1.0) -> float:
        """A^2 at fan-in ``fan_in`` and input mean square ``s``, over all output rows (the still ones' zero)."""
        return self.positions.moving * s * (self.coherent * self.positions.inverse * fan_in ** 2 + self.own * fan_in)

    def side(self, fan_in: float) -> str:
        return BEFORE if fan_in < self.meeting else AFTER

    def slope(self, fan_in: float) -> float:
        """d log A / d log n = 1 - h / (2 (n + h)): from 1/2 far below the meeting to 1 far above."""
        h = self.meeting
        return 0.5 if h == math.inf else 1 - h / (2 * (fan_in + h))

    def delivered(self, fan_in: float, base: float, held: Fraction = COHERENT) -> float:
        """(A(n) / n^held) / (A(b) / b^held): the step at ``fan_in`` over the one at ``base`` under an lr that holds
        the ``held`` term (the coherent one: P300's base transfer)."""
        return (base / fan_in) ** float(held) * math.sqrt(self.action_sq(fan_in) / self.action_sq(base))

    def onsets(self, tolerance: float, held: Fraction = COHERENT) -> Onsets:
        """P300 (14) at relative ``tolerance`` (the slope's: absolute), z the other term's energy over the ``held``
        one's: h / n <= z with the coherent term held, n / h <= z with the own one."""
        h = self.meeting
        bounds = ((1 + tolerance) ** 2 - 1, (1 - tolerance) ** -2 - 1, 2 * tolerance / (1 - 2 * tolerance))
        return Onsets(*(h / z if held == COHERENT else h * z for z in bounds))


@dataclass(frozen=True)
class Width:
    """One requested ratio of a read: its fan-in there, its ``side`` of the meeting in fan-in (`UNDETERMINED_SIDE`
    inside a bracketed meeting's interval), ``lr_drift`` (the local slope along the axis of the lr that holds the step
    minus the derived lr's, 0 far on the side the derived lr holds) and ``step`` (the delivered step over the base
    build's under the derived lr), each an interval (a point at an exact P_eff)."""
    ratio: float
    fan_in: float
    side: str
    lr_drift: tuple[float, float]
    step: tuple[float, float]


@dataclass(frozen=True)
class Read:
    """A read's finite-width reading, a conditional prediction of step one (its ``law``'s input law and declared
    damping): the use ``tensor`` of ``param`` along ``axis``, ``held`` (the fan-in exponent of the term its derived lr
    holds there, its crossover's leading one: `COHERENT` after the meeting, `OWN` before), the ``crossover`` ratios
    where its fan-in is the meeting, its ``onsets`` (fan-ins) at ``tolerance`` on the held side and each requested
    width, each at the ends of P_eff's interval (`SignAction.ends`); ``undetermined``: why its crossover is not derived
    (no law where the law's premise misses it, ``param`` is kept on a manifold or its step sums other uses' gradients,
    tied or shared, whose joint update law is not declared)."""
    param: str
    tensor: str
    axis: str
    base_fan_in: float | None
    law: SignAction | None = None
    held: Fraction | None = None
    crossover: tuple[float, float] | None = None
    tolerance: float | None = None
    onsets: tuple[Onsets, Onsets] | None = None
    widths: tuple[Width, ...] = ()
    undetermined: str | None = None

    def __str__(self) -> str:
        if self.undetermined:
            return f"{self.param} lr ({self.tensor}): {self.undetermined}"
        low, high = self.law.ends
        at = ", ".join(f"{w.ratio:g}x {w.side} (lr drift {_shown(w.lr_drift, '+.3f')}, step {_shown(w.step, '.3g')} "
                       "of the base's)" for w in self.widths)
        premises = ", ".join(s.name for s in self.law.positions.stated)
        if self.law.positions.error is None:
            premises += (" (an estimate of unestimated error: P_eff read at its certified bracket)"
                         if self.law.positions.bracket else " (an estimate of unestimated error: P_eff not bounded, no "
                         "side decided)")
        elif not self.law.certified:
            bound = [f"its {end} end a bound" for end, b in zip(("lower", "upper"), self.law.bounds) if b]
            premises += f" (P_eff's interval an estimate, {bound[0] if bound else 'not a bound'})"
        term, where = ("coherent", "from") if self.held == COHERENT else ("own", "up to")
        return (f"{self.param} lr ({self.tensor}), a step-one prediction conditional on {premises} and the declared "
                f"damping u = {self.law.damping:g}: {self.law.what} {_shown((low.count, high.count), '.4g')}, the "
                f"derived lr holds the {term} term, leading {where} fan-in "
                f"{_shown((low.meeting, high.meeting), '.4g')} ({_shown(self.crossover, '.4g')}x the base "
                f"{self.axis}; lr within {self.tolerance:g} {where} fan-in "
                f"{_shown(_span(o.lr for o in self.onsets), '.4g')}); {at}")


def _shown(span: tuple[float, float], spec: str) -> str:
    low, high = (format(x, spec) for x in span)
    return low if low == high else f"{low} to {high}"


def _span(values) -> tuple[float, float]:
    values = tuple(values)
    return min(values), max(values)


def _fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = next((c for c in primitives.of(op).base_counts(op, graph) if c.input == "fan_in"), None)
    return None if count is None or count.base is None else count


def _for(read: str, declared):
    """A declared input for the read ``read``: its own (a mapping by output name) or every read's."""
    return declared.get(read) if isinstance(declared, Mapping) else declared


def _laws(d, optimizer, declared, options) -> tuple[list, dict[str, str]]:
    """((op, law or None, fan-in or None, why its step-one crossover is undetermined or None) per use with a first-step
    law at its declared inputs (``declared`` and each of ``options``: for every read, or by output name) or carrying a
    hard crossover such a law reads (`_hard`), the claims the laws read with the count each replaces). Undetermined:
    no law or fan-in there, the law's premise misses it, its parameter is kept on a manifold, or its step sums other
    gradient terms than this use's (several uses; a depth-tied use repeated over layers, `tied_streams`). A covered
    use's law carries its premises there (`SignAction.at`). Refused: a derivation already declared, a name or
    declaration no use has a law at; a P_eff wholly above the bound its law establishes, the law's count ``reads`` (an
    interval reaching past it is kept: its part within the bound may hold the value)."""
    if any(c.span is not None for cs in d.crossovers.values() for c in cs):
        raise DerivationError("the derivation already carries a first-step law's crossovers (`finite_width.declare`): "
                              "declare and report on the undeclared derivation")
    init = provenance.zero_set(d)
    held = containing(d.graph)
    found = []
    for op in d.graph.ops:
        if op.param is None or op.param.name not in d.params:
            continue
        given = _for(op.output.name, declared)
        result = d.params[op.param.name]
        transform = optimizer.transform_for(result.param, result.geometry)
        law = None if given is None else transform.action_law(
            result.geometry, given, **{name: _for(op.output.name, value) for name, value in options.items()})
        found.append((op, given, transform, law, _fan_in(op, d.graph)))
    claims = {law.claim: law.reads for *_, law, _ in found if law is not None}
    hard = {c.tensor for cs in d.crossovers.values() for c in cs if _hard(c, claims)}
    out = []
    with provenance.memoized(init):             # the init provenance once for every read
        for op, given, transform, law, count in found:
            if law is None or count is None:
                if op.output.name in hard:
                    why = ("no input law is declared for it" if given is None else
                           f"its transform {transform.name} has no first-step law at the declared input "
                           "(`Transform.action_law`)" if law is None else "its fan-in at the base build is unknown")
                    out.append((op, None, count, f"crossover undetermined: {why}"))
                continue
            name, result = op.param.name, d.params[op.param.name]
            missed = law.misses(d.graph, op, init)
            law = law if missed is not None else law.at(d.graph, op, init)
            streams, varies = tied_streams(d.graph, op, held)
            why = None
            if missed is not None:
                why = f"needs a declared joint input/cotangent law ({missed})"
            elif optimizer.manifold_for(result.param, result.geometry) is not None:
                why = (f"{name} is kept on a manifold, whose projected and retracted step the first-step law does not "
                       "read: its action is not derived")
            elif (shared := len(result.geometry.routed)) > 1:
                why = (f"{name} has {shared} uses (tied or shared), whose gradients its step sums: needs a declared "
                       "joint update law across them")
            elif len(streams) > 1:
                why = (f"{name} is depth-tied in several streams' blocks ({', '.join(streams)}), where how often its "
                       "step repeats this use is not derived: needs a declared joint update law across them")
            elif varies:
                layers = d.graph.base_depths.get(streams[0], "unknown")
                why = (f"{name}'s step sums this use's gradient at each layer of {streams[0]} it is tied across "
                       f"({layers} at the base build, `ParamGeometry.uses`): needs a declared joint update law across "
                       "them")
            why = None if why is None else f"crossover undetermined: {why}"
            bound = next((b for b in primitives.of(op).base_counts(op, d.graph) if b.input == law.reads), None)
            least = law.ends[0].positions       # compared as 1/P_eff: 1 / (1 / T) need not round back to T
            if (why is None and law.bounded and bound is not None and bound.base is not None
                    and least.inverse < 1 / bound.base):
                raise DerivationError(f"{op.output.name}: the {law.what} {least.value:g} exceeds {bound.what} = "
                                      f"{bound.base}, which its input law bounds it by")
            out.append((op, law, count, why))
    lawful = {op.output.name for op, law, *_ in out if law is not None}
    named = set().union(*(given for given in (declared, *options.values()) if isinstance(given, Mapping)))
    if unknown := sorted(named - lawful):
        raise DerivationError(f"declared inputs for {unknown[:3]}: no use there has a first-step law at its input "
                              "(`Transform.action_law`) and a fan-in")
    if not lawful:
        raise DerivationError(f"declared {type(declared).__name__}: no use has a first-step law at it "
                              "(`Transform.action_law`) and a fan-in")
    return out, claims


def _hard(c: Crossover, claims) -> bool:
    """Whether ``c`` is a hard-count crossover of one of ``claims`` applying at step one (above, every step)."""
    return c.claim in claims and c.holds == "above" and c.regime == "any"


def _readable(c: Crossover, law, fan_in: BaseCount | None = None) -> bool:
    """Whether ``law`` reads ``c`` (`_unread`)."""
    return c.claim == law.claim and _unread(c, law, fan_in) is None


def _check(d, op, law, fan_in: BaseCount, axis: str) -> None:
    """Refuses a read whose fan-in changes along ``axis`` but the derivation has no crossover there ``law`` reads,
    saying why (`declare` and `report` share it)."""
    ray = {axis: Fraction(1)}
    found = {c for cs in d.crossovers.values() for c in cs
             if c.tensor == op.output.name and c.claim == law.claim and c.axis == axis}
    if any(_hard(c, {law.claim}) for c in found):      # read, or undetermined along the axis
        return
    hard = next((b for b in primitives.of(op).base_counts(op, d.graph) if b.input == law.reads), None)
    if hard is not None and hard.base == 1 and hard.size.at(ray) == 0:
        why = ("its trace records one use per step, where P_eff is 1 under every input law (P300 (8)) and no "
               "crossover is recorded")
    elif found:
        why = "; ".join(sorted({_unread(c, law, fan_in) for c in found}))
    else:
        why = f"no {law.claim} crossover is recorded"
    raise DerivationError(f"{op.output.name}: the {law.what} has no crossover along {axis} to read: {why}")


def _unread(c: Crossover, law, fan_in: BaseCount | None = None) -> str | None:
    """Why ``law`` does not read ``c`` of its claim (None: it does): above, every step, no unit, the count it replaces
    fixed along the axis and the fan-in (where known) changing along it."""
    ray = {c.axis: Fraction(1)}
    if c.holds != "above":
        return "its crossover holds below"
    if c.regime != "any":
        return f"its crossover bounds {c.regime} only"
    if c.unit:
        return f"its crossover reads {', '.join(c.unit)} at 1"
    if not any(b.input == law.reads and b.size.at(ray) == 0 for b in c.base):
        return f"P_eff is not fixed along {c.axis} (no fixed {law.reads} count sets its crossover there)"
    if fan_in is not None and fan_in.size.at(ray) == 0:
        return f"its fan-in is fixed along {c.axis}"
    return None


def _along(c: Crossover, law, fan_in: BaseCount) -> str | None:
    """Why the covered read's hard crossover ``c`` is undetermined along its axis (None: ``law`` reads it)."""
    why = _unread(c, law, fan_in)
    return None if why is None else f"crossover along {c.axis} undetermined: {why}: needs a declared law along it"


def _held(found, law, fan_in: BaseCount, axis: str) -> Fraction:
    """The fan-in exponent of the law's term the derived lr holds along ``axis``: the one whose exponent there is the
    leading one of the read's crossovers ``found`` (the term its rule read)."""
    rate = fan_in.size.at({axis: Fraction(1)})
    held = {term for c in found for term in law.terms if term * rate == c.leading}
    if len(held) != 1:
        raise DerivationError(f"{fan_in.what}: its crossovers along {axis} lead with exponents "
                              f"{sorted({c.leading for c in found})}, not one of the {law.claim} law's terms'")
    return held.pop()


def _crossing(law, fan_in: BaseCount, axis: str) -> float:
    """The ratio along ``axis`` at which the fan-in is the law's meeting."""
    return (law.meeting / fan_in.base) ** (1 / float(fan_in.size.at({axis: Fraction(1)})))


def _declared(c: Crossover, law, fan_in: BaseCount) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) read at step one by ``law``: where the fan-in is its meeting, over P_eff's interval
    (`SignAction.ends`), its upper end with that end's constant (its leading term's over the dropped one's), a bound
    where that end is (`SignAction.bounds`), exact where both are and meet; past step one it stays."""
    (low, *_), (high, upper, bound) = sorted(((_crossing(end, fan_in, c.axis), end, b)
                                              for end, b in zip(law.ends, law.bounds)), key=lambda p: p[0])
    base = tuple(BaseCount(law.reads, f"{c.tensor}'s {law.what}", b.size, upper.count) if b.input == law.reads else b
                 for b in c.base)
    constant = upper.constant(_held((c,), law, fan_in, c.axis))
    bound = bound and (low != high or law.certified)       # a point is exact only where both ends are bounds
    first = replace(c, base=base, crossover=high, constant=constant, conservative=bound,
                    under=tuple(dict.fromkeys(c.under + law.stated)), regime="step one", span=(low, high))
    return first, replace(c, regime="past step one")


def _undetermined(c: Crossover, reads: str, record: Stated) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) at step one where no law covers its read: undetermined (`Crossover.span` (0, inf),
    crossed at every ratio), the count ``reads`` a law would replace unknown, its read recorded in ``record``; past
    step one it stays."""
    base = tuple(BaseCount(reads, f"{c.tensor}'s first-step {reads} (undetermined)", b.size, None)
                 if b.input == reads else b for b in c.base)
    first = replace(c, base=base, crossover=None, constant=None, unit=(), conservative=True,
                    under=c.under + (record,), regime="step one", span=(0.0, math.inf))
    return first, replace(c, regime="past step one")


def declare(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], **options):
    """``d`` with each declared read's crossover read at step one by its transform's first-step law at the declared
    input (`_declared`; ``options``: the law's other declared inputs, e.g. ``damping``, each for every read or by
    output name): `Derivation.crossed_along` then gives the step-one change rows measured on the side of a meeting the
    derived lr does not hold as crossed. A read the law does not cover (`_laws`), or along an axis it does not read
    (`_along`: P_eff not fixed there), has an undetermined step-one crossover, crossed at every ratio, each with why in
    the stated "undetermined finite-width reads". Past step one the hard count's crossover stays. No scale, exponent or
    rule changes. Refused: as `_laws`, and a covered read whose fan-in changes along an axis with no crossover to read
    there (`_check`)."""
    uses, claims = _laws(d, optimizer, declared, options)
    laws, missed = {}, {}
    for op, law, fan_in, why in uses:
        if why is None:
            for axis in fan_in.size.axes:
                _check(d, op, law, fan_in, axis)
            laws[op.output.name] = (law, fan_in)
        else:
            missed[op.output.name] = why

    def unread(c) -> str | None:
        """Why the hard crossover ``c`` of a read here is undetermined at step one (None: its law reads it)."""
        if c.tensor in missed:
            return missed[c.tensor]
        law, fan_in = laws[c.tensor]
        return _along(c, law, fan_in) if c.claim == law.claim else f"crossover undetermined: no law reads {c.claim}"
    hard = {c: unread(c) for cs in d.crossovers.values() for c in cs
            if _hard(c, claims) and (c.tensor in laws or c.tensor in missed)}
    whys = list(dict.fromkeys(f"{c.tensor}: {why}" for c, why in hard.items() if why is not None))
    record = Stated("undetermined finite-width reads", "the declared input's law does not cover these reads, whose "
                    "step-one crossover is undetermined: " + "; ".join(whys))

    def read(c):
        if c not in hard:
            return (c,)
        return _declared(c, *laws[c.tensor]) if hard[c] is None else _undetermined(c, claims[c.claim], record)
    crossovers = {key: tuple(dict.fromkeys(new for c in found for new in read(c)))
                  for key, found in d.crossovers.items()}
    added = tuple(s for cs in crossovers.values() for c in cs for s in c.stated) + ((record,) if whys else ())
    return replace(d, crossovers=crossovers, stated=tuple(dict.fromkeys(d.stated + added)), reach={})


def report(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], axis: str,
           ratios: Sequence[float], *, tolerance: float = 0.1, **options) -> tuple[Read, ...]:
    """Each read's finite-width reading along ``axis`` at ``ratios`` (to the base build), onsets at ``tolerance``:
    the coefficient is its parameter's lr, whose derived exponent keeps the step only on the side of the meeting whose
    term it holds (`_held`; init, eps and betas do not read the action). Refused as `declare` refuses."""
    if not 0 < tolerance < 0.5:
        raise ValueError(f"tolerance {tolerance}: the onsets (P300 (14)) need 0 < tolerance < 1/2")
    out = []
    ray = {axis: Fraction(1)}
    uses, claims = _laws(d, optimizer, declared, options)
    for op, law, fan_in, why in uses:
        hard = [c for cs in d.crossovers.values() for c in cs if c.tensor == op.output.name and c.axis == axis
                and _hard(c, claims if law is None else {law.claim})]
        base = None if fan_in is None else fan_in.base
        rate = 0.0 if fan_in is None else float(fan_in.size.at(ray))
        if why is None and hard and not any(_readable(c, law, fan_in) for c in hard):
            why = "; ".join(sorted({_along(c, law, fan_in) for c in hard}))
        if why is not None:
            if hard or rate:
                out.append(Read(op.param.name, op.output.name, axis, base, undetermined=why))
            continue
        if rate == 0:
            continue
        _check(d, op, law, fan_in, axis)
        held = _held([c for c in hard if _readable(c, law, fan_in)], law, fan_in, axis)
        ends = law.ends

        def width(ratio):
            n = fan_in.base * ratio ** rate
            sides = {end.side(n) for end in ends}
            side = sides.pop() if len(sides) == 1 else UNDETERMINED_SIDE
            return Width(ratio, n, side, _span(rate * (float(held) - end.slope(n)) for end in ends),
                         _span(end.delivered(n, fan_in.base, held) for end in ends))
        out.append(Read(op.param.name, op.output.name, axis, fan_in.base, law, held,
                        _span(_crossing(end, fan_in, axis) for end in ends), tolerance,
                        tuple(end.onsets(tolerance, held) for end in ends), tuple(width(ratio) for ratio in ratios)))
    return tuple(out)
