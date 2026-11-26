"""The finite-width law of a sign or first-step Adam update's action on its own input (P300 (8), (10)), and per read
of a derivation (`Transform.action_law`): where its two terms meet, and per width the side, lr drift and step.

For U = G / (|G| + eps), fan-in n, conditionally Gaussian columns, P_eff declared (`effective_positions`),
u = eps / sqrt(Var G) and r the share of moving rows:

    A^2 = E ||U x||^2 / m = r <s> (C n^2 + V n),   C = m1^2 / P_eff,   V = m2 + (m3 - m2 - m1^2) / P_eff,

m1 = E[Z F], m2 = E[F^2], m3 = E[Z^2 F^2], F = Z / (|Z| + u), Z ~ N(0, 1). At u = 0 the terms have equal energy at
h = pi P_eff / 2 - 1 (slope 3/4); the derived exponent holds within a tolerance from its onset (P300 (14)). A
conditional step-one prediction: it moves no exponent or coefficient."""
from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from typing import ClassVar, NamedTuple

from scipy import integrate

from . import primitives, provenance
from .assumptions import Check, Stated, Unverifiable, beside
from .claims import SIGN_UPDATE_COHERENCE
from .crossover import BaseCount, Crossover
from .effective_positions import SIGN_INDEPENDENCE, EffectivePositions
from .errors import DerivationError

FIRST_STEP_SIGN_LAW_PAST_INIT = Stated(
    "first-step sign action law past init",
    "The step-one law's count fixed along the axis; advisory past step one (P_eff not derived past init, P300 T1); no "
    "error bound for non-Gaussian inputs. P_eff and the meeting fan do not determine the width drift of the "
    "loss-optimal lr: they fix step one's action, not the optimum (a referee's counterexample: a two-group toy on its "
    "plateau whose optimum drifts).", unverifiable=Unverifiable.LIMIT)
FIRST_STEP_SIGN_LAW = Stated(
    "first-step sign action law",
    "A conditional prediction of step one: a sign or first-step Adam update's action on its own input is its "
    "conditionally Gaussian law at init (`finite_width.SignAction`) at the declared input law's certified P_eff (or "
    "bracket) and the declared damping. Its init premises, Gaussian input coordinates and cotangents independent of "
    "the inputs, are checked as `effective_positions.SIGN_LAW`'s (`premise_checks.cotangent_sign_independence`).",
    check=SIGN_INDEPENDENCE, remainder=FIRST_STEP_SIGN_LAW_PAST_INIT)

DECLARED_DAMPING = Check("declared_damping")
DAMPING_ALONG_AXIS = Stated(
    "declared damping along the axis",
    "The declared u is eps / sqrt(Var G) at every size along the axis (the law reads it fixed there), one value for "
    "every row (the law's), not above it (a mean square below the declared one has no bounded mean test), and on the "
    "inputs and seeds the base-build check does not read.", unverifiable=Unverifiable.LIMIT)


def damping_premise(u: float) -> Stated:
    """The declared damping ``u`` as `SignAction.stated` states it; its crossovers carry u (`Crossover.damping`)."""
    return Stated("declared damping", f"u = {float(u)!r} = eps / sqrt(Var G), Var G the mean square of the read's "
                  "moving rows' gradient entries at init (the law reads its moving rows, `EffectivePositions.moving`; "
                  "the still ones step zero): on the first step at the base build, u^2 / eps^2 times their mean "
                  "square has mean at most 1 over the seeds, and u = 0 (the sign limit) leaves eps / sqrt(Var G) "
                  "below `negligible_damping`, moving the meeting by less than `ONSET_TOLERANCE` "
                  "(`premise_checks.declared_damping`).",
                  check=DECLARED_DAMPING, remainder=DAMPING_ALONG_AXIS)


BEFORE, AFTER, UNDETERMINED_SIDE = "before", "after", "undetermined side"


ONSET_TOLERANCE = 0.1   # `report`'s relative tolerance; a damping moving the meeting by less is negligible


def _moment(f, u: float) -> float:
    """E f(|Z|, u) over Z ~ N(0, 1), by quadrature."""
    value, _ = integrate.quad(lambda z: f(z, u) * math.exp(-z * z / 2), 0, math.inf, epsabs=0, epsrel=1e-13)
    return value * math.sqrt(2 / math.pi)


def sign_moments(u: float) -> tuple[float, float, float]:
    """(m1, m2, m3) = (E[Z F], E[F^2], E[Z^2 F^2]) at damping ``u``, F = Z / (|Z| + u)."""
    if u == 0:
        return math.sqrt(2 / math.pi), 1.0, 1.0
    return (_moment(lambda z, v: z * z / (z + v), u), _moment(lambda z, v: (z / (z + v)) ** 2, u),
            _moment(lambda z, v: z ** 4 / (z + v) ** 2, u))


def meeting_shift(u: float, inverse: float) -> float:
    """h(u) / h(0) - 1 at 1/P_eff ``inverse``, h = V / C (`SignAction.meeting`): how far damping ``u`` moves the
    meeting from the sign limit's (to 2 / pi - 1 as u grows)."""
    (m1, m2, m3), (l1, l2, l3) = sign_moments(u), sign_moments(0.0)
    return (m2 + (m3 - m2 - m1 * m1) * inverse) / (l2 + (l3 - l2 - l1 * l1) * inverse) * (l1 / m1) ** 2 - 1


@functools.lru_cache(maxsize=None)
def negligible_damping(inverse: float, tolerance: float = ONSET_TOLERANCE) -> float:
    """The least u at which the meeting has moved by ``tolerance`` from the sign limit's at 1/P_eff ``inverse``
    (`meeting_shift`: the first crossing on a grid of log u over [1e-12, 1e6], then bisected; inf where it never
    does): a smaller u is negligible."""
    grid = [-12.0 + k / 4 for k in range(73)]
    first = next((k for k, e in enumerate(grid) if abs(meeting_shift(10 ** e, inverse)) >= tolerance), None)
    if first is None:
        return math.inf
    if first == 0:
        return 10 ** grid[0]
    low, high = grid[first - 1], grid[first]
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if abs(meeting_shift(10 ** mid, inverse)) < tolerance else (low, mid)
    return 10 ** low


class Onsets(NamedTuple):
    """The fan-ins from which the action is within a tolerance of its coherent term (P300 (14)): in amplitude, in the
    lr that holds the step, and in local slope."""
    amplitude: float
    lr: float
    slope: float


@dataclass(frozen=True)
class SignAction:
    """The law at ``positions`` (P_eff) and ``damping`` u = eps / sqrt(Var G) (0: the sign limit). As a first-step
    law (`Transform.action_law`) it reads ``claim``'s crossover, replacing its count ``reads`` by P_eff. Its point
    methods (meeting, side, ...) are at ``positions.inverse``: an uncertified estimate's decides nothing (a measurement
    reads it), a bracket's midpoint refuses them. `report` and `declare` decide only at certified `ends`."""
    positions: EffectivePositions
    damping: float = 0.0
    claim: ClassVar[str] = SIGN_UPDATE_COHERENCE.name
    reads: ClassVar[str] = "positions"

    def __post_init__(self):
        if not (math.isfinite(self.damping) and self.damping >= 0):
            raise ValueError(f"damping {self.damping}: eps / sqrt(Var G) is finite and nonnegative")

    @cached_property
    def moments(self) -> tuple[float, float, float]:
        """`sign_moments` at its damping."""
        return sign_moments(self.damping)

    @property
    def coherent(self) -> float:
        """C P_eff = m1^2: the n^2 term's constant per effective position."""
        return self.moments[0] ** 2

    @property
    def own(self) -> float:
        """V: the n term's constant."""
        if not self.positions.certified and self.positions.bracket is not None:
            raise ValueError("P_eff is known only to its bracket: read the law at its ends (`SignAction.ends`)")
        m1, m2, m3 = self.moments
        return m2 + (m3 - m2 - m1 * m1) * self.positions.inverse

    @property
    def ends(self) -> tuple[SignAction, SignAction]:
        """The law at the ends of the interval P_eff is certified in (`EffectivePositions.span`), lower meeting
        first."""
        if self.positions.span is None:
            raise ValueError("P_eff is an uncertified estimate with no certified interval: it decides nothing")
        low, high = self.positions.span
        return tuple(replace(self, positions=replace(self.positions, inverse=x, error=0.0, certified=True))
                     for x in (high, low))

    @property
    def fixed_rms(self) -> bool:
        """Whether the step's RMS is fixed under the law: a sign step's (every moving entry +-1)."""
        return self.damping == 0

    @property
    def bounded(self) -> bool:
        """Whether its input law establishes P_eff <= the read's use count (`EffectivePositions.bounded`)."""
        return self.positions.bounded

    @property
    def constant(self) -> float:
        """The terms' constants' ratio C P_eff / V (`Crossover.constant`)."""
        return self.coherent / self.own

    @property
    def count(self) -> float:
        return self.positions.value

    @property
    def what(self) -> str:
        return f"P_eff ({self.positions.stated[0].name})"

    @property
    def stated(self) -> tuple[Stated, ...]:
        return beside(self.positions.stated + (FIRST_STEP_SIGN_LAW, damping_premise(self.damping)))

    def misses(self, graph, op, init: dict) -> str | None:
        """Why the law is not derived for the read ``op`` at init ``init`` (`EffectivePositions.misses`), or None."""
        return self.positions.misses(graph, op, init)

    @property
    def meeting(self) -> float:
        """h = V / C: the fan-in at which the two terms are equal (inf: no coherent term)."""
        return math.inf if self.positions.inverse == 0 else self.own / (self.coherent * self.positions.inverse)

    def action_sq(self, fan_in: float, s: float = 1.0) -> float:
        """A^2 at fan-in ``fan_in`` and input mean square ``s``, over all output rows (the still ones' zero)."""
        return self.positions.moving * s * (self.coherent * self.positions.inverse * fan_in ** 2 + self.own * fan_in)

    def side(self, fan_in: float) -> str:
        return BEFORE if fan_in < self.meeting else AFTER

    def deficit(self, fan_in: float) -> float:
        """1 - d log A / d log n = h / (2 (n + h)): how far the action's local slope is below the derived one."""
        h = self.meeting
        return 0.5 if h == math.inf else h / (2 * (fan_in + h))

    def delivered(self, fan_in: float, base: float) -> float:
        """(A(n) / n) / (A(b) / b): the step at ``fan_in`` over the one at ``base`` under the derived lr, which holds
        the coherent term's (P300's base transfer)."""
        return (base / fan_in) * math.sqrt(self.action_sq(fan_in) / self.action_sq(base))

    def onsets(self, tolerance: float) -> Onsets:
        """P300 (14) at relative ``tolerance`` (the slope's below 1/2)."""
        h = self.meeting
        return Onsets(h / ((1 + tolerance) ** 2 - 1), h / ((1 - tolerance) ** -2 - 1), h * (1 / (2 * tolerance) - 1))


@dataclass(frozen=True)
class Width:
    """One requested ratio of a read: its fan-in there, its ``side`` of the meeting (`UNDETERMINED_SIDE` inside a
    bracketed meeting's interval), ``lr_drift`` (the local slope along the axis of the lr that holds the step, over the
    derived lr's: `SignAction.deficit` times the fan-in's exponent, 0 far after) and ``step`` (the delivered step over
    the base build's under the derived lr), each an interval (a point at an exact P_eff)."""
    ratio: float
    fan_in: float
    side: str
    lr_drift: tuple[float, float]
    step: tuple[float, float]


@dataclass(frozen=True)
class Read:
    """A read's finite-width reading, a conditional prediction of step one (its ``law``'s input law and declared
    damping): the use ``tensor`` of ``param`` along ``axis``, the ``crossover`` ratios where its fan-in is the meeting,
    its ``onsets`` (fan-ins) at ``tolerance`` and each requested width, each at the ends of P_eff's interval
    (`SignAction.ends`); ``undetermined``: why its crossover is not derived (no law where the law's premise misses it,
    ``param`` has several uses, tied or shared, whose joint update law is not declared, or P_eff is an uncertified
    estimate, shown as advisory)."""
    param: str
    tensor: str
    axis: str
    base_fan_in: float | None
    law: SignAction | None = None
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
        return (f"{self.param} lr ({self.tensor}), a step-one prediction conditional on {premises} and the declared "
                f"damping u = {self.law.damping:g}: {self.law.what} {_shown((low.count, high.count), '.4g')}, coherent "
                f"from fan-in {_shown((low.meeting, high.meeting), '.4g')} ({_shown(self.crossover, '.4g')}x the base "
                f"{self.axis}; lr within {self.tolerance:g} from fan-in "
                f"{_shown(tuple(o.lr for o in self.onsets), '.4g')}); {at}")


def _shown(span: tuple[float, float], spec: str) -> str:
    low, high = span
    return format(low, spec) if low == high else f"{low:{spec}} to {high:{spec}}"


def _span(values) -> tuple[float, float]:
    values = tuple(values)
    return min(values), max(values)


def _fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = next((c for c in primitives.of(op).base_counts(op, graph) if c.input == "fan_in"), None)
    return None if count is None or count.base is None else count


def _laws(d, optimizer, declared, options) -> list:
    """(op, law or None, fan-in or None, why its step-one crossover is undetermined or None) per use with a first-step
    law at its declared input (``declared``: for every read, or by output name; empty: none) or carrying the hard
    crossover such a law reads (`_hard`). Undetermined: no law or fan-in there, the law's premise misses it, its
    parameter has several uses, or its P_eff is an uncertified estimate (`EffectivePositions.span` None). Refused: a
    name, or a single declaration, no use has a law at; a P_eff above a bound its law establishes."""
    named = isinstance(declared, Mapping)
    init = provenance.zero_set(d)
    uses = Counter(op.param.name for op in d.graph.ops if op.param is not None)
    signed = {c.tensor for cs in d.crossovers.values() for c in cs if _hard(c, SignAction)}
    out = []
    with provenance.memoized(init):             # the init provenance once for every read
        for op in d.graph.ops:
            if op.param is None or op.param.name not in d.params:
                continue
            given = declared.get(op.output.name) if named else declared
            result = d.params[op.param.name]
            transform = optimizer.transform_for(result.param, result.geometry)
            law = None if given is None else transform.action_law(result.geometry, given, **options)
            count = _fan_in(op, d.graph)
            if law is None or count is None:
                if op.output.name in signed:
                    why = ("no input law is declared for it" if given is None else
                           f"its transform {transform.name} has no first-step law at the declared input "
                           "(`Transform.action_law`)" if law is None else "its fan-in at the base build is unknown")
                    out.append((op, None, count, f"crossover undetermined: {why}"))
                continue
            why = None
            if (missed := law.misses(d.graph, op, init)) is not None:
                why = f"crossover undetermined: needs a declared joint input/cotangent law ({missed})"
            elif (shared := uses[op.param.name]) > 1:
                why = (f"crossover undetermined: {op.param.name} has {shared} uses (tied or shared), whose gradients "
                       "its step sums: needs a declared joint update law across them")
            elif law.positions.span is None:
                error = law.positions.error
                why = (f"crossover undetermined: the {law.what} is an uncertified estimate, {law.count:.4g} (advisory"
                       + ("" if error is None else f", estimated error {error:.2g} on 1/P_eff")
                       + "), with no certified interval to decide a side")
            hard = next((b for b in primitives.of(op).base_counts(op, d.graph) if b.input == law.reads), None)
            if why is None and law.bounded and hard is not None and hard.base is not None and (
                    most := law.ends[1].count) > hard.base:
                raise DerivationError(f"{op.output.name}: the {law.what} {most:g} exceeds {hard.what} = {hard.base}, "
                                      "which its input law bounds it by")
            out.append((op, law, count, why))
    lawful = {op.output.name for op, law, *_ in out if law is not None}
    if named and (unknown := sorted(set(declared) - lawful)):
        raise DerivationError(f"declared inputs for {unknown[:3]}: no use there has a first-step law at its input "
                              "(`Transform.action_law`) and a fan-in")
    if not named and not lawful:
        raise DerivationError(f"declared {type(declared).__name__}: no use has a first-step law at it "
                              "(`Transform.action_law`) and a fan-in")
    return out


def _hard(c: Crossover, law) -> bool:
    """Whether ``c`` is a hard-count crossover of ``law``'s claim applying at step one (above, every step)."""
    return c.claim == law.claim and c.holds == "above" and c.regime == "any"


def _readable(c: Crossover, law, fan_in: BaseCount | None = None) -> bool:
    """Whether ``law`` reads ``c`` (`_unread`)."""
    return c.claim == law.claim and _unread(c, law, fan_in) is None


def _check(d, op, law, fan_in: BaseCount, axis: str) -> None:
    """Refuses a read whose fan-in grows along ``axis`` but the derivation has no crossover there ``law`` reads, saying
    why (`declare` and `report` share it)."""
    ray = {axis: Fraction(1)}
    found = {c for cs in d.crossovers.values() for c in cs
             if c.tensor == op.output.name and c.claim == law.claim and c.axis == axis}
    if any(_hard(c, law) for c in found):      # read, or undetermined along the axis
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
    fixed along the axis and the fan-in (where known) growing along it."""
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


def _crossing(law, fan_in: BaseCount, axis: str) -> float:
    """The ratio along ``axis`` at which the fan-in is the law's meeting."""
    return (law.meeting / fan_in.base) ** (1 / float(fan_in.size.at({axis: Fraction(1)})))


def _declared(c: Crossover, law, fan_in: BaseCount) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) read at step one by ``law``: where the fan-in is its meeting, over P_eff's interval
    (`SignAction.ends`), its upper end with that end's constant; past step one it stays."""
    (low, _), (high, upper) = sorted(((_crossing(end, fan_in, c.axis), end) for end in law.ends), key=lambda p: p[0])
    base = tuple(BaseCount(law.reads, f"{c.tensor}'s {law.what}", b.size, upper.count) if b.input == law.reads else b
                 for b in c.base)
    first = replace(c, base=base, crossover=high, constant=Fraction(upper.constant), conservative=low != high,
                    under=tuple(dict.fromkeys(c.under + law.stated)), regime="step one", span=(low, high),
                    damping=law.damping)
    return first, replace(c, regime="past step one")


def _undetermined(c: Crossover, law, record: Stated) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) at step one where ``law`` does not cover its read: undetermined (`Crossover.span`
    (0, inf), crossed at every ratio), its read recorded in ``record``; past step one it stays."""
    base = tuple(BaseCount(law.reads, f"{c.tensor}'s first-step {law.reads} (undetermined)", b.size, None)
                 if b.input == law.reads else b for b in c.base)
    first = replace(c, base=base, crossover=None, constant=None, unit=(), conservative=True,
                    under=c.under + (record,), regime="step one", span=(0.0, math.inf))
    return first, replace(c, regime="past step one")


def declare(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], **options):
    """``d`` with each declared read's crossover read at step one by its transform's first-step law at the declared
    input (`_declared`; ``options``: the law's other declared inputs, e.g. ``damping``): `Derivation.crossed_along`
    then gives the step-one change rows measured before a meeting as crossed. A read the law does not cover (`_laws`),
    or along an axis it does not read (`_along`: P_eff not fixed there), has an undetermined step-one crossover,
    crossed at every ratio, each with why in the stated "undetermined finite-width reads". Past step one the hard
    count's crossover stays. No scale, exponent or rule changes. Refused: as `_laws`, and a covered read whose fan-in
    grows along an axis with no crossover to read there (`_check`)."""
    laws, missed = {}, {}
    for op, law, fan_in, why in _laws(d, optimizer, declared, options):
        if why is None:
            for axis in fan_in.size.axes:
                _check(d, op, law, fan_in, axis)
            laws[op.output.name] = (law, fan_in)
        else:
            missed[op.output.name] = (law or SignAction, fan_in, why)
    hard = list(dict.fromkeys(c for cs in d.crossovers.values() for c in cs if _hard(c, SignAction)))
    whys = [f"{name}: {why}" for name, (*_, why) in missed.items()] + list(dict.fromkeys(
        f"{c.tensor}: {why}" for c in hard if c.tensor in laws and (why := _along(c, *laws[c.tensor]))))
    record = Stated("undetermined finite-width reads", "the declared input's law does not cover these reads, whose "
                    "step-one crossover is undetermined: " + "; ".join(whys),
                    unverifiable=Unverifiable.IDEALISED)

    def read(c):
        if c in hard and c.tensor in laws:
            law, fan_in = laws[c.tensor]
            return _declared(c, law, fan_in) if _along(c, law, fan_in) is None else _undetermined(c, law, record)
        if c in hard and c.tensor in missed:
            return _undetermined(c, missed[c.tensor][0], record)
        return (c,)
    crossovers = {key: tuple(dict.fromkeys(new for c in found for new in read(c)))
                  for key, found in d.crossovers.items()}
    added = tuple(s for cs in crossovers.values() for c in cs for s in c.stated) + ((record,) if whys else ())
    return replace(d, crossovers=crossovers, stated=tuple(dict.fromkeys(d.stated + added)), reach={})


def report(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], axis: str,
           ratios: Sequence[float], *, tolerance: float = ONSET_TOLERANCE, **options) -> tuple[Read, ...]:
    """Each read's finite-width reading along ``axis`` at ``ratios`` (to the base build), onsets at ``tolerance``:
    the coefficient is its parameter's lr, whose derived exponent keeps the step only after the meeting (init, eps and
    betas do not read the action). Refused as `declare` refuses."""
    out = []
    ray = {axis: Fraction(1)}
    for op, law, fan_in, why in _laws(d, optimizer, declared, options):
        hard = [c for cs in d.crossovers.values() for c in cs
                if c.tensor == op.output.name and c.axis == axis and _hard(c, SignAction)]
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
        ends = law.ends
        low, high = (end.meeting for end in ends)

        def width(ratio):
            n = fan_in.base * ratio ** rate
            side = BEFORE if n < low else AFTER if n >= high else UNDETERMINED_SIDE
            return Width(ratio, n, side, _span(rate * end.deficit(n) for end in ends),
                         _span(end.delivered(n, fan_in.base) for end in ends))
        out.append(Read(op.param.name, op.output.name, axis, fan_in.base, law,
                        _span(_crossing(end, fan_in, axis) for end in ends), tolerance,
                        tuple(end.onsets(tolerance) for end in ends), tuple(width(ratio) for ratio in ratios)))
    return tuple(out)
