"""The finite-width law of a sign or first-step Adam update's action on its own input (P300 (8), (10)), and per read
of a derivation (`Transform.action_law`): where its two terms meet, and per width the side, lr drift and step.

For U = G / (|G| + eps), fan-in n, conditionally Gaussian columns, P_eff declared (`effective_positions`),
u = eps / sqrt(Var G) and r the share of moving rows:

    A^2 = E ||U x||^2 / m = r <s> (C n^2 + V n),   C = m1^2 / P_eff,   V = m2 + (m3 - m2 - m1^2) / P_eff,

m1 = E[Z F], m2 = E[F^2], m3 = E[Z^2 F^2], F = Z / (|Z| + u), Z ~ N(0, 1). At u = 0 the terms have equal energy at
h = pi P_eff / 2 - 1 (slope 3/4); the derived exponent holds within a tolerance from its onset (P300 (14)). A
conditional step-one prediction: it moves no exponent or coefficient."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from typing import ClassVar, NamedTuple

from scipy import integrate

from . import primitives, provenance
from .assumptions import DataLaw, Stated
from .claims import SIGN_UPDATE_COHERENCE
from .crossover import BaseCount, Crossover
from .effective_positions import EffectivePositions, of_read
from .errors import DerivationError, OpenBranchConstants, StraddledCrossover
from .exponents import ONE, Mono, Scale, is_envelope, joint
from .graph import ONE_HOT
from .param_geometry import member_share

FIRST_STEP_SIGN_LAW = Stated(
    "first-step sign action law",
    "A conditional prediction of step one: a sign or first-step Adam update's action on its own input is its "
    "conditionally Gaussian law at init (`finite_width.SignAction`) at the declared input law's certified P_eff (or "
    "bracket), fixed along the axis, and the declared damping u = eps / sqrt(Var G), one value for every row. "
    "Advisory past step one (P_eff not derived past init, P300 T1); no error bound for non-Gaussian inputs. P_eff and "
    "the meeting fan do not determine the width drift of the loss-optimal lr: they fix step one's action, not the "
    "optimum (a referee's counterexample: a two-group toy on its plateau whose optimum drifts).")

BEFORE, AFTER, UNDETERMINED_SIDE = "before", "after", "undetermined side"
UNDECLARED = Stated("P_eff undeclared", "no input law (P_eff) is declared for the read (`declare`): its step-one "
                    "sign-coherence crossover is unlocated, so the rows resting on its update are undetermined")


def _moment(f, u: float) -> float:
    """E f(|Z|, u) over Z ~ N(0, 1), by quadrature."""
    value, _ = integrate.quad(lambda z: f(z, u) * math.exp(-z * z / 2), 0, math.inf, epsabs=0, epsrel=1e-13)
    return value * math.sqrt(2 / math.pi)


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
        if not self.positions.certified and self.positions.bracket is not None:
            raise ValueError("P_eff is known only to its bracket: read the law at its ends (`SignAction.ends`)")
        m1, m2, m3 = self.moments
        return m2 + (m3 - m2 - m1 * m1) * self.positions.inverse

    @property
    def ends(self) -> tuple[SignAction, SignAction]:
        """The law at the ends of the interval P_eff is certified in (`EffectivePositions.span`), lower meeting
        first."""
        if self.positions.span is None:
            raise ValueError("P_eff is an uncertified estimate or a width limit, with no certified interval: it "
                             "decides nothing")
        if self.positions.sphere:
            raise ValueError("a spherical-row law's lower end is not proved: it has no certified ends "
                             "(`effective_positions.SPHERE_ROWS`)")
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
        return self.positions.stated + (FIRST_STEP_SIGN_LAW, Stated("declared damping", f"u = {self.damping:g}"))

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
    """The fan-in count of a use whose primitive sums over one, its base known or not (None: none)."""
    return next((c for c in primitives.of(op).base_counts(op, graph) if c.input == "fan_in"), None)


def fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = _fan_in(op, graph)
    return None if count is None or count.base is None else count


def _laws(d, optimizer, declared, options) -> list:
    """(op, law or None, fan-in or None, why its step-one crossover is undetermined or None) per use with a first-step
    law at its declared input (``declared``: for every read, or by output name; empty: none) or carrying the hard
    crossover such a law reads (`_hard`). Undetermined: no law or fan-in there, the law's premise misses it, its
    parameter has several uses, its P_eff only a limit (`EffectivePositions.limit`) or an uncertified estimate
    (`EffectivePositions.span` None). Refused: a name, or a single declaration, no use has a law at; a P_eff above a
    bound its law establishes."""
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
            count = fan_in(op, d.graph)
            if law is None or count is None:
                if op.output.name in signed:
                    why = ("no input law is declared for it" if given is None else
                           f"its transform {transform.name} has no first-step law at the declared input "
                           "(`Transform.action_law`)" if law is None else "its fan-in at the base build is unknown")
                    out.append((op, None, count, f"crossover undetermined: {why}"))
                continue
            why = None
            if (missed := law.misses(d.graph, op, init)) is not None:
                why = f"crossover undetermined: {missed}"
            elif (shared := uses[op.param.name]) > 1:
                why = (f"crossover undetermined: {op.param.name} has {shared} uses (tied or shared), whose gradients "
                       "its step sums: needs a declared joint update law across them")
            elif law.positions.sphere and law.damping != 0:
                why = (f"crossover undetermined: its spherical rows' bracket is derived in the sign limit only, not at "
                       f"damping {law.damping:g} (`effective_positions.SPHERE_ROWS`)")
            elif law.positions.limit:
                limit = law.positions.bracket
                held = f"{law.count:.4g}" if limit is None else (
                    f"in [{_count(limit[1]):.4g}, {_count(limit[0]):.4g}]")
                why = (f"crossover undetermined: the {law.what} is {held}, the asymptotic count along the ray, with no "
                       "finite-width bound to place a meeting at the base")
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


def _count(inverse: float) -> float:
    """The count 1 / ``inverse`` (inf at 0)."""
    return math.inf if inverse == 0 else 1 / inverse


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
                    under=tuple(dict.fromkeys(c.under + law.stated)), regime="step one", span=(low, high))
    return first, replace(c, regime="past step one")


def _spherical(c: Crossover, law, fan_in: BaseCount) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) read at step one on spherical rows (`effective_positions.SPHERE_ROWS`, sign limit) from
    the proved end J = 1/T alone: every fan-in below the meeting there, pi / (2J) - 1, is before it; the after side is
    open (an infinite upper end, the slope open: `Crossover.slope`). Past step one it stays."""
    j = law.positions.bracket[1]
    low = ((math.pi / (2 * j) - 1) / fan_in.base) ** (1 / float(fan_in.size.at({c.axis: Fraction(1)})))
    base = tuple(BaseCount(law.reads, f"{c.tensor}'s {law.what}, at least", b.size, law.positions.scope.uses)
                 if b.input == law.reads else b for b in c.base)
    # the constant at J (coherent / own, sign limit): a placed crossover carries one; the infinite one reads none
    first = replace(c, base=base, crossover=math.inf, constant=Fraction(2 / math.pi / (1 - 2 * j / math.pi)),
                    conservative=True, under=tuple(dict.fromkeys(c.under + law.stated)), regime="step one",
                    span=(low, math.inf), slope=False)
    return first, replace(c, regime="past step one")


def _undetermined(c: Crossover, law, record: Stated, undeclared: bool = False) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) at step one where ``law`` does not cover its read: undetermined (`Crossover.span`
    (0, inf), crossed at every ratio), its read recorded in ``record``, and in `UNDECLARED` if ``undeclared``; past step
    one it stays."""
    base = tuple(BaseCount(law.reads, f"{c.tensor}'s first-step {law.reads} (undetermined)", b.size, None)
                 if b.input == law.reads else b for b in c.base)
    under = c.under + (record,) + ((UNDECLARED,) if undeclared else ())
    first = replace(c, base=base, crossover=None, constant=None, unit=(), conservative=True,
                    under=under, regime="step one", span=(0.0, math.inf))
    return first, replace(c, regime="past step one")


def counted(d, data: DataLaw | None = None, cotangents: Stated | None = None) -> dict[str, EffectivePositions]:
    """Every sign read's P_eff for `declare` (`effective_positions.of_read`) over the uses per step its hard crossovers
    count, at its own member's exposure k / N (`param_geometry.member_share`; dense: 1; a share moving along the ray
    makes a member whatever its base value; a tied parameter's reads each at their own, `declare` leaving their joint
    step undetermined), under the data law the user declares (None: undeclared; `of_read` reads what it declares) and
    the cotangent law the user declares (``cotangents``; None: undeclared). Left out (undeclared): an unknown count or
    exposure. Refused: crossovers counting differently, a token law naming no input or no one-hot input, a declared
    Gram concentration naming no counted dense read, distinct ids more per step than their input has or through a
    computed id map."""
    if data is not None and data.tokens is not None and data.tokens_of is None:
        raise DerivationError("DataLaw.tokens names no input (`DataLaw.tokens_of`): whose law it is is ambiguous")
    named = None if data is None or data.tokens_of is None else d.graph.tensors.get(data.tokens_of)
    if data is not None and data.tokens_of is not None and (named is None or named.encoding != ONE_HOT):
        raise DerivationError(f"DataLaw.tokens_of names {data.tokens_of!r}, no one-hot input of the graph")
    if data is not None and data.distinct and named.ids is not None:
        raise DerivationError(f"DataLaw.distinct: {data.tokens_of}'s rows are computed from its tokens "
                              "(`graph.IdMap`), a map that can send distinct tokens to one row: declare it on an input "
                              "read directly")
    if data is not None and data.distinct:
        ids = math.prod(dim.base_size or math.inf for dim in named.dims)
        for op in (op for op in d.graph.ops if any(t is named for t in op.inputs)):
            uses = next((c.base for c in primitives.of(op).base_counts(op, d.graph) if c.input == "positions"), None)
            if uses is not None and uses > ids:
                raise DerivationError(f"DataLaw.distinct: {op.output.name} reads {uses} ids per step of the {ids} of "
                                      f"{data.tokens_of}")
    reads = {op.output.name for op in d.graph.ops if op.param is not None}
    if data is not None and (unknown := sorted(set(data.concentrated) - reads)):
        raise DerivationError(f"DataLaw.concentrated names {unknown}, no read of the graph")
    init = provenance.zero_set(d)
    out = {}
    with provenance.memoized(init):
        for op in d.graph.ops:
            if op.param is None or op.param.name not in d.params:
                continue
            counts = {b.base for cs in d.crossovers.values() for c in cs if c.tensor == op.output.name
                      and _hard(c, SignAction) for b in c.base if b.input == SignAction.reads}
            if len(counts - {None}) > 1:
                raise DerivationError(f"{op.output.name}: counts {sorted(map(str, counts))}: one read's P_eff needs "
                                      "one")
            share = member_share(op)
            if len(counts) == 1 and None not in counts and (share is None or share.constant is not None):
                (count,) = counts
                out[op.output.name] = of_read(d.graph, op, init, count, share, data, cotangents)
    if data is not None and (uncounted := sorted(set(data.concentrated) - set(out))):
        raise DerivationError(f"DataLaw.concentrated names {uncounted}, reads left out (an unknown count or exposure)")
    return out


def unlocated(c: Crossover, d) -> str | None:
    """Why a row measured across ``c`` has no exponent, where ``c`` is a read's step-one crossover that no declared
    P_eff locates (`UNDECLARED`); else None."""
    if UNDECLARED not in c.under:
        return None
    (param,) = {op.param.name for op in d.graph.ops if op.output.name == c.tensor and op.param is not None}
    return f"rests on {param}'s lr across its sign-coherence crossover, which is unlocated: P_eff undeclared"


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
                    "step-one crossover is undetermined: " + "; ".join(whys))

    def read(c):
        if c in hard and c.tensor in laws:
            law, fan_in = laws[c.tensor]
            if _along(c, law, fan_in) is not None:
                return _undetermined(c, law, record)
            return (_spherical if law.positions.sphere else _declared)(c, law, fan_in)
        if c in hard and c.tensor in missed:
            undeclared = isinstance(declared, Mapping) and c.tensor not in declared     # no P_eff given for it
            return _undetermined(c, missed[c.tensor][0], record, undeclared)
        return (c,)
    crossovers = {key: tuple(dict.fromkeys(new for c in found for new in read(c)))
                  for key, found in d.crossovers.items()}
    added = tuple(s for cs in crossovers.values() for c in cs for s in c.stated) + ((record,) if whys else ())
    return replace(d, crossovers=crossovers, stated=tuple(dict.fromkeys(d.stated + added)), reach={})


def report(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], axis: str,
           ratios: Sequence[float], *, tolerance: float = 0.1, **options) -> tuple[Read, ...]:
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
        if why is None and law.positions.sphere:
            why = ("its spherical rows' P_eff is bounded on one side only, moving with the fan-in: the drift and step "
                   "at a width are not derived (`declare` reads its crossover's before side)")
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


class Branch(NamedTuple):
    """An open lr envelope's branch a declared P_eff decides (`branch`): the executed ``value``, the ``side`` of the
    meeting its builds sit on, why, and the ``premises`` it rests on (its sign crossovers' `Crossover.under`)."""
    value: Mono
    side: str
    why: str
    premises: tuple[Stated, ...]


def _sign_pair(value: Scale, sizes: Mapping[str, Mono]) -> tuple[Mono, Mono] | None:
    """(coherent, incoherent): ``value`` as the min of exactly the lr branches of `SIGN_UPDATE_COHERENCE`'s two terms
    at its arguments' ``sizes`` (lr ~ 1 / the term that holds): the coherent term's (the larger fan-in power) sits
    below the incoherent one's by the terms' gap; else None."""
    claim = SIGN_UPDATE_COHERENCE
    names = sorted({n for term in claim.terms for n, _ in term})
    if not is_envelope(value) or len(value.groups) != 1 or len(value.groups[0]) != 2 or set(names) - sizes.keys():
        return None
    incoherent, coherent = sorted(range(len(claim.terms)), key=lambda t: claim.coef(t, "fan_in"))
    gap = sum((sizes[n] * (claim.coef(coherent, n) - claim.coef(incoherent, n)) for n in names), ONE)
    first, second = value.groups[0]
    return next(((c, i) for c, i in ((first, second), (second, first)) if i - c == gap), None)


def sign_branches(d, name: str, value: Scale) -> tuple[Mono, Mono] | None:
    """(coherent, incoherent): ``name``'s lr envelope ``value`` as the min of exactly the two sign-update branches of
    its uses' step-one sign-coherence crossovers (`_sign_pair` on its one fan-in and each crossover's counts, at the
    sizes the rule read: a bounded count's bound); else None."""
    ops = [op for op in d.graph.ops if op.param is not None and op.param.name == name]
    sizes = {None if (count := _fan_in(op, d.graph)) is None else count.size for op in ops}
    signs = [c for cs in d.crossovers.values() for c in cs if c.tensor in {op.output.name for op in ops}
             and c.applies(1) and c.claim == SIGN_UPDATE_COHERENCE.name]
    if len(sizes) != 1 or None in sizes or not signs:
        return None
    (size,) = sizes
    pairs = {_sign_pair(value, {"fan_in": size, **{b.input: b.size for b in c.base}}) for c in signs}
    return pairs.pop() if len(pairs) == 1 else None


def _meeting(d, name: str, value: Scale, ratios: Mapping[str, float], axis: str, what: str):
    """``name``'s lr envelope ``value`` read off its uses' step-one sign-coherence crossover along ``axis``: (the
    meeting's fan-ins over the base's, the fan-in's rate along ``axis``, the fan-in at an ``axis`` ratio (the others at
    ``ratios``'), the crossovers, its (coherent, incoherent) branches, `sign_branches`, the coherent one binding as the
    fan-in grows by the crossover's exponent gap), or why it is not."""
    if not what.endswith(".lr"):
        return f"its branches move apart at {dict(ratios)}; only an lr's are read off its sign-coherence crossover"
    ops = [op for op in d.graph.ops if op.param is not None and op.param.name == name]
    found = [c for cs in d.crossovers.values() for c in cs
             if c.tensor in {op.output.name for op in ops} and c.axis == axis and c.applies(1)]
    signs = [c for c in found if c.claim == SIGN_UPDATE_COHERENCE.name]
    if not signs:
        return f"its branches move apart at {dict(ratios)}, which the theory leaves open"
    if any(c.span is None for c in signs):
        return ("its branches meet where the fan-in reaches the sign update's coherence crossover, pi P_eff / 2 - 1; "
                "declare P_eff (finite_width.declare) to decide the branch")
    counts = {fan_in(op, d.graph) for op in ops}
    rates = {None if c is None else c.size.at({axis: Fraction(1)}) for c in counts}
    if len(found) != len(signs) or len(counts) != 1 or None in rates or 0 in rates:
        return f"its uses' crossovers along {axis} are not one sign-coherence meeting on one fan-in"
    (rate,), (count,) = rates, counts
    pair = sign_branches(d, name, value)
    gap = None if pair is None else (pair[1] - pair[0]).at({axis: Fraction(1 if rate > 0 else -1)})
    if gap is None or gap <= 0 or {c.leading - c.dropped for c in signs} != {gap}:
        return (f"it is not the min of its sign-coherence crossover's two branches along {axis}, the coherent one "
                "binding as the fan-in grows")
    low, high = min(c.span[0] for c in signs), max(c.span[1] for c in signs)
    if math.isinf(high):
        return f"its step-one crossover along {axis} is undetermined at the declared input"

    def fan(at: float | None) -> float:     # the fan-in over the base's, ``axis`` at ``at`` (None: ``ratios``')
        return math.prod((float(ratios[a]) if a != axis or at is None else at) ** float(count.size.at({a: Fraction(1)}))
                         for a in count.size.axes)
    return tuple(sorted((low ** float(rate), high ** float(rate)))), float(rate), fan, signs, pair


def _decided(d, name: str, value: Scale, ratios: Mapping[str, float], axis: str, what: str,
             span: tuple[float, float] | None) -> Branch | OpenBranchConstants:
    """``name``'s open lr envelope ``value`` at ``ratios`` (`exponents.joint`): the branch binding on the side of its
    uses' step-one sign-coherence crossover (`declare`) that the builds compared all sit on, in fan-in (before it the
    incoherent one, after it the coherent one, `sign_branches`); else the refusal saying why (`StraddledCrossover`
    where they straddle it). Compared: the base and the build, or the measured builds over ``span`` (their ``axis``
    ratios, the others at ``ratios``'): a slope across them reads their factors' ratios only, so a constant from the
    base to the first cancels."""
    found = _meeting(d, name, value, ratios, axis, what)
    if isinstance(found, str):
        return OpenBranchConstants(f"{what} = {value}: {found}")
    meeting, _, fan, signs, (coherent, incoherent) = found
    fans = (1.0, fan(None)) if span is None else tuple(map(fan, span))
    if min(fans) < meeting[1] and max(fans) >= meeting[0]:
        return StraddledCrossover(f"{what} = {value}: its builds (fan-in {_shown(_span(fans), 'g')}x the base's) "
                                  f"straddle its step-one sign-coherence crossover (fan-in {_shown(meeting, '.4g')}x), "
                                  "a stated finite-width crossover (`report`)")
    side = AFTER if min(fans) >= meeting[1] else BEFORE
    chosen = coherent if side == AFTER else incoherent
    premises = tuple(dict.fromkeys(s for c in signs for s in c.under))
    return Branch(chosen, side, f"{what} executed as {chosen}: the builds compared sit {side} its step-one "
                                f"sign-coherence crossover (fan-in {_shown(meeting, '.4g')}x the base's), conditional "
                                f"on {', '.join(s.name for s in premises)}", premises)


def branch(d, name: str, value: Scale, ratios: Mapping[str, float], axis: str, what: str,
           span: tuple[float, float] | None = None) -> tuple[Mono | None, str]:
    """(the branch executed or None, why): `_decided`'s, as `moving` executes it."""
    found = _decided(d, name, value, ratios, axis, what, span)
    return (None, str(found)) if isinstance(found, OpenBranchConstants) else (found.value, found.why)


def past(d, name: str, value: Scale, ratios: Mapping[str, float], axis: str, what: str) -> float | None:
    """The smallest ``axis`` ratio (the others at ``ratios``') from which ``name``'s fan-in is past its open lr's
    step-one sign-coherence meeting (`branch`), where builds all decide the asymptotic branch; None where no meeting is
    read or the fan-in shrinks along ``axis``."""
    found = _meeting(d, name, value, ratios, axis, what)
    if isinstance(found, str) or found[1] < 0:
        return None
    meeting, rate, fan, *_ = found
    return (meeting[1] / fan(1.0)) ** (1 / rate)


def moving(d, axis: str, branched: dict, span: tuple[float, float] | None = None) -> Callable:
    """`torch_bridge.param_groups`' ``moving`` along ``axis``: `exponents.joint`, except that an envelope whose
    branches move apart executes the branch a declared P_eff decides over ``span`` (`branch`), recorded in
    ``branched`` by (parameter, coefficient); refused (`OpenBranchConstants`, saying why) where none is."""
    def read(value, ratios, what: str) -> Scale:
        try:
            return joint(value, ratios, what)
        except OpenBranchConstants as error:
            name, coefficient = what.rsplit(".", 1)
            found = _decided(d, name, value, ratios, axis, what, span)
            if isinstance(found, OpenBranchConstants):
                raise found from error
            branched.setdefault((name, coefficient), found)
            return found.value
    return read
