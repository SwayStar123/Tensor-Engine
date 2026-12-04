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
from .assumptions import Stated
from .claims import SIGN_UPDATE_COHERENCE
from .crossover import SATURATED, BaseCount, Crossover, nonlinearly_moved, rotation_ratio
from .effective_positions import EffectivePositions, routed
from .errors import DerivationError, OpenBranchConstants, StraddledCrossover
from .exponents import ONE, Mono, Scale, is_envelope, joint
from .primitives.base import ANY, SCALE

FIRST_STEP_SIGN_LAW = Stated(
    "first-step sign action law",
    "A conditional prediction of step one: a sign or first-step Adam update's action on its own input is its "
    "conditionally Gaussian law at init (`finite_width.SignAction`) at the declared input law's certified P_eff (or "
    "bracket), fixed along the axis, and the declared damping u = eps / sqrt(Var G), one value for every row. "
    "Advisory past step one (P_eff not derived past init, P300 T1); no error bound for non-Gaussian inputs. P_eff and "
    "the meeting fan do not determine the width drift of the loss-optimal lr: they fix step one's action, not the "
    "optimum (a referee's counterexample: a two-group toy on its plateau whose optimum drifts).")

SATURATION_OWN_STEP = Stated(
    "a saturation's own-step location",
    "A change read by its input's direction at its cap (`crossover.SATURATED`) is located at step one where its "
    "input's own sign step alone reaches a relative change of 1, the divisor with no floor (`Primitive.cap_slope`), "
    "the gain uniform at the base build (declared init 0), the declared damping the run's at every width. Advisory, "
    "crossed at every ratio: the chord law needs the total step transverse to the input, which a sign step is not "
    "(`crossover.nonlinearly_moved`), and the input's other contributions may cancel the own step (no "
    "noncancellation is certified).")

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
    """The fan-in count of a use's update read, its base known or not (None: none, `Primitive.update_fan_in`)."""
    return primitives.of(op).update_fan_in(op, graph)


def fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = _fan_in(op, graph)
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


@dataclass(frozen=True)
class BaseConstants:
    """The base build's constants a saturation's location reads (`declare`), declared once the base model is tuned:
    per parameter its effective weight entries' init std (0: a constant) and first-step size per entry (a sign step's:
    its lr)."""
    lr: Mapping[str, float]
    init: Mapping[str, float]

    def __post_init__(self):
        bad = ([n for n, v in self.lr.items() if not (math.isfinite(v) and v > 0)]
               + [n for n, v in self.init.items() if not (math.isfinite(v) and v >= 0)])
        if bad:
            raise ValueError(f"base constants of {sorted(bad)}: an lr is positive, an init std nonnegative, both "
                             "finite")

    @classmethod
    def of(cls, traced, rules, lr: float) -> "BaseConstants":
        """The base build's as ``rules`` execute it at the run's base ``lr``: every traced parameter's, at multiplier
        1 (`Traced.parameter_multipliers` at the base ratios), its traced init std (`Traced.base_init`; a constant's
        0, a rescaled one's undeclared). Refused under a unit gauge, whose multipliers carry the base gains."""
        if any(r.unit for r in rules.values()):
            raise ValueError("base constants under a unit gauge: its executed init is unit, its gain a multiplier")
        init = {name: value if kind == "normal" else 0.0 for name, (kind, value) in traced.base_init.items()
                if kind in ("normal", "const")}
        return cls(dict.fromkeys(init, lr), init)


def _saturation(d, c: Crossover, laws: dict, base: BaseConstants) -> tuple[tuple[Crossover, ...], str | None]:
    """``c`` (`crossover.SATURATED`) located at step one, or why not. Its op reads one input u by its direction
    alone (a rescaling, not every change), whose relative change is its term, made by a sign read whose certified law
    (`laws`) reads its fan-in along the axis, its own coherent step at the term's exponent (mu - sigma + k/2). From the
    base constants, u's own step's R^2 = (lr / std)^2 r (C f + V) (`SignAction`), each term at its least end of P_eff's
    interval, grows along the axis; the cap meets it at R = 1, a rotation (`crossover.rotation_ratio`; advisory,
    `SATURATION_OWN_STEP`; exact in the law's double-precision constants). Past step one it stays unlocated."""
    op = next(o for o in d.graph.ops if o.output.name == c.tensor)
    kinds = primitives.of(op).invariance(op, frozenset(), [frozenset()] * len(op.inputs))
    read = [t for t, kind in zip(op.inputs, kinds) if SCALE in kind and ANY not in kind]
    if len(read) != 1:
        return (c,), "its op reads no single input by its direction alone"
    if primitives.of(op).cap_slope(op, Fraction(0)) is None:
        return (c,), "its cap has no chord law (`Primitive.cap_slope`)"
    if op.param is not None and base.init.get(op.param.name) != 0:
        return (c,), f"its gain {op.param.name} is not declared uniform at the base build (init 0)"
    u, axis, gap = read[0].name, c.axis, c.dropped - c.leading
    if d.delta.get(u) is None or d.delta[u].get(axis) - d.forward[u].get(axis) != gap:
        return (c,), f"its term is not {u}'s relative change"
    if u not in laws:
        return (c,), f"{u} is no sign read with a certified first-step law"
    law, fan_in = laws[u]
    if not any(_readable(h, law, fan_in) for cs in d.crossovers.values() for h in cs
               if h.tensor == u and h.axis == axis and _hard(h, law)):
        return (c,), f"{u}'s first-step law does not read its fan-in along {axis}"
    param = next(o.param.name for o in d.graph.ops if o.output.name == u)
    result, k = d.params[param], Fraction(fan_in.size.get(axis))
    if result.sigma is None or result.mu is None or result.mu.get(axis) - result.sigma.get(axis) + k / 2 != gap:
        return (c,), f"{param}'s own coherent step is not at its relative change's exponent {gap}"
    if 2 * gap < k:
        return (c,), f"{u}'s incoherent relative change falls along {axis}"
    if param not in base.lr or param not in base.init:
        return (c,), f"{param}'s base lr or init is undeclared"
    if not base.init[param]:
        return (c,), f"{param}'s base init is 0: its relative change has no base"
    ends, scale = law.ends, (Fraction(base.lr[param]) / Fraction(base.init[param])) ** 2
    coherent = min(scale * Fraction(e.positions.moving) * Fraction(e.coherent) * Fraction(e.positions.inverse)
                   * Fraction(fan_in.base) for e in ends)
    own = min(scale * Fraction(e.positions.moving) * Fraction(e.own) for e in ends)
    terms = (BaseCount("coherent R^2", f"{u}'s own coherent step", Mono.of(**{axis: 2 * gap}), coherent),
             BaseCount("incoherent R^2", f"{u}'s own incoherent step", Mono.of(**{axis: 2 * gap - k}), own))
    located = replace(c, kind="rotation", base=terms, constant=Fraction(1), unit=(), conservative=True,
                      under=tuple(dict.fromkeys(c.under + law.stated + (SATURATION_OWN_STEP,))), regime="step one")
    return (replace(located, crossover=rotation_ratio(located)), replace(c, regime="past step one")), None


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


def counted(d) -> dict[str, EffectivePositions]:
    """Every sign read's P_eff from its own counts (`effective_positions.routed`), for `declare`: over the uses per step
    its hard crossovers count, at its member's exposure k / N (`ParamGeometry.routed`; a dense read's is 1). A read
    with an unknown count at the base build, or whose route recorded no exposure, is left out (`declare` then records
    it as undeclared); one whose crossovers count differently, or whose uses carry several exposures, is refused."""
    out = {}
    for op in d.graph.ops:
        if op.param is None or op.param.name not in d.params:
            continue
        counts = {b.base for cs in d.crossovers.values() for c in cs if c.tensor == op.output.name
                  and _hard(c, SignAction) for b in c.base if b.input == SignAction.reads}
        shares = {1 if share is None else share.constant for share in d.params[op.param.name].geometry.routed} or {1}
        if len(counts - {None}) > 1 or len(shares) > 1:
            raise DerivationError(f"{op.output.name}: counts {sorted(map(str, counts))} at exposures "
                                  f"{sorted(map(str, shares))}: one read's P_eff needs one of each")
        if len(counts) == 1 and None not in counts | shares:
            (count,), (share,) = counts, shares
            out[op.output.name] = routed(count, float(share))
    return out


def unlocated(c: Crossover, d) -> str | None:
    """Why a row measured across ``c`` has no exponent, where ``c`` is a read's step-one crossover that no declared
    P_eff locates (`UNDECLARED`), or a saturation whose cap's slope is not bounded (`Crossover.slope`); else None."""
    if c.claim == SATURATED and c.slope is None:
        if d.assumptions.parallel_share is None:
            why = "no parallel share is declared for its input's step (`Assumptions.parallel_share`)"
        elif primitives.of(op := next(o for o in d.graph.ops if o.output.name == c.tensor)).cap_slope(
                op, d.assumptions.parallel_share) is None:
            why = "its op has no slope law for it (`Primitive.cap_slope`: a floored divisor, a flip probability)"
        else:
            why = ("a step not known linear in its gradient moves its input, whose share along it no declaration "
                   "bounds (a sign step is not transverse; `crossover.nonlinearly_moved`)")
        return f"{c}: its cap's local slope is not bounded: {why}"
    if UNDECLARED not in c.under:
        return None
    (param,) = {op.param.name for op in d.graph.ops if op.output.name == c.tensor and op.param is not None}
    return f"rests on {param}'s lr across its sign-coherence crossover, which is unlocated: P_eff undeclared"


def declare(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], *,
            base: BaseConstants | None = None, **options):
    """``d`` with each declared read's crossover read at step one by its transform's first-step law at the declared
    input (`_declared`; ``options``: the law's other declared inputs, e.g. ``damping``): `Derivation.crossed_along`
    then gives the step-one change rows measured before a meeting as crossed. A read the law does not cover (`_laws`),
    or along an axis it does not read (`_along`: P_eff not fixed there), has an undetermined step-one crossover,
    crossed at every ratio, each with why in the stated "undetermined finite-width reads". Past step one the hard
    count's crossover stays. Each saturation is located at step one from ``base`` (`_saturation`, advisory), or
    recorded there with why not (no ``base``: none declared). No scale, exponent or rule changes. Refused: as `_laws`,
    a covered read whose fan-in grows along an axis with no crossover to read there (`_check`), and base constants of
    a parameter the derivation lacks."""
    laws, missed = {}, {}
    for op, law, fan_in, why in _laws(d, optimizer, declared, options):
        if why is None:
            for axis in fan_in.size.axes:
                _check(d, op, law, fan_in, axis)
            laws[op.output.name] = (law, fan_in)
        else:
            missed[op.output.name] = (law or SignAction, fan_in, why)
    hard = list(dict.fromkeys(c for cs in d.crossovers.values() for c in cs if _hard(c, SignAction)))
    if base is not None and (unknown := sorted((base.lr.keys() | base.init.keys()) - d.params.keys())):
        raise ValueError(f"base constants of {unknown}: no such parameter in the derivation")
    saturations = {c: ((c,), "no base constants are declared (`BaseConstants`)") if base is None
                   else _saturation(d, c, laws, base) for cs in d.crossovers.values() for c in cs
                   if c.claim == SATURATED}
    whys = [f"{name}: {why}" for name, (*_, why) in missed.items()] + list(dict.fromkeys(
        f"{c.tensor}: {why}" for c in hard if c.tensor in laws and (why := _along(c, *laws[c.tensor])))) + [
        f"{c.tensor}: saturation unlocated: {why}" for c, (_, why) in saturations.items() if why]
    record = Stated("undetermined finite-width reads", "these reads' step-one crossovers are undetermined (the "
                    "declared input's law does not cover them, or a saturation is unlocated): " + "; ".join(whys))

    def read(c):
        if c in hard and c.tensor in laws:
            law, fan_in = laws[c.tensor]
            return _declared(c, law, fan_in) if _along(c, law, fan_in) is None else _undetermined(c, law, record)
        if c in hard and c.tensor in missed:
            undeclared = isinstance(declared, Mapping) and c.tensor not in declared     # no P_eff given for it
            return _undetermined(c, missed[c.tensor][0], record, undeclared)
        return saturations[c][0] if c in saturations else (c,)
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
