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

from . import crossover, primitives, provenance
from .assumptions import DECAY_STEP_STATIONARITY, SAFE_END, Stated
from .claims import SIGN_UPDATE_COHERENCE
from .constants import MOMENT_TOLERANCE, checked, midpoint
from .crossover import BaseCount, Crossover
from .effective_positions import EffectivePositions, routed
from .errors import DerivationError, OpenBranchConstants, StraddledCrossover
from .exponents import ONE, Envelope, Mono, Scale, is_envelope, joint, mono_max, mono_min
from .formats import floor_log2
from .gauss_quad import MAX_SHIFT, MIN_RMS, Program, expectations, rms_range

FIRST_STEP_SIGN_LAW = Stated(
    "first-step sign action law",
    "A conditional prediction of step one: a sign or first-step Adam update's action on its own input is its "
    "conditionally Gaussian law at init (`finite_width.SignAction`) at the declared input law's certified P_eff (or "
    "bracket), fixed along the axis, and the declared damping u = eps / sqrt(Var G), one value for every row. Advisory "
    "past step one (P_eff not derived past init); no error bound for non-Gaussian inputs. P_eff and the meeting fan do "
    "not determine the width drift of the loss-optimal lr: they fix step one's action, not the optimum (a referee's "
    "counterexample: a two-group toy on its plateau whose optimum drifts).")

BEFORE, AFTER, UNDETERMINED_SIDE = "before", "after", "undetermined side"
STABLE_END, COUNTED = "stable end", "counted"      # a count's lr bracket executed at its stable end, or exactly
PROBE = ":count_probe"      # a probe of how an update gain moves with P_eff (`exponents.RESERVED_AXIS_PREFIXES`)
UNDECLARED = Stated("P_eff undeclared", "no input law (P_eff) is declared for the read (`declare`): its step-one "
                    "sign-coherence crossover is unlocated, so the rows resting on its update are undetermined")


def _damped_bounds(u: float) -> tuple[tuple[Fraction, Fraction], ...]:
    """Certified enclosures of E[Z F], E[F²], E[(Z F)²], F = Z / (|Z| + u). Small u: F = sign(Z) (1 - u/(|Z| + u)),
    bounded on the cells touching zero. Large u: the quotient's denominator rescaled by 2^-e (e = floor(log2 u)),
    keeping the slots of order one."""
    box = rms_range(u)  # u's positive lower end is what `inv`'s growth bound is taken from (`positive`)
    exponent = floor_log2(box[0])
    b = Program()
    z, p = b.var(), b.param(0)
    if exponent < 0:
        unit = 1
        # Scale the ratio only enough to keep u above the core's absolute precision.
        factor = 2 ** max(0, floor_log2(MIN_RMS) - exponent)
        box = tuple(x * factor for x in box)
        ratio = b.mul(p, b.inv(b.add(b.scaled(factor, b.abs(z)), p)))
        f = b.mul(b.sign(z), b.sub(b.rat(1), ratio))
    else:
        unit = 2 ** exponent  # F is of order 1/u: F * unit = z / (|z| / unit + u / unit), with u / unit in [1, 2).
        shrink = Fraction(1, unit)
        f = b.mul(z, b.inv(b.add(b.scaled(shrink, b.abs(z)), b.scaled(shrink, p))))
    zf = b.mul(z, f)
    slots = (zf, b.sq(f), b.sq(zf))
    scale = min(2 ** MAX_SHIFT, 1 / u)  # resolve the transition at zero as finely as the grid allows
    bounds = expectations(b, slots, scale, tolerance=MOMENT_TOLERANCE, box=(box,))
    return tuple((lo / s, hi / s) for (lo, hi), s in zip(bounds, (unit, unit ** 2, unit ** 2), strict=True))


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
        return tuple(midpoint(checked(f"sign action m{i} at damping u = {self.damping:g}", *bounds, 0))
                     for i, bounds in enumerate(_damped_bounds(self.damping), 1))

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
        rows = "" if self.law.positions.own_row else " on the rows behind its normaliser (its own row undetermined)"
        rows += "".join(f", at {a} x{r:g}" for a, r in self.law.positions.built if r != 1)
        return (f"{self.param} lr ({self.tensor}), a step-one prediction{rows} conditional on {premises} and the "
                f"declared damping u = {self.law.damping:g}: {self.law.what} {_shown((low.count, high.count), '.4g')}, "
                f"coherent from fan-in {_shown((low.meeting, high.meeting), '.4g')} ({_shown(self.crossover, '.4g')}x "
                f"the base {self.axis}; lr within {self.tolerance:g} from fan-in "
                f"{_shown(tuple(o.lr for o in self.onsets), '.4g')}); {at}")


def _shown(span: tuple[float, float], spec: str) -> str:
    low, high = span
    return format(low, spec) if low == high else f"{low:{spec}} to {high:{spec}}"


def _span(values) -> tuple[float, float]:
    values = tuple(values)
    return min(values), max(values)


def _fan_in(op, graph) -> BaseCount | None:
    from .defn.bases import update_fan_in
    from .defn.structure import use
    return update_fan_in(use(op), graph) if op.param is not None else None


def fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = _fan_in(op, graph)
    return None if count is None or count.base is None else count


def _laws(d, optimizer, declared, options) -> list:
    """(op, law or None, fan-in or None, why its step-one crossover is undetermined or None) per use with a first-step
    law at its declared input (``declared``: for every read, or by output name; empty: none) or carrying the hard
    crossover such a law reads (`_hard`). Undetermined: no law or fan-in there, the law's premise misses it, its
    parameter has several uses or is depth-tied, or its P_eff is an uncertified estimate (`EffectivePositions.span`
    None). Refused: a name, or a single declaration, no use has a law at; a P_eff above the bound its law
    establishes, read at the law's build."""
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
            elif (shared := uses[op.param.name]) > 1 or op.param.depth_tied:
                why = (f"crossover undetermined: {op.param.name} has "
                       + (f"{shared} uses (tied or shared)" if shared > 1 else "a use in every block (depth-tied)")
                       + ", whose gradients its step sums: needs a declared joint update law across them")
            elif law.positions.span is None:
                error = law.positions.error
                why = (f"crossover undetermined: the {law.what} is an uncertified estimate, {law.count:.4g} (advisory"
                       + ("" if error is None else f", estimated error {error:.2g} on 1/P_eff")
                       + "), with no certified interval to decide a side")
            hard = next((b for b in primitives.of(op).base_counts(op, d.graph) if b.input == law.reads), None)
            cap = None if hard is None else _count_at(hard.base, hard.size, dict(law.positions.built))
            if why is None and law.bounded and cap is not None and (most := law.ends[1].count) > cap:
                raise DerivationError(f"{op.output.name}: the {law.what} {most:g} exceeds {hard.what} = {cap} at its "
                                      "build, which its input law bounds it by")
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
        why = ("its trace records one use per step, where P_eff is 1 under every input law and no "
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
    if c.axis in dict(law.positions.built):
        return f"P_eff is not fixed along {c.axis} (its law's counts move along it)"
    others = [b.size for b in c.located_by if b.input != law.reads] + ([] if fan_in is None else [fan_in.size])
    if off := sorted({a for a, r in law.positions.built if r != 1} & {a for size in others for a in size.axes}):
        return (f"its fan-in or another count its location reads moves along {', '.join(off)}, which its law's build "
                "holds off the base")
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
                    held=law.positions.built)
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


def counted(d, ratios: Mapping[str, float] | None = None) -> dict[str, EffectivePositions]:
    """Every sign read's P_eff at the build ``ratios`` (to the base's; an axis left out at its base), for `declare`:
    its primitive's own law (`Primitive.positions_law`), else from its own counts (`effective_positions.routed`): over
    the uses per step its hard crossovers count, at its member's exposure k / N (`ParamGeometry.routed`; a dense
    read's is 1). Each law records the build on the axes its counts move along (`EffectivePositions.built`). A read
    with an unknown count at the base build, or whose route recorded no exposure, is left out (`declare` then records
    it as undeclared); one whose crossovers count differently, or whose uses carry several exposures, is refused."""
    ratios = ratios or {}
    if unknown := sorted(set(ratios) - d.graph.scaling_axes):
        raise DerivationError(f"counted: the build's ratios name {unknown}, no scaling axis of the graph")
    out, counts_of = {}, {}
    for c in dict.fromkeys(c for cs in d.crossovers.values() for c in cs if _hard(c, SignAction)):
        counts_of.setdefault(c.tensor, []).extend(b for b in c.base if b.input == SignAction.reads)
    for op in d.graph.ops:
        hard = counts_of.get(op.output.name)
        if op.param is None or op.param.name not in d.params or not hard:
            continue
        if (own := primitives.of(op).positions_law(op, d.graph, ratios)) is not None:
            out[op.output.name] = own
            continue
        routes = d.params[op.param.name].geometry.routed
        counts = {_count_at(b.base, b.size, ratios) for b in hard}
        shares = {1 if share is None else _count_at(share.constant, share.scale, ratios) for share in routes} or {1}
        if len(counts - {None}) > 1 or len(shares) > 1:
            raise DerivationError(f"{op.output.name}: counts {sorted(map(str, counts))} at exposures "
                                  f"{sorted(map(str, shares))}: one read's P_eff needs one of each")
        if len(counts) == 1 and None not in counts | shares:
            (count,), (share,) = counts, shares
            axes = {axis for b in hard for axis in b.size.axes} | {
                axis for route in routes if route is not None and route.scale is not None for axis in route.scale.axes}
            out[op.output.name] = replace(routed(count, float(share)),
                                          built=tuple(sorted((axis, float(ratios.get(axis, 1))) for axis in axes)))
    return out


def _count_at(base, size: Mono, ratios: Mapping[str, float]):
    """A count of base value ``base`` (None: unknown) and scale ``size`` at the build ``ratios``: a whole count exactly
    (`Mono.count`); a mean or a share times its factor, exact where its powers are whole."""
    if base is None or not any(ratios.get(axis, 1) != 1 for axis in size.axes):
        return base
    if isinstance(base, int):
        return size.count({axis: ratios.get(axis, 1) for axis in size.axes}, base)
    powers = {axis: size.at({axis: Fraction(1)}) for axis in size.axes}
    if all(power.denominator == 1 for power in powers.values()):
        return base * math.prod(Fraction(ratios.get(axis, 1)) ** int(power) for axis, power in powers.items())
    return base * size.factor(ratios)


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
    crossed at every ratio, each with why in the stated "undetermined finite-width reads"; so has the own row of a read
    whose law counts only the rows behind it (`EffectivePositions.own_row`). Past step one the hard count's crossover
    stays. No scale, exponent or rule changes. Refused: as `_laws`, and a covered read whose fan-in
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
    behind = sorted({c.tensor for c in hard if c.tensor in laws and not laws[c.tensor][0].positions.own_row})
    whys = [(name, why) for name, (*_, why) in missed.items()] + list(dict.fromkeys(
        (c.tensor, why) for c in hard if c.tensor in laws and (why := _along(c, *laws[c.tensor])))) + [
        (name, "its own row's crossover is undetermined: its law counts only the rows behind its normaliser")
        for name in behind]
    record = Stated("undetermined finite-width reads", "The declared input's law does not cover these reads, whose "
                    "step-one crossover is undetermined.", at=tuple(dict.fromkeys(name for name, _ in whys)),
                    reasons=tuple(f"{name}: {why}" for name, why in whys))

    def read(key, c):
        if c in hard and c.tensor in laws:
            law, fan_in = laws[c.tensor]
            own = key == (c.quantity, c.tensor) and not law.positions.own_row
            return _undetermined(c, law, record) if own or _along(c, law, fan_in) else _declared(c, law, fan_in)
        if c in hard and c.tensor in missed:
            undeclared = isinstance(declared, Mapping) and c.tensor not in declared     # no P_eff given for it
            return _undetermined(c, missed[c.tensor][0], record, undeclared)
        return (c,)
    crossovers = {key: tuple(dict.fromkeys(new for c in found for new in read(key, c)))
                  for key, found in d.crossovers.items()}
    found = [c for cs in crossovers.values() for c in cs]
    added = crossover.stated(found) + ((record,) if whys else ())
    return replace(d, crossovers=crossovers, stated=tuple(dict.fromkeys(d.stated + added)),
                   conventions=tuple(dict.fromkeys(d.conventions + crossover.conventions(found))), reach={})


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
    if off := sorted({f"{a} x{float(ratios.get(a, 1)):g} (read at x{r:g})" for c in signs for a, r in c.held
                      if float(ratios.get(a, 1)) != r}):
        return (f"its P_eff's counts move along {', '.join(off)}: the meeting read at its law's build is not the "
                "compared builds'")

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
    if span is None and (off := sorted({f"{a} x{r:g}" for c in signs for a, r in c.held if r != 1})):
        return OpenBranchConstants(f"{what} = {value}: its meeting was read at {', '.join(off)}, not at the base "
                                   "build it is compared with")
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


def moving(d, rules: Mapping, axis: str, branched: dict, span: tuple[float, float] | None = None) -> Callable:
    """`torch_bridge.param_groups`' ``moving`` along ``axis``: `exponents.joint`, except that an envelope whose
    branches move apart executes the branch a declared P_eff decides over ``span`` (`branch`), recorded in
    ``branched`` by (parameter, coefficient); refused (`OpenBranchConstants`, saying why) where none is. An lr resting
    on a count (`Rule.count_law`, of ``rules``) executes its limit branch times the exact factor where declared counts
    give P_eff at both builds (`count_factor`), its decay following (`CountLaw.decay_slope`); else its rule's stable
    end (`SAFE_END`). Either is recorded in ``branched`` with what it rests on."""
    def decided(value, ratios, what: str) -> Scale:
        try:
            return joint(value, ratios, what)
        except OpenBranchConstants as error:
            name, coefficient = what.rsplit(".", 1)
            found = _decided(d, name, value, ratios, axis, what, span)
            if isinstance(found, OpenBranchConstants):
                raise found from error
            branched.setdefault((name, coefficient), found)
            return found.value

    def law_branch(limit, ratios, what: str) -> Mono:
        """The limit's branch at the build: one its count moves alike (`decided`), else the side of the step-one
        sign-coherence crossover the declared P_eff puts the builds on (`_decided`)."""
        if len({law_power for law_power in map(rules[what.rsplit(".", 1)[0]].count_law.power,
                                               _monomials(limit))}) == 1:
            return decided(limit, ratios, what)
        found = _decided(d, what.rsplit(".", 1)[0], limit, ratios, axis, what, span)
        if isinstance(found, OpenBranchConstants):
            raise found
        return found.value

    def read(value, ratios, what: str):
        name, coefficient = what.rsplit(".", 1)
        rule = rules.get(name)
        law = None if rule is None else rule.count_law
        if law is None or coefficient not in ("lr", "weight_decay") or not law.moves(ratios):
            return decided(value, ratios, what)
        found = count_factor(d, name, law, ratios)
        if coefficient == "weight_decay":
            executed = decided(value, ratios, what)
            if found is None:
                return executed
            if law.decay_slope is None:
                if DECAY_STEP_STATIONARITY in rule.assumes:
                    raise OpenBranchConstants(f"{what} = {value}: its equilibrium follows an lr executed at its "
                                              "count's exact factor, which it is no derived function of")
                return executed
            lr = read(rule.lr, ratios, f"{name}.lr")
            moved = lr.value(ratios) / decided(rule.lr, ratios, f"{name}.lr").value(ratios)
            return Counted(executed, moved ** float(law.decay_slope))
        if found is None:
            executed = decided(value, ratios, what)
            branched[name, coefficient] = _with(branched.get((name, coefficient)), Branch(
                executed, STABLE_END, f"{what} executed at its count's stable end {executed}: no declared count gives "
                f"its P_eff at {dict(ratios)}", (SAFE_END,)))
            return executed
        factor, premises = found
        limit = law_branch(law.limit, ratios, what)
        branched[name, coefficient] = _with(branched.get((name, coefficient)), Branch(
            limit, COUNTED, f"{what} executed as {limit} times its count's exact factor {factor:.6g}^{law.power(limit)}",
            premises))
        return Counted(limit, factor ** float(law.power(limit)))
    return read


def _with(earlier: Branch | None, count: Branch) -> Branch:
    """A count's execution after the branch ``earlier`` decided its limit (if any; not an earlier build's count): both
    premises."""
    if earlier is None or earlier.side in (STABLE_END, COUNTED):
        return count
    return count._replace(why=f"{earlier.why}; {count.why}", premises=tuple(dict.fromkeys(earlier.premises
                                                                                          + count.premises)))


class Counted(NamedTuple):
    """A coefficient executed as ``monomial`` times an exact count ``factor`` (`moving`): its `value` as a Scale's."""
    monomial: Mono
    factor: float

    def value(self, ratios: Mapping[str, float], scale: float = 1.0) -> float:
        return self.factor * self.monomial.value(ratios, scale)


@dataclass(frozen=True)
class CountLaw:
    """An lr whose update gain reads P_eff off ``claim`` (`primitives.POSITIONS_CLAIMS`) at its leading term, where a
    recorded crossover (a count fixed along its axis: `crossover.Crossover`) leaves the dropped term leading at the
    base build: ``limit``, the lr at the leading term; ``reading``, P_eff's exponent there; ``shift``, the dropped
    term over the leading one along those crossovers' axes; ``powers``, per limit branch the power of P_eff it moves by
    (`count_law`); ``decay_slope``, how its step-stationary decay moves with it, in exponents (None: by no one power)."""
    claim: str
    limit: Scale
    reading: Mono
    shift: Mono
    powers: tuple[tuple[Mono, Fraction], ...]
    decay_slope: Fraction | None = None

    def power(self, branch: Mono) -> Fraction:
        return dict(self.powers).get(branch, Fraction(0))

    @property
    def stable_end(self) -> Scale:
        """The lr at the dropped term wherever that lowers a branch, each by its own power (`SAFE_END`)."""
        return mono_max(mono_min(m + self.shift * self.power(m) for m in g) for g in _groups(self.limit))

    def moves(self, ratios: Mapping[str, float]) -> bool:
        """Whether a build at ``ratios`` moves an axis its dropped term moves along."""
        return any(float(ratios.get(a, 1)) != 1 for a in self.shift.axes)


def _groups(x: Scale) -> tuple[tuple[Mono, ...], ...]:
    return ((x,),) if isinstance(x, Mono) else x.groups


def _monomials(x: Scale) -> tuple[Mono, ...]:
    return tuple(dict.fromkeys(m for g in _groups(x) for m in g))


def count_law(d, optimizer, name: str, lr: Scale) -> CountLaw | None:
    """``name``'s `CountLaw` at its derived ``lr``, or None: no use reads P_eff off a count a crossover leaves led by its
    dropped term at the base, or that lowers no branch. Each lr branch is the stored update over the update gain that
    holds its change (lr = c - gain, one c for every branch), so its power of P_eff is minus that gain's, probed
    (`rules.update_gains` at P_eff times `PROBE`; any structure, every gain term). Refused: uses reading different
    counts."""
    from .claims import CLAIMS
    from .rules import update_gains
    if not isinstance(lr, (Mono, Envelope)):
        return None
    found = set()
    for op in d.graph.ops:
        if op.param is None or op.param.name != name:
            continue
        for claim, inputs in d.positions_reads.get(op.output.name, ()):
            led = {c.axis: c.dropped - c.leading for c in d.crossovers.get(("delta", op.output.name), ())
                   if c.tensor == op.output.name and c.claim == claim and c.holds == "above"
                   and c.kind == "identity" and c.regime == "any"}
            reading = mono_max(CLAIMS[claim].exponent(**dict(inputs)))
            if led and isinstance(reading, Mono):
                found.add((claim, reading, Mono.from_dict(led)))
    if len(found) > 1:
        raise DerivationError(f"{name}: its uses read P_eff off different counts {sorted(map(str, found))}: one lr "
                              "needs one")
    if not found:
        return None
    ((claim, reading, shift),) = found
    r = d.params[name]
    how = optimizer.structure_for(r.param, r.geometry)
    fi, fo, rank = r.geometry.read_fan_in, r.param.fan_out, optimizer.rank_for(r.param, r.geometry)
    gains = update_gains(fi, fo, how, positions=reading, rank=rank)
    branches = _monomials(lr)
    common = next((c for c in dict.fromkeys(m + g for m in branches for g in gains)
                   if mono_min(c - g for g in gains) == lr), None)
    if common is None:
        return None
    probe = Mono.of(**{PROBE: 1})
    probed = mono_min(common - g for g in update_gains(fi, fo, how, positions=reading + probe, rank=rank))
    powers = tuple((m, power) for p in _monomials(probed) if (power := p.get(PROBE)) > 0
                   if (m := Mono.from_dict({a: p.get(a) for a in p.axes if a != PROBE})) in branches)
    return CountLaw(claim, lr, reading, shift, powers) if powers else None


def count_factor(d, name: str, law: CountLaw, ratios: Mapping[str, float]) -> tuple[float, tuple[Stated, ...]] | None:
    """(P_eff at the build ``ratios`` over its base value, over its reading's factor, which ``law``'s limit already
    moves by; the law it rests on) where declared counts give ``name``'s P_eff at both builds (`counted`), moving along
    every axis its dropped term does, else None. Read on the graph's axes only: an axis off it (the batch the SDE
    scales the lr along) holds its base count."""
    graph_ratios = {a: ratios[a] for a in d.graph.scaling_axes if a in ratios}
    outputs = [op.output.name for op in d.graph.ops if op.param is not None and op.param.name == name]
    here, base = counted(d, graph_ratios), counted(d)
    found = {(here[o], base[o]) for o in outputs
             if o in here and o in base and law.shift.axes <= {axis for axis, _ in here[o].built}}
    if len(found) != 1:
        return None
    ((at, start),) = found
    return at.value / start.value / law.reading.factor(graph_ratios), at.stated
