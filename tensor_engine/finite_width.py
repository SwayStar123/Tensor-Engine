"""The finite-width law of a sign or first-step Adam update's action on its own input (P300 (1), (8), (10)), and the
reading of a derivation by a transform's first-step law (`Transform.action_law`): per read, the fan-in at which the
step's coherent term meets its own (diagonal) term, and per requested width the side it sits on and the drift of the
delivered step there.

For U = G / (|G| + eps) on a matrix of fan-in n whose columns are conditionally Gaussian
(`claims.SIGN_UPDATE_COHERENCE`'s model), with P_eff the declared effective positions (`effective_positions`) and
u = eps / sqrt(Var G):

    A^2 = E ||U x||^2 / m = <s> (C n^2 + V n),   C = m1^2 / P_eff,   V = m2 + (m3 - m2 - m1^2) / P_eff,

m1 = E[Z F], m2 = E[F^2], m3 = E[Z^2 F^2], F = Z / (|Z| + u), Z ~ N(0, 1); at u = 0 (sign): C = (2/pi) / P_eff,
V = 1 - (2/pi) / P_eff, so the terms meet at n = h = pi P_eff / 2 - 1. The derived exponent is the n^2 term's: it holds
for n >> h; below h the action grows like n^(1/2), so a step under the derived lr falls like n^(-1/2). No constant
is fitted. It moves no exponent or coefficient: it says where the derived ones are measurable."""
from __future__ import annotations

import math
from collections import Counter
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

FIRST_STEP_SIGN_LAW = Stated(
    "first-step sign action law",
    "A sign or first-step Adam update's action on its own in-batch input is read by its conditionally Gaussian law at "
    "init, A^2 = <s> (C n^2 + V n) with C = m1^2 / P_eff (`finite_width.SignAction`), at the declared P_eff, fixed "
    "along the axis, and the declared damping u = eps / sqrt(Var G), one value for every row. It is the first step's: "
    "past init P_eff is not derived (P300 T1), so later steps keep the hard use count's crossover, and a change "
    "through them, which contains step one's, may cross where step one's does. For inputs that are not Gaussian "
    "coordinates (an activation's output, a product) it has no error bound.")

BEFORE, AFTER = "before", "after"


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
    law (`Transform.action_law`) it reads ``claim``'s crossover, replacing its count ``reads`` by P_eff."""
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
        m1, m2, m3 = self.moments
        return m2 + (m3 - m2 - m1 * m1) * self.positions.inverse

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
        return self.positions.stated + (FIRST_STEP_SIGN_LAW,)

    def misses(self, graph, op, init: dict) -> str | None:
        """Why the law is not derived for the read ``op`` at init ``init`` (`EffectivePositions.misses`), or None."""
        return self.positions.misses(graph, op, init)

    @property
    def meeting(self) -> float:
        """h = V / C: the fan-in at which the two terms are equal (inf: no coherent term)."""
        return math.inf if self.positions.inverse == 0 else self.own / (self.coherent * self.positions.inverse)

    def action_sq(self, fan_in: float, s: float = 1.0) -> float:
        """A^2 at fan-in ``fan_in`` and input mean square ``s``."""
        return s * (self.coherent * self.positions.inverse * fan_in ** 2 + self.own * fan_in)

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
    """One requested ratio of a read: its fan-in there, its ``side`` of the meeting, ``lr_drift`` (the local slope
    along the axis of the lr that holds the step, over the derived lr's: `SignAction.deficit` times the fan-in's
    exponent, 0 far after) and ``step`` (the delivered step over the base build's under the derived lr)."""
    ratio: float
    fan_in: float
    side: str
    lr_drift: float
    step: float


@dataclass(frozen=True)
class Read:
    """A read's finite-width reading: the use ``tensor`` of ``param`` along ``axis``, its first-step ``law``, the
    ``crossover`` ratio where its fan-in is the meeting, its ``onsets`` (fan-ins) at ``tolerance`` and each requested
    width; ``undetermined``: why its reading is not derived (no widths; no law where the law's premise misses it).
    ``lr_drift`` and ``step`` read this read's action as setting ``param``'s lr (its derived lr holds this read's
    coherent term): every covered read of a parameter with several uses (tied, shared), whether or not the law covers
    the others, is undetermined."""
    param: str
    tensor: str
    axis: str
    base_fan_in: float
    law: SignAction | None = None
    crossover: float | None = None
    tolerance: float | None = None
    onsets: Onsets | None = None
    widths: tuple[Width, ...] = ()
    undetermined: str | None = None

    def __str__(self) -> str:
        if self.undetermined:
            return f"{self.param} lr ({self.tensor}): undetermined, {self.undetermined}"
        at = ", ".join(f"{w.ratio:g}x {w.side} (lr drift {w.lr_drift:+.3f}, step {w.step:.3g} of the base's)"
                       for w in self.widths)
        return (f"{self.param} lr ({self.tensor}): {self.law.what} {self.law.count:.4g}, coherent from fan-in "
                f"{self.law.meeting:.4g} ({self.crossover:.4g}x the base {self.axis}; lr within {self.tolerance:g} "
                f"from fan-in {self.onsets.lr:.4g}), step 1; {at}")


def _fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = next((c for c in primitives.of(op).base_counts(op, graph) if c.input == "fan_in"), None)
    return None if count is None or count.base is None else count


def _laws(d, optimizer, declared, options) -> list:
    """(op, law, fan-in count, why the law misses it at ``d``'s init) of each use whose transform has a first-step law
    (`Transform.action_law`) at its declared input (``declared``: one for every read, or by the use's output name).
    Refused: a name that is no such read, a declaration no use has a law at, and, on a read the law covers, a declared
    count above its hard count where the derivation states that bound (`BaseCount.bound`)."""
    named = isinstance(declared, Mapping)
    init = provenance.zero_set(d)
    out = []
    with provenance.memoized(init):             # the init provenance once for every read
        for op in d.graph.ops:
            if op.param is None or op.param.name not in d.params:
                continue
            given = declared.get(op.output.name) if named else declared
            result = d.params[op.param.name]
            law = None if given is None else optimizer.transform_for(result.param, result.geometry).action_law(
                result.geometry, given, **options)
            count = _fan_in(op, d.graph)
            if law is None or count is None:
                continue
            missed = law.misses(d.graph, op, init)
            hard = next((b for b in primitives.of(op).base_counts(op, d.graph) if b.input == law.reads), None)
            if missed is None and hard is not None and hard.bound and hard.base is not None and law.count > hard.base:
                raise DerivationError(f"{op.output.name}: the {law.what} {law.count:g} exceeds {hard.what} = "
                                      f"{hard.base}, which the derivation states bounds it (`BaseCount.bound`)")
            out.append((op, law, count, missed))
    if named and (unknown := sorted(set(declared) - {op.output.name for op, *_ in out})):
        raise DerivationError(f"declared inputs for {unknown[:3]}: no use there has a first-step law at its input "
                              "(`Transform.action_law`) and a fan-in")
    if not out:
        raise DerivationError(f"declared {type(declared).__name__}: no use has a first-step law at it "
                              "(`Transform.action_law`) and a fan-in")
    return out


def _readable(c: Crossover, law, fan_in: BaseCount) -> bool:
    """Whether ``c`` is the hard count's crossover ``law`` reads: its claim's, above, every step, no unit, the count it
    replaces fixed along the axis and the fan-in growing along it."""
    ray = {c.axis: Fraction(1)}
    return (c.claim == law.claim and c.holds == "above" and c.regime == "any" and not c.unit
            and any(b.input == law.reads and b.size.at(ray) == 0 for b in c.base) and fan_in.size.at(ray) != 0)


def _check(d, op, law, fan_in: BaseCount, axis: str) -> None:
    """Refuses a read whose fan-in grows along ``axis`` but the derivation has no crossover there ``law`` reads, saying
    why (`declare` and `report` share it)."""
    ray = {axis: Fraction(1)}
    found = {c for cs in d.crossovers.values() for c in cs
             if c.tensor == op.output.name and c.claim == law.claim and c.axis == axis}
    if any(_readable(c, law, fan_in) for c in found):
        return
    hard = next((b for b in primitives.of(op).base_counts(op, d.graph) if b.input == law.reads), None)
    if hard is not None and hard.base == 1 and hard.size.at(ray) == 0:
        why = f"its trace records one use per step, so its {law.reads} count bounds the declared one by 1"
    elif found:
        why = "; ".join(sorted({_unread(c, law, ray) for c in found}))
    else:
        why = f"no {law.claim} crossover is recorded"
    raise DerivationError(f"{op.output.name}: the {law.what} has no crossover along {axis} to read: {why}")


def _unread(c: Crossover, law, ray) -> str:
    """Why `_readable` passes over ``c``."""
    if c.holds != "above":
        return "its crossover holds below"
    if c.regime != "any":
        return f"its crossover bounds {c.regime} only"
    if c.unit:
        return f"its crossover reads {', '.join(c.unit)} at 1"
    if not any(b.input == law.reads for b in c.base):
        return f"its crossover is not set by its {law.reads} count"
    return f"its {law.reads} count grows along the axis, so the declared one is not fixed along it"


def _crossing(law, fan_in: BaseCount, axis: str) -> float:
    """The ratio along ``axis`` at which the fan-in is the law's meeting."""
    return (law.meeting / fan_in.base) ** (1 / float(fan_in.size.at({axis: Fraction(1)})))


def _declared(c: Crossover, law, fan_in: BaseCount) -> tuple[Crossover, ...]:
    """``c`` (the hard count's) read at step one by ``law``: where the fan-in is its meeting, with its exact constant;
    past step one it stays."""
    base = tuple(BaseCount(law.reads, f"{c.tensor}'s {law.what}", b.size, law.count) if b.input == law.reads else b
                 for b in c.base)
    first = replace(c, base=base, crossover=_crossing(law, fan_in, c.axis), constant=law.constant, conservative=False,
                    under=tuple(dict.fromkeys(c.under + law.stated)), regime="step one", exact=True)
    return first, replace(c, regime="past step one")


def declare(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], **options):
    """``d`` with each read's crossover read at step one by its transform's first-step law at the declared input
    (`_declared`; ``options``: the law's other declared inputs, e.g. ``damping``): `Derivation.crossed_along` then
    gives the change rows measured before a meeting as crossed. A read the law's premise misses keeps its hard count's
    crossover, each with why in the stated "undetermined finite-width reads". No scale, exponent or rule changes.
    Refused: as `_laws`, and a covered read whose fan-in grows along an axis with no crossover to read there
    (`_check`)."""
    laws, missed_reads = {}, []
    for op, law, fan_in, missed in _laws(d, optimizer, declared, options):
        if missed is None:
            for axis in fan_in.size.axes:
                _check(d, op, law, fan_in, axis)
            laws[op.output.name] = (law, fan_in)
        else:
            missed_reads.append(f"{op.output.name}: {missed}")
    crossovers = {key: tuple(dict.fromkeys(
        new for c in found
        for new in (_declared(c, *laws[c.tensor]) if c.tensor in laws and _readable(c, *laws[c.tensor]) else (c,))))
        for key, found in d.crossovers.items()}
    added = tuple(s for cs in crossovers.values() for c in cs for s in c.stated)
    if missed_reads:
        added += (Stated("undetermined finite-width reads", "the declared input's law is not derived for these reads, "
                         f"which keep the hard count's crossover: {'; '.join(missed_reads)}"),)
    return replace(d, crossovers=crossovers, stated=tuple(dict.fromkeys(d.stated + added)), reach={})


def report(d, optimizer, declared: EffectivePositions | Mapping[str, EffectivePositions], axis: str,
           ratios: Sequence[float], *, tolerance: float = 0.1, **options) -> tuple[Read, ...]:
    """Each read's finite-width reading along ``axis`` at ``ratios`` (to the base build), onsets at ``tolerance``:
    the coefficient is its parameter's lr, whose derived exponent keeps the step only after the meeting (init, eps and
    betas do not read the action). Refused as `declare` refuses."""
    uses = Counter(op.param.name for op in d.graph.ops if op.param is not None)
    out = []
    for op, law, fan_in, missed in _laws(d, optimizer, declared, options):
        rate = float(fan_in.size.at({axis: Fraction(1)}))
        if rate == 0:
            continue
        if missed is not None:
            out.append(Read(op.param.name, op.output.name, axis, fan_in.base, undetermined=missed))
            continue
        _check(d, op, law, fan_in, axis)
        read = Read(op.param.name, op.output.name, axis, fan_in.base, law, _crossing(law, fan_in, axis), tolerance,
                    law.onsets(tolerance))
        if (shared := uses[op.param.name]) > 1:
            out.append(replace(read, undetermined=f"{op.param.name} has {shared} uses (tied or shared): which sets its "
                                                  "lr, and so its drift, is not derived"))
            continue
        fans = [fan_in.base * ratio ** rate for ratio in ratios]
        out.append(replace(read, widths=tuple(Width(ratio, n, law.side(n), rate * law.deficit(n),
                                                    law.delivered(n, fan_in.base)) for ratio, n in zip(ratios, fans))))
    return tuple(out)
