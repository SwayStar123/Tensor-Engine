"""The finite-width law of a sign or first-step Adam update's action on its own input (P300 (1), (8), (10)), and its
reading of a derivation: per sign read, the fan-in at which the step's coherent term meets its own (diagonal) term, and
per requested width the side it sits on and the drift of the delivered step there.

For U = G / (|G| + eps) on a matrix of fan-in n whose columns are conditionally Gaussian
(`claims.SIGN_UPDATE_COHERENCE`'s model), with P_eff the declared effective positions (`effective_positions`) and u = eps / sqrt(Var G):

    A^2 = E ||U x||^2 / m = <s> (C n^2 + V n),   C = m1^2 / P_eff,   V = m2 + (m3 - m2 - m1^2) / P_eff,

m1 = E[Z F], m2 = E[F^2], m3 = E[Z^2 F^2], F = Z / (|Z| + u), Z ~ N(0, 1); at u = 0 (sign): C = (2/pi) / P_eff,
V = 1 - (2/pi) / P_eff, so the terms meet at n = h = pi P_eff / 2 - 1. The derived exponent is the n^2 term's: it holds
for n >> h; below h the action grows like n^(1/2), so a step under the derived lr falls like n^(-1/2). No constant
is fitted. It moves no exponent or coefficient: it says where the derived ones are measurable."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property

from scipy import integrate

from . import primitives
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
    "a momentum history changes P_eff, so later steps keep the hard use count's crossover. Inputs that are not "
    "Gaussian coordinates (an activation's output, a product) follow it only approximately.")

BEFORE, AFTER = "before", "after"


def _moment(f, u: float) -> float:
    """E f(|Z|, u) over Z ~ N(0, 1), by quadrature."""
    value, _ = integrate.quad(lambda z: f(z, u) * math.exp(-z * z / 2), 0, math.inf, epsabs=0, epsrel=1e-13)
    return value * math.sqrt(2 / math.pi)


@dataclass(frozen=True)
class SignAction:
    """The law at ``positions`` (P_eff) and ``damping`` u = eps / sqrt(Var G) (0: the sign limit)."""
    positions: EffectivePositions
    damping: float = 0.0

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

    def secant(self, low: float, high: float) -> float:
        """The log-log slope of A between two fan-ins (P300 (15))."""
        return math.log(self.action_sq(high) / self.action_sq(low)) / (2 * math.log(high / low))

    def delivered(self, fan_in: float, base: float) -> float:
        """(A(n) / n) / (A(b) / b): the step at ``fan_in`` over the one at ``base`` under the derived lr, which holds
        the coherent term's."""
        return (base / fan_in) * math.sqrt(self.action_sq(fan_in) / self.action_sq(base))

    def amplitude_onset(self, tolerance: float) -> float:
        """The fan-in from which A is within ``tolerance`` (relative) of its coherent term (P300 (14))."""
        return self.meeting / ((1 + tolerance) ** 2 - 1)

    def lr_onset(self, tolerance: float) -> float:
        """The fan-in from which the lr holding the step is within ``tolerance`` of the coherent term's."""
        return self.meeting / ((1 - tolerance) ** -2 - 1)

    def slope_onset(self, tolerance: float) -> float:
        """The fan-in from which `deficit` is at most ``tolerance`` (below 1/2)."""
        return self.meeting * (1 / (2 * tolerance) - 1)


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
    """A sign read's finite-width reading: the use ``tensor`` of ``param`` (whose lr is the coefficient it bounds),
    its law, the ``crossover`` ratio along ``axis`` where its fan-in is the meeting, and each requested width."""
    param: str
    tensor: str
    axis: str
    law: SignAction
    base_fan_in: float
    crossover: float
    widths: tuple[Width, ...]

    def __str__(self) -> str:
        at = ", ".join(f"{w.ratio:g}x {w.side} (lr drift {w.lr_drift:+.3f}, step {w.step:.3g} of the base's)"
                       for w in self.widths)
        return (f"{self.param} lr ({self.tensor}): P_eff {self.law.positions.value:.4g}, coherent from fan-in "
                f"{self.law.meeting:.4g} ({self.crossover:.4g}x the base {self.axis}); {at}")


def _fan_in(op, graph) -> BaseCount | None:
    """The fan-in count of a use whose primitive sums over one (None: none, or its base unknown)."""
    count = next((c for c in primitives.of(op).base_counts(op, graph) if c.input == "fan_in"), None)
    return None if count is None or count.base is None else count


def _reads(d, optimizer, positions, damping: float, axis: str | None = None):
    """(op, law, fan-in count) of each use whose transform gives a meeting (`Transform.action_meeting`) at its declared
    P_eff (``positions``: one for every read, or by the use's output name; a use it does not name is not read)."""
    for op in d.graph.ops:
        if op.param is None or op.param.name not in d.params:
            continue
        declared = positions.get(op.output.name) if isinstance(positions, Mapping) else positions
        result = d.params[op.param.name]
        if declared is None or optimizer.transform_for(result.param, result.geometry).action_meeting(
                declared, result.geometry, damping) is None:
            continue
        count = _fan_in(op, d.graph)
        if count is not None and (axis is None or count.size.at({axis: Fraction(1)}) != 0):
            yield op, SignAction(declared, damping), count


def _declared(c: Crossover, law: SignAction, fan_in: BaseCount) -> tuple[Crossover, ...]:
    """``c`` (the hard use count's) read at step one by ``law``: the ratio where the fan-in is the meeting, the terms'
    constants' ratio C P_eff / V; past step one it stays."""
    if c.claim != SIGN_UPDATE_COHERENCE.name or c.holds != "above" or c.regime != "any" or c.unit:
        return (c,)
    p = law.positions
    count = BaseCount("positions", f"{c.tensor}'s declared P_eff ({p.stated[0].name})",
                      next(b.size for b in c.base if b.input == "positions"), p.value)
    at = (law.meeting / fan_in.base) ** (1 / float(c.power * (c.leading - c.dropped)))
    first = replace(c, base=(count,), crossover=at, constant=law.coherent / law.own, conservative=False,
                    under=tuple(dict.fromkeys(c.under + p.stated + (FIRST_STEP_SIGN_LAW,))), regime="step one",
                    declared=True)
    return first, replace(c, regime="past step one")


def declare(d, optimizer, positions: EffectivePositions | Mapping[str, EffectivePositions], *, damping: float = 0.0):
    """``d`` with every sign read's crossover read at its declared P_eff instead of the hard use count
    (`_declared`): `Derivation.crossed_along` then gives the change rows measured before a meeting as crossed. No
    scale, exponent or rule changes. A read whose trace recorded one use per step has no crossover to read: refused."""
    laws = {op.output.name: (law, count) for op, law, count in _reads(d, optimizer, positions, damping)}
    crossovers = {key: tuple(dict.fromkeys(
        new for c in found for new in (_declared(c, *laws[c.tensor]) if c.tensor in laws else (c,))))
        for key, found in d.crossovers.items()}
    read = {c.tensor for found in crossovers.values() for c in found if c.declared}
    if missing := sorted(name for name, (_, count) in laws.items() if count.size.axes and name not in read):
        raise DerivationError(f"declared P_eff of {missing[:3]}: the derivation has no sign crossover there (traced at "
                              "one use per step: its hard count already bounds P_eff by 1)")
    added = tuple(s for cs in crossovers.values() for c in cs for s in c.stated)
    return replace(d, crossovers=crossovers, stated=tuple(dict.fromkeys(d.stated + added)), reach={})


def report(d, optimizer, positions: EffectivePositions | Mapping[str, EffectivePositions], axis: str,
           ratios: Sequence[float], *, damping: float = 0.0) -> tuple[Read, ...]:
    """Each sign read's finite-width reading along ``axis`` at ``ratios`` (to the base build): the coefficient is its
    parameter's lr, whose derived exponent keeps the step only after the meeting (init, eps and betas do not read
    the action)."""
    out = []
    for op, law, count in _reads(d, optimizer, positions, damping, axis):
        rate = float(count.size.at({axis: Fraction(1)}))
        fans = [count.base * ratio ** rate for ratio in ratios]
        out.append(Read(op.param.name, op.output.name, axis, law, count.base, (law.meeting / count.base) ** (1 / rate),
                        tuple(Width(ratio, n, law.side(n), rate * law.deficit(n), law.delivered(n, count.base))
                              for ratio, n in zip(ratios, fans))))
    return tuple(out)
