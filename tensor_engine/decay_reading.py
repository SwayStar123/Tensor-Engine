"""Which reading a group's weight decay takes. A group whose step is its stored weight's size at its uses (step share 1)
has one rule, lr wd ~ X^0; one whose step is a share X^-rho < 1 of it has two (`results/pro_answers/
HARD_decay_objective.md`): the horizon reading (lr wd ~ X^0, holding c = lr wd steps, the weight capped by a box
falling as X^-rho) and the fixed-point reading (lr wd ~ X^-rho, holding the box, its horizon falling as X^-rho). The
declared run's c chooses between them where the claim `decay_box` decides it; elsewhere the coefficient is
undetermined in c."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .assumptions import Choice, Decided, Decision, Stated
from .crossover import Crossover
from .exponents import ONE, Envelope, Mono, mono_max, mono_min
from . import rules
from .rules import Channel

DECAY_BOX = Stated(
    "decay box",
    "One copy's step is a share X^-rho < 1 of its stored weight at its uses (`Rule.step_share`), so its steps cannot "
    "restore what the horizon reading's decay erases: |W_t - (1 - lr wd)^t W_0| <= lr U (1 - (1 - lr wd)^t) / (lr wd) "
    "(claim `decay_box`), a box falling as X^-rho relative to the init. Where exp(-c) is below it the weight is capped "
    "at a size-dependent box; the fixed-point reading holds the box and lets the horizon fall as X^-rho. A bound: no "
    "collapse is asserted. Past the remnant the radius is lr |E u| / (lr wd), which carries lr's X^-rho only while the "
    "gradient is stationary over the step's second-moment memory and above eps; a vanishing gradient adds its own "
    "size exponent through |E u|.",
    consequence=("decay_box",),
)

DECAY_FIXED_POINT = Stated(
    "decay fixed point",
    "The fixed-point reading lr wd ~ step share holds the weight's box lr U / (lr wd) at every size: its learned part "
    "is coherent over the decay's memory 1 / (lr wd) (a saturated mean update, stationary over that memory). An "
    "incoherent learned part's level lr U / sqrt(lr wd) falls as step_share^(1/2) under it; an exactly scale-invariant "
    "weight has no fixed point to hold (its gradient is tangent), so it never takes this reading.",
    consequence=("decay_box",),
)


ZERO, ONE_RATE = Fraction(0), Fraction(1)


class DecayReading(Choice):
    """A reading of a group's decay where its step share is below 1."""
    HORIZON = "horizon"           # lr wd ~ X^0: the shipped rule, c held
    FIXED_POINT = "fixed_point"   # lr wd ~ step share: the box held (CompleteP's L^(alpha-1) on its hidden weights)


@dataclass(frozen=True)
class DecayRun:
    """The declared base run: lr, weight decay and optimizer steps at the base build. Its horizon c = lr wd steps is
    what the batch / duration rules hold fixed, so the base run's c is every transferred run's."""
    lr: float
    weight_decay: float
    steps: float

    def __post_init__(self):
        if self.lr <= 0 or self.steps <= 0 or not 0 <= self.lr * self.weight_decay < 1:
            raise ValueError(f"{self}: needs lr > 0, steps > 0 and 0 <= lr wd < 1")

    @property
    def horizon(self) -> float:
        return self.lr * self.weight_decay * self.steps


def run_record(lr: float, weight_decay: float) -> Decided:
    """The decision of `DECAY_BOX` a declared run's reading rests on, which `torch_bridge.param_groups` requires its
    base lr and weight decay to match."""
    return Decided(DECAY_BOX.name, Decision.DERIVED,
                   f"decay_box: the reading chosen at base lr {float(lr)} and weight decay {float(weight_decay)}")


@dataclass(frozen=True)
class Reading:
    """One reading of a group's decay: its weight decay and the crossovers in size where it holds (each one's
    ``leading`` is its lr wd exponent along the crossover's axis)."""
    reading: DecayReading
    weight_decay: Mono
    holds: tuple[Crossover, ...]


def step_shares(d) -> dict[str, Mono | Envelope]:
    """By stepped parameter, one copy's step relative to what it stores at its uses: its own change at a use's output
    over that output's forward (the larger of it and the change: the stored weight includes its steps), the least
    over its uses; ONE for a zero init, whose stored weight is its steps."""
    from .solve import _EvalContext      # solve imports parameterization, which imports this module
    ctx = _EvalContext(d.graph, d.assumptions, d.evaluated_factors)
    shares = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        if r.sigma is None:
            shares[name] = ONE
            continue
        found = [_share(op, d, ctx) for op in d.graph.ops if op.param is not None and op.param.name == name]
        shares[name] = mono_min([s for s in found if s is not None] or [ONE])
    return shares


def _share(op, d, ctx) -> Mono | Envelope | None:
    ctx.channel = Channel.SHARED
    ctx.emitted = {c: [] for c in Channel}
    xs = [d.forward[t.name] for t in rules.operands(op)]
    own = mono_max(rules.delta(op, xs, [None] * len(xs), d.scales[op.param.name], ctx) + ctx.emitted[Channel.SHARED])
    return None if own is None else own - mono_max([d.forward[op.output.name], own])


def readings(name: str, horizon_wd: Mono | Envelope, share: Mono | Envelope, run: DecayRun, invariant: bool):
    """(weight decay or `Undetermined`, chosen reading or None, both `Reading`s, stated) of a group whose step share
    is below 1, for the declared ``run``; rho is read along each axis alone (a share falling only on joint rays keeps
    the horizon reading, its box stated). Constants are read at 1 (`UNIT_CROSSOVER_CONSTANT`): the step entry U, the
    stored init and the decay-weighted coherence K_a in base units.
    The horizon reading holds from the base iff its box is below the init's remnant there, c <= ln(1 + wd) (the
    `decay_box` bound, U / (wd s) = 1 / wd); above that only at sizes where the box has fallen below exp(-c). The
    fixed-point reading is chosen once even an incoherent learned part (K_a = 1: lr / sqrt(lr wd (2 - lr wd))) has
    erased the remnant at the base, c > ln(1 + 1 / level), and holds while its own horizon c X^-rho does so. Between
    the two, which one transfers turns on the learned part's coherence over 1 / (lr wd) steps: undetermined in c."""
    from .sde import Undetermined
    c, d = run.horizon, run.lr * run.weight_decay
    rates = {axis: -share.at({axis: ONE_RATE}) for axis in sorted(share.axes) if share.at({axis: ONE_RATE}) < 0}
    fixed_wd = horizon_wd + share
    if not rates:
        return horizon_wd, None, (), (DECAY_BOX,)
    if c == 0:          # nothing decays: every reading is the same run
        return horizon_wd, DecayReading.HORIZON, (), ()
    level = run.lr / math.sqrt(d * (2 - d))
    onset = math.log1p(1 / level)
    box = math.expm1(c) / run.weight_decay       # the box over the remnant at the base, U / (wd s) (e^c - 1)
    horizon = Reading(DecayReading.HORIZON, horizon_wd, tuple(
        _crossover(name, axis, ZERO, -rho, _root(box, rho), "above") for axis, rho in rates.items()))
    fixed = Reading(DecayReading.FIXED_POINT, fixed_wd, tuple(
        _crossover(name, axis, -rho, ZERO, _root(c / onset, rho), "below") for axis, rho in rates.items()))
    both = (horizon, fixed)
    if box <= 1:
        return horizon_wd, DecayReading.HORIZON, both, (DECAY_BOX,)
    if c <= onset:
        return Undetermined(
            f"undetermined in c: {name}'s step share is {share}; at c = {c:.3g} the horizon reading's box exceeds the "
            f"init's remnant at the base (c > ln(1 + wd) = {math.log1p(run.weight_decay):.3g}) and the fixed-point "
            f"reading's remnant is not erased (c <= ln(1 + 1 / level) = {onset:.3g}): which transfers turns on the "
            "learned part's coherence over 1 / (lr wd) steps (claim `decay_box`)"), None, both, (DECAY_BOX,)
    if invariant:
        return Undetermined(
            f"undetermined in c: {name}'s step share is {share} and at c = {c:.3g} the horizon reading's weight is "
            "capped by its box, but the loss is exactly invariant under scaling it, so the fixed-point reading has no "
            "fixed point to hold"), None, both, (DECAY_BOX,)
    return fixed_wd, DecayReading.FIXED_POINT, both, (DECAY_BOX, DECAY_FIXED_POINT)


def _root(x: float, rho: Fraction) -> float:
    """x^(1/rho), inf past the largest float (a saturated crossover)."""
    exponent = math.log(x) / rho
    return math.inf if exponent > 709 else math.exp(exponent)


def _crossover(name, axis, leading, dropped, ratio, holds) -> Crossover:
    """Where along ``axis`` a reading's lr wd exponent ``leading`` holds against the other's ``dropped``: read with
    unit constants and the more demanding coherence, so ``ratio`` is conservative."""
    return Crossover(name, "weight_decay", axis, "decay_box", "alternatives", leading, dropped, (), ratio, 1, None,
                     ("box",), True, holds=holds)
