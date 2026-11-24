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
from .crossover import UNIT_CROSSOVER_CONSTANT, Crossover
from .exponents import ONE, Envelope, Mono, mono_max, mono_min
from . import rules
from .rules import Channel

DECAY_BOX = Stated(
    "decay box",
    "One copy's step is a share X^-rho < 1 of what it stores (`Rule.step_share`), so under the horizon reading its "
    "learned part is boxed by lr U / (lr wd) (claim `decay_box`), falling as X^-rho against the init: where the init's "
    "retention (1 - lr wd)^steps is below the box, the weight is capped at a size-dependent box. A bound, no collapse "
    "asserted. Past the remnant the radius is lr |E u| / (lr wd): lr's X^-rho only while the gradient is stationary "
    "over the step's second-moment memory and above eps (a vanishing gradient adds its own exponent through |E u|).",
    consequence=("decay_box",),
)

DECAY_FIXED_POINT = Stated(
    "decay fixed point",
    "The fixed-point reading (lr wd ~ step share) holds the box lr U / (lr wd) at every size: the learned part is a "
    "coherent mean step of size U over the decay's memory 1 / (lr wd), declared by the run (`DecayRun.coherent`). An "
    "incoherent learned part's level lr U / sqrt(lr wd) falls as step_share^(1/2) under it; an exactly scale-invariant "
    "weight has no fixed point (its gradient is tangent) and never takes this reading.",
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
    what the batch / duration rules hold fixed, so the base run's c is every transferred run's. ``coherent``: the user
    declares the learned part a coherent mean step over the decay's memory (`DECAY_FIXED_POINT`); the engine does not
    derive it, and without it no run past the horizon reading's edge has a reading."""
    lr: float
    weight_decay: float
    steps: float
    coherent: bool = False

    def __post_init__(self):
        if self.lr <= 0 or self.steps <= 0 or not 0 <= self.lr * self.weight_decay < 1:
            raise ValueError(f"{self}: needs lr > 0, steps > 0 and 0 <= lr wd < 1")

    @property
    def horizon(self) -> float:
        return self.lr * self.weight_decay * self.steps


def run_record(run: DecayRun) -> Decided:
    """The decision of `DECAY_BOX` a declared run's reading rests on; `torch_bridge.param_groups` requires its base
    lr, weight decay and steps to match."""
    return Decided(DECAY_BOX.name, Decision.DERIVED, f"decay_box: the reading chosen for base lr {float(run.lr)}, "
                   f"weight decay {float(run.weight_decay)} and steps {float(run.steps)}")


@dataclass(frozen=True)
class Reading:
    """One reading of a group's decay: its weight decay and the crossovers in size where it holds (each one's
    ``leading`` is its lr wd exponent along the crossover's axis)."""
    reading: DecayReading
    weight_decay: Mono
    holds: tuple[Crossover, ...]

    def outside(self, ratios) -> Crossover | None:
        """A crossover the size ``ratios`` pass, read on their joint ray: sum_i rho_i ln(ratio_i) against the
        threshold rho_i ln(crossover_i) every axis shares (None: it holds there)."""
        if not self.holds:
            return None
        reach = sum(float(abs(c.leading - c.dropped)) * math.log(ratios.get(c.axis, 1.0)) for c in self.holds)
        first = self.holds[0]
        threshold = float(abs(first.leading - first.dropped)) * math.log(first.crossover)
        return first if (reach > threshold if first.holds == "below" else reach < threshold) else None


def step_shares(d) -> dict[str, Mono | Envelope]:
    """By stepped parameter, one copy's step relative to what it stores at its uses: its own change at a use's output
    over that output's forward (the larger of it and the change: the stored weight includes its steps), the least
    over its uses; ONE for a zero init, whose stored weight is its steps. Absent where no use carries its change."""
    from .solve import _EvalContext      # solve imports parameterization, which imports this module
    ctx = _EvalContext(d.graph, d.assumptions, d.evaluated_factors)
    shares = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        if r.sigma is None:
            shares[name] = ONE
            continue
        found = [s for op in d.graph.ops if op.param is not None and op.param.name == name
                 if (s := _share(op, d, ctx)) is not None]
        if found:       # (none: no use's output carries its own change, so no share is derived)
            shares[name] = mono_min(found)
    return shares


def _share(op, d, ctx) -> Mono | Envelope | None:
    ctx.channel = Channel.SHARED
    ctx.emitted = {c: [] for c in Channel}
    xs = [d.forward[t.name] for t in rules.operands(op)]
    own = mono_max(rules.delta(op, xs, [None] * len(xs), d.scales[op.param.name], ctx) + ctx.emitted[Channel.SHARED])
    return None if own is None else own - mono_max([d.forward[op.output.name], own])


def readings(name: str, horizon_wd: Mono | Envelope, share: Mono | Envelope, run: DecayRun, invariant: bool):
    """(weight decay or `Undetermined`, chosen reading or None, both `Reading`s, stated) of a group whose step share
    is below 1 for the declared ``run``, rho read along each axis alone (a share falling only on joint rays keeps the
    horizon reading, its box stated). U and the stored init are read at 1 in base units (`UNIT_CROSSOVER_CONSTANT`);
    q = (1 - lr wd)^steps is the init's retention and 1 / wd the box over the init (`decay_box`).
    Horizon: holds where q >= box (1 - q) X^-rho, rigorous since the box bounds the learned part; from the base iff
    (1 - q) / q <= wd. Fixed point: holds the box at every size where its learned part is coherent, so where its own
    retention (lr wd ~ X^-rho) is below 1 / (1 + wd): from the base iff (1 - q) / q >= wd, the same edge. Past the
    edge it is chosen only for a run declared coherent; otherwise the learned part's level, between the incoherent
    lr / sqrt(lr wd) and the box, decides, and the coefficient is undetermined in c."""
    from .sde import Undetermined
    rates = {axis: -share.at({axis: ONE_RATE}) for axis in sorted(share.axes) if share.at({axis: ONE_RATE}) < 0}
    if not rates:
        return horizon_wd, None, (), (DECAY_BOX,)
    d = run.lr * run.weight_decay
    if d == 0:          # nothing decays: every reading is the same run
        return horizon_wd, DecayReading.HORIZON, (), ()
    decayed = -run.steps * math.log1p(-d)                    # -ln q
    edge = decayed + math.log(-math.expm1(-decayed)) - math.log(run.weight_decay)     # ln((1 - q) / (q wd))
    fixed_at = math.log(d) - math.log(-math.expm1(-math.log1p(run.weight_decay) / run.steps))
    horizon = Reading(DecayReading.HORIZON, horizon_wd, tuple(
        _crossover(name, axis, ZERO, -rho, edge / rho, "above", True) for axis, rho in rates.items()))
    fixed = Reading(DecayReading.FIXED_POINT, horizon_wd + share, tuple(
        _crossover(name, axis, -rho, ZERO, fixed_at / rho, "below", False) for axis, rho in rates.items()))
    both, stated = (horizon, fixed), (DECAY_BOX, UNIT_CROSSOVER_CONSTANT)
    if edge <= 0:
        return horizon_wd, DecayReading.HORIZON, both, stated
    if not run.coherent:
        return Undetermined(
            f"undetermined in c: {name}'s step share is {share}; at c = {run.horizon:.3g} the horizon reading's box "
            "exceeds the init's retention at the base, and the fixed-point reading holds only a coherent learned part, "
            "which the run does not declare (`DecayRun.coherent`; an incoherent one's radius is the init reading's, "
            "decay_radius='init')"), None, both, stated
    if invariant:
        return Undetermined(
            f"undetermined in c: {name}'s step share is {share} and at c = {run.horizon:.3g} the horizon reading's "
            "weight is capped by its box, but the loss is exactly invariant under scaling it, so the fixed-point "
            "reading has no fixed point to hold"), None, both, stated
    return horizon_wd + share, DecayReading.FIXED_POINT, both, (*stated, DECAY_FIXED_POINT)


def _crossover(name, axis, leading, dropped, log_ratio, holds, upper) -> Crossover:
    """Where along ``axis`` a reading's lr wd exponent ``leading`` holds against the other's ``dropped``, at
    exp(``log_ratio``) (inf past the float range); ``upper``: an upper bound on where it starts to hold."""
    ratio = math.inf if log_ratio > 709 else math.exp(log_ratio)
    return Crossover(name, "lr_weight_decay", axis, "decay_box", "alternatives", leading, dropped, (), ratio, 1, None,
                     ("box",), upper, holds=holds)
