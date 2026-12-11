"""Which reading a group's weight decay takes. A group whose step is its stored weight's size (step share 1) has one
rule, lr wd ~ X^0; one whose step is a share X^-rho < 1 of it has two (findings 2026-11-24): the horizon reading (lr wd
~ X^0, holding c = lr wd steps, the weight capped by a box falling as X^-rho) and the fixed-point reading (lr wd ~
X^-rho, holding the box, its horizon falling as X^-rho). A declared run's c chooses the horizon reading below its edge
(claim `decay_box`); past it a run declared coherent takes the fixed-point reading, any other is undetermined in c.
The choice is a conditional policy on remnant dominance, not a loss-optimal transfer claim (`DECAY_BOX`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .assumptions import Choice, Decided, Decision, Stated
from .crossover import Crossover
from .exponents import ONE, Envelope, Mono, mono_max
from . import rules
from .rules import Channel, ParamScales

DECAY_BOX = Stated(
    "decay box",
    "One copy's step is a share X^-rho < 1 of what it stores (`Rule.step_share`). Three things are kept apart: (1) the "
    "steady-state cap: a step bound U gives |W_t - a^t W_0| <= lr U (1 - a^t) / (lr wd) (claim `decay_box`), a box "
    "falling as X^-rho against the init under the horizon reading; (2) remnant dominance: which of the init's remnant "
    "a^t W_0 and the learned part is larger, which the box decides only as a bound (an admissible history can have no "
    "learned part at all); (3) loss-optimal transfer, which neither establishes. The engine's reading choice is a "
    "conditional policy on (2) with ||W_0|| and U read at 1 in base units: the general base edge is (1 - q) / q <= wd "
    "||W_0|| / U, q = (1 - lr wd)^steps, with U a uniform step bound (an equilibrium step RMS is not one). Past the "
    "remnant the weight's mean is the stationary displacement lr E u / (lr wd), carrying lr's X^-rho only for a "
    "stationary gradient above eps; a zero-mean step adds an RMS fluctuation instead.",
    consequence=("decay_box",),
)

# `readings`: ln((1 - q) / (q wd)) picks the reading, so it sets the decay exponent; ||W_0|| and U are not derived
DECAY_EDGE = Stated(
    "decay edge at unit sizes",
    "Each decayed weight's init norm ||W_0|| over its uniform step bound U (an equilibrium step RMS is not one) is 1 "
    "in base units, so the edge (1 - q) / q <= wd ||W_0|| / U, q = (1 - lr wd)^steps, between the horizon and "
    "fixed-point readings is (1 - q) / q <= wd.")

DECAY_HORIZON = Stated(
    "decay horizon",
    "The horizon reading (lr wd ~ X^0) holds one horizon c = lr wd steps: the init's retention and the learned part's "
    "memory are the same functions of the step at every size. It is the default objective of a group whose step "
    "share is below 1 when no run is declared (`DecayRun`); it holds no radius there (`decay box`).",
)

DECAY_FIXED_POINT = Stated(
    "decay fixed point",
    "The fixed-point reading (lr wd ~ step share) holds the box lr U / (lr wd) at every size because the learned part "
    "is mean-dominated at every transferred size (Rr = |E L|^2 / E|L - E L|^2 >> 1 for the learned part "
    "L = W_T - a^T W_0), with the mean step's share s = |E u|^2 / E|u|^2 the same at every size; it then holds "
    "lr |E u| / (lr wd) = s^1/2 times the box, within a factor (1 + 1 / Rr)^-1/2: the user's assertion "
    "(`DecayRun.coherent`), which must hold for every affected group at every transferred size; the engine neither "
    "derives nor checks it. A constant step has K_a = (1 + a) / (1 - a), so this reading replaces `decay equilibrium` "
    "(K_a = Theta(1)) for its groups. An incoherent learned part's level lr U / sqrt(lr wd) falls as "
    "step_share^(1/2) under it; an exactly scale-invariant weight has no fixed point and never takes this reading. "
    "The step share it scales by is the derivation's one-step reading: measured on the shipped path it holds for "
    "residual blocks along depth, not for routed MoE members along granularity (a listed known miss).",
    consequence=("decay_box",),
)


ZERO, ONE_RATE = Fraction(0), Fraction(1)
PROBE = Mono.of(decay_probe=1)      # an init scale the forward rules read as a fresh axis (`_share`)


class DecayReading(Choice):
    """A reading of a group's decay where its step share is below 1."""
    HORIZON = "horizon"           # lr wd ~ X^0: the shipped rule, c held
    FIXED_POINT = "fixed_point"   # lr wd ~ step share: the box held (CompleteP's L^(alpha-1) on its hidden weights)


@dataclass(frozen=True)
class DecayRun:
    """The declared base run: lr, weight decay and optimizer steps at the base build. Its horizon c = lr wd steps is
    what the batch / duration rules hold fixed, so the base run's c is every transferred run's. ``coherent``: the user
    declares the learned part mean-dominated with a size-invariant mean share (`DECAY_FIXED_POINT`); the engine does not
    derive it, and without it no run past the horizon reading's edge has a reading."""
    lr: float
    weight_decay: float
    steps: float
    coherent: bool = False

    def __post_init__(self):
        if type(self.coherent) is not bool:
            raise TypeError(f"DecayRun.coherent must be a bool, got {self.coherent!r}")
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
    """One reading of a group's decay: its weight decay and the crossovers in size where it holds along each axis
    alone (each one's ``leading`` is its lr wd exponent there); `holds_at` reads the actual recurrence."""
    reading: DecayReading
    weight_decay: Mono
    holds: tuple[Crossover, ...]


def step_shares(d, capped: bool = True) -> dict:
    """By stepped parameter, one copy's step relative to what it stores, read where the decay recurrence acts: its own
    change at a use's output over its own init's contribution there (``capped``: over the larger of it and the change,
    the stored weight including its steps); ONE for a zero init, whose stored weight is its steps. The own init
    contribution is `own_init`'s, also where another operand leads the output (a nonzero bias added to a larger input).
    `Undetermined` where a use's forward carries no own init term or merges it with others, where no use carries its
    change, or where its uses' shares differ (one decay coefficient, unequal shares)."""
    from .sde import Undetermined
    from .solve import _EvalContext      # solve imports parameterization, which imports this module
    ctx = _EvalContext(d.graph, d.assumptions, d.evaluated_factors)
    shares = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        if r.sigma is None:
            shares[name] = ONE
            continue
        found = {op.output.name: _share(op, d, ctx, capped) for op in d.graph.ops if op.param is not None
                 and op.param.name == name}
        missing = [use for use, share in found.items() if isinstance(share, str)]
        distinct = set(found.values())
        if missing:
            shares[name] = Undetermined(f"the step share is not derived at one of its uses: {found[missing[0]]}")
        elif len(distinct) != 1:
            shares[name] = Undetermined(f"its uses read unequal step shares ({', '.join(sorted(map(str, distinct)))}) "
                                        "under one decay")
        else:
            shares[name] = distinct.pop()
    return shares


def own_init(op, d, ctx):
    """The use's output contribution from its parameter's own init: the forward terms carrying a probe scale on the
    init, the probe removed (None: none carries it, or one merges it with other terms)."""
    xs = [d.forward[t.name] for t in rules.operands(op)]
    terms = rules.forward(op, xs, ParamScales(d.scales[op.param.name].sigma + PROBE, None, None), ctx)
    carried = [t for t in terms if t.at({"decay_probe": ONE_RATE}) > 0]
    if not carried or mono_max(carried).at({"decay_probe": ONE_RATE}) != 1:
        return None
    stored = mono_max(carried) - PROBE
    return None if "decay_probe" in stored.axes else stored


def _share(op, d, ctx, capped: bool):
    """The use's own change over its own init's contribution, ``capped`` at 1 (a str: why it is not derived)."""
    ctx.channel = Channel.SHARED
    ctx.emitted = {c: [] for c in Channel}
    xs = [d.forward[t.name] for t in rules.operands(op)]
    own = mono_max(rules.delta(op, xs, [None] * len(xs), d.scales[op.param.name], ctx) + ctx.emitted[Channel.SHARED])
    if own is None:
        return "no own change reaches it"
    stored = own_init(op, d, ctx)
    if stored is None:
        return "its forward does not carry its own init apart from other terms"
    return own - (mono_max([stored, own]) if capped else stored)


def holds_at(reading: DecayReading, share: float, lr: float, base_lr: float, weight_decay: float,
             steps: float) -> bool:
    """Whether ``reading`` holds for a group rendered at lr ``lr`` and weight decay ``weight_decay`` over ``steps``,
    its actual step share there ``share`` (at the base build 1): the recurrence's retention q = (1 - lr wd)^steps
    against the box base_lr share / (lr wd) (`decay_box`, U and the stored init at 1): the horizon reading needs
    q >= box (1 - q), the fixed-point reading (a coherent learned part) q <= box (1 - q)."""
    d = lr * weight_decay
    if d == 0:
        return True
    q = (1 - d) ** steps
    margin = q - base_lr * share / d * (1 - q)
    return margin >= 0 if reading is DecayReading.HORIZON else margin <= 0


def readings(name: str, horizon_wd: Mono | Envelope, share, run: DecayRun, invariant: bool):
    """(weight decay or `Undetermined`, chosen reading or None, both `Reading`s, stated) of a group whose step share
    is below 1 or not derived, for the declared ``run``: a conditional policy (`DECAY_BOX`). q = (1 - lr wd)^steps;
    the box over the init is 1 / wd at the base (U and the stored init at 1). Horizon: holds where q >= box (1 - q),
    rigorous since the box bounds the learned part; from the base iff (1 - q) / q <= wd. Fixed point: holds the box
    where its own retention is below 1 / (1 + wd), the same edge at the base; chosen past the edge only for a run
    declared coherent, any other is undetermined in c. Crossovers are read along each axis alone; the range a
    rendered group is in is read by `holds_at`."""
    from .sde import Undetermined
    d = run.lr * run.weight_decay
    if d == 0:          # nothing decays: every reading is the same run
        return horizon_wd, DecayReading.HORIZON, (), ()
    decayed = -run.steps * math.log1p(-d)                    # -ln q
    edge = decayed + math.log(-math.expm1(-decayed)) - math.log(run.weight_decay)     # ln((1 - q) / (q wd))
    stated = (DECAY_BOX, DECAY_EDGE)
    if isinstance(share, Undetermined):
        if edge <= 0:       # the base edge reads no share; at other sizes `holds_at` has none to read (refused)
            return horizon_wd, DecayReading.HORIZON, (), (*stated, DECAY_HORIZON)
        return Undetermined(f"undetermined in c: past the horizon reading's edge at c = {run.horizon:.3g} the "
                            f"reading turns on the step share, and {share.reason}"), None, (), stated
    rates = {axis: -share.at({axis: ONE_RATE}) for axis in sorted(share.axes) if share.at({axis: ONE_RATE}) < 0}
    fixed_at = math.log(d) - math.log(-math.expm1(-math.log1p(run.weight_decay) / run.steps))
    both = (Reading(DecayReading.HORIZON, horizon_wd, tuple(
                _crossover(name, axis, ZERO, -rho, edge / rho, "above", True) for axis, rho in rates.items())),
            Reading(DecayReading.FIXED_POINT, horizon_wd + share, tuple(
                _crossover(name, axis, -rho, ZERO, fixed_at / rho, "below", False) for axis, rho in rates.items())))
    if edge <= 0:
        return horizon_wd, DecayReading.HORIZON, both, (*stated, DECAY_HORIZON)
    if invariant:
        return Undetermined(
            f"undetermined in c: {name}'s step share is {share} and at c = {run.horizon:.3g} the horizon reading's "
            "weight is capped by its box, but the loss is exactly invariant under scaling it, so the fixed-point "
            "reading has no fixed point to hold"), None, both, stated
    if not run.coherent:
        return Undetermined(
            f"undetermined in c: {name}'s step share is {share}; at c = {run.horizon:.3g} the horizon reading's box "
            "exceeds the init's retention at the base, and the fixed-point reading holds only a coherent learned part, "
            "which the run does not declare (`DecayRun.coherent`; an incoherent one's radius is the init reading's, "
            "decay_radius='init')"), None, both, stated
    return horizon_wd + share, DecayReading.FIXED_POINT, both, (*stated, DECAY_FIXED_POINT)


def _crossover(name, axis, leading, dropped, log_ratio, holds, upper) -> Crossover:
    """Where along ``axis`` a reading's lr wd exponent ``leading`` holds against the other's ``dropped``, at
    exp(``log_ratio``) (inf past the float range); ``upper``: an upper bound on where it starts to hold."""
    ratio = math.inf if log_ratio > 709 else math.exp(log_ratio)
    return Crossover(name, "lr_weight_decay", axis, "decay_box", "alternatives", leading, dropped, (), ratio, 1, None,
                     ("box",), upper, holds=holds)
