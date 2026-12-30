"""Onset ("Theta(1) from step k"): which tensors, gradients and updates are identically zero at each step, and
(`orders`) their width orders step by step until they reach the derivation's steady orders.

A structural-zero analysis over the graph with one small rule per primitive (`Primitive.forward_zero`,
`backward_zero`, `changes`), given the zero-initialised parameters. A parameter's update at step k is nonzero iff its
gradient at theta_{k-1} is (every update transform has T(g) = 0 iff g = 0: the pairing claims; weight decay keeps 0 at
0), except a nonzero parameter whose step moves it on a zero gradient (``stepping``: declared decay),
which moves from step 1. A parameter whose gradient is zero at the fixed point has no gradient-driven rate
(zero_gradient_fixed_point), reported as `DegenerateInit` (`solve.derive` rejects it), not as a rate; so is a selection
whose ranking is zero or copied along the ranked dim at init (every position ties). Generically: a sum
of structurally nonzero terms is nonzero. Readings involving moved constants are conditional
on `Onset.stated`; without the core only possible liveness is reported.

Floats: a zero that is a product with an exact zero is exact in IEEE arithmetic under any rounding or summation order
while every value is finite and no eps vanishes in the state dtype (`compounding.vanishes`); a zero by cancellation
(`cancelled`) or identical copies (`copies.computed`) holds only in exact arithmetic (`assumptions.EXACT_CANCELLATION`).

Activations declare phi(0) == 0 and phi'(0) == 0 and their flat pieces (`activations.Activation`), read at a tensor's
known one value (`_values`: a zero plus a constant); a function traced as a composition is analysed as one
(`activations.SHIFTED`). Used by `solve.derive` (kept free of the LP machinery, see `nondegeneracy`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from fractions import Fraction
import contextvars
import functools
import math
from typing import Callable, Collection, Iterable, NamedTuple, TypeVar

from . import copies as copy_sets, core, provenance, roles, rule_memo, rules
from .defn import memo as structural
from .assumptions import (BOX_CORNER_PEAK, CROSS_ENTROPY_SHIFT, EXACT_COPIES, INIT_KINK_DENSITY,
                          FIXED_ID_LAW, NESTED_BUILT_SHARE, NORMALISER_ATTAINED, NORMALISER_INIT_ATTAINED,
                          NORMALISER_INIT_ROWS, NORMALISER_NO_CANCELLATION, PROPAGATION_START, ROW_MEMORY,
                          UPDATE_INPUT_ALIGNMENT, ZERO_PRODUCTS,
                          Assumptions, Checked, GradientScale, Propagation, Stated, attained_change_uncancelled,
                          floor_attained, joint_rule)
from .checks import Passed
from .errors import ScaleTooComplex
from .exponents import ONE, Mono, Scale, exact_key, is_envelope, is_mono, mono_max, normal, ray_label, witness
from .graph import DENSE, Graph, Op
from .param_geometry import param_geometry
from .primitives import of
from .primitives.base import (ALL, ANY, FEATURES, KEYS, LOCAL, PARAM, SCALE, backward_cuts, couples_slots, default_start,
                              gets_gradient, pairwise_contractions, passes, sign_symmetric_draw, signed,
                              term_for, unknown_value)
from .uniform_value import ZERO_VALUE
from .solve import (BROADCAST_MEAN_PREFIX, COPY_COMMON_PREFIX, UNSETTLED_SHARES, BoxDiverges, DerivationError,
                    InvalidState, Unsettled, evaluate_resolved, evaluate_with_shares, forward_scales,
                    forward_premises, state, upstream_params)


class NoLimit(DerivationError):
    """A state's forward has no limit as a parameter still zero vanishes (`_vanishing`)."""


class DegenerateInit(DerivationError):
    """An exact degeneracy at init: some parameters never receive a nonzero gradient (an exact saddle), or a selection's
    ranking is identically zero or identical copies along the ranked dim, so every position ties (`Onset.tied`,
    `Onset.copied`)."""


COPY_RELEASE = Stated(
    "first contrast on copies",
    "Where a first move loses a centring shift certificate, a live gradient reaching a newly moving parameter "
    "only through that slot produces a nonconstant change within a statistic. The update acts on this contrast "
    "and the other changes do not cancel it; the single-use witness alone does not prove that.")

EARLY_DECAY = Stated(
    "decay motion before a live gradient",
    "Before the first live loss gradient, an undeclared decay is assumed absent. A declared nonzero decay "
    "actually moves the stored parameter: a gradient is supplied, lr and decay survive conversion and their "
    "action survives rounding, including rounding of the shrinkage factor to one.",
)

MOVED_VALUES = Stated(
    "generic accumulated parameter changes",
    "Where onset reads a moved parameter at known inputs, its accumulated change varies generically in at least "
    "one entry and does not exactly cancel its initial value. At a sole use it can vary with its inputs held "
    "fixed (no forced cancellation between their changes and its own). An entrywise draw keeps its axes of "
    "generic variation after motion (no update collapses their support); a constant start supplies no such axes. "
    "In an Einstein product against fixed, everywhere nonzero factors, the accumulated change is not confined "
    "to the contraction's kernel: at least one output entry varies with it.",
)

JOINT_MOTION = Stated(
    "joint support of moved paths",
    "On forward, backward and finite-change paths reading a moved value, factors have overlapping support "
    "and the surviving terms do not exactly cancel one another, including across uses, operands and steps. "
    "In particular an action first leaving zero on mixed inputs has finite entries and at least one nonzero "
    "entry. Positive outputs alone say nothing about cancellation of their changes.",
)

PERSISTENT_SUPPORT = Stated(
    "persistent support of a moved value",
    "A value already live at known inputs stays live when it moves and its operands cease to be known. On each backward "
    "and finite-change path reading it, its support still overlaps the other factors and their contributions "
    "do not exactly cancel. The earlier variation certificate alone gives neither guarantee.",
)

DRAW_ON_MOTION = Stated(
    "conditional draw support on moved inputs",
    "At a drawn parameter acting on moved operands, the current parameter retains generic variation conditional "
    "on those operands: its action does not confine them to its kernel or cancel them by an additive tie. "
    "The initial draw alone does not ensure this after training.",
)

TRANSIENT_PROPAGATION = Stated(
    "steady-state transient propagation",
    "Transient orders approximate each nonzero gradient path's propagation share by its steady-state share; "
    "structural zeros are conditional on the stated support laws. A tensor still zero at a step keeps the finite "
    "upper bound the steady forward reads it at (exponents have no zero); a nonzero one reads each parameter still zero as its limit to "
    "zero. A nonzero transient order is meant as an upper bound (the steady share is the alignment training builds, "
    "which a step may not have reached, e.g. a step-1 key-query change), not derived as one; the rules read only "
    "the fixed point.",
)

TRAINED_ALIGNMENT = Stated(
    "attainment step undetermined",
    "onset reads every step's gradients and changes from step 2 at the training scale (`Assumptions.gradient_scale`): "
    "the alignment training builds (a sum aligned once trained, e.g. a scan's or a depth read's value sums) as built "
    "by the first update. The orders listed (`Orders.trained_alignment`) differ at the recurrence's fixed point from "
    "the same recurrence at the init-scale coherence throughout (`Orders.lower`), so they rest on that alignment, and "
    "the step it is built by is not derived: it may grow with the width, so `Orders.fixed_point` is where the "
    "recurrence stabilises and those orders hold from it only if the alignment is built by then. Stated on a "
    "parameter whose update, or whose op's output change, is listed (`alignment_params`).",
)

REFUSED_RECURRENCE = Stated(
    "attainment unknown: recurrence refused",
    "onset's recurrence refuses a state (its rules raise issues there, `solve.InvalidState`, its forward has no "
    "limit as a parameter still zero vanishes, `NoLimit`, or it outgrows the scale cap, `ScaleTooComplex`), so no "
    "order of the parameter is derived attained at any step, the steady order included.",
)

@dataclass(frozen=True)
class LogarithmicOnset:
    deficit: float
    log_growth_factor: float
    log_width_coefficient: float


def linearized_log_growth_factor(left_learning_rate: float, right_learning_rate: float,
                                 left_cross_gradient: float, right_cross_gradient: float) -> float:
    """Return the log unstable eigenvalue of the constant two-factor GD Jacobian.

    The two signed cross-gradient derivatives must have equal signs.
    """
    x = _linearized_log_increment(left_learning_rate, right_learning_rate, left_cross_gradient, right_cross_gradient)
    log_growth = max(x, 0.0) + math.log1p(math.exp(-abs(x)))  # log(1 + e^x) without overflow
    if log_growth == 0:
        raise ValueError("linearised onset growth increment underflows: no representable growth")
    return log_growth


def linearized_logarithmic_onset(deficit: float, left_learning_rate: float, right_learning_rate: float,
                                 left_cross_gradient: float, right_cross_gradient: float) -> LogarithmicOnset:
    """Return the conditional log-width coefficient; the crossing intercept is undetermined."""
    if not math.isfinite(deficit) or deficit <= 0:
        raise ValueError("linearised onset requires a positive finite width deficit")
    log_growth = linearized_log_growth_factor(
        left_learning_rate, right_learning_rate, left_cross_gradient, right_cross_gradient)
    coefficient = deficit / log_growth
    if not math.isfinite(coefficient):
        raise ValueError("linearised onset log-width coefficient is not representable as a finite float")
    return LogarithmicOnset(deficit, log_growth, coefficient)


def _linearized_log_increment(left_learning_rate: float, right_learning_rate: float,
                               left_cross_gradient: float, right_cross_gradient: float) -> float:
    rates = (left_learning_rate, right_learning_rate)
    derivatives = (left_cross_gradient, right_cross_gradient)
    if not all(math.isfinite(value) and value > 0 for value in rates):
        raise ValueError("linearised onset requires two positive finite learning rates")
    if not all(math.isfinite(value) and value != 0 for value in derivatives):
        raise ValueError("linearised onset requires two finite nonzero cross-gradient derivatives")
    if math.copysign(1.0, derivatives[0]) != math.copysign(1.0, derivatives[1]):
        raise ValueError("linearised onset requires aligned cross-gradient derivatives with equal signs")
    return 0.5 * math.fsum(math.log(value) for value in (*rates, *map(abs, derivatives)))


def _stream_ops(graph: Graph) -> dict[str, list[Op]]:
    """The ops updating each stream (by the stream-start tensor's name)."""
    from .roles import stream_chains
    return {t.name: ops for t, ops in stream_chains(graph).items()}


_T = TypeVar("_T")


def forward_sweep(graph: Graph, rule, start: Callable[[str], _T], combine, *, height=1) -> dict[str, _T]:
    """Iterate ``rule`` to the stream fixed point (at most ``height`` changes per stream). A typical
    layer also reads earlier blocks' residual outputs: ``combine`` joins their facts with the start's."""
    residuals = _stream_ops(graph)
    flags = {t.name: start(t.name) for t in graph.tensors.values() if t.producer is None}
    previous = {}
    for _ in range(len(graph.ops) * height + 2):
        for op in graph.ops:
            value = rule(op, flags)
            if op.stream_role == "start" and previous:
                stream_ops = residuals.get(op.output.name, ())
                value = combine(value, previous, op, stream_ops)
            flags[op.output.name] = value
        if flags == previous:
            return flags
        previous = dict(flags)
    raise RuntimeError("onset: stream fixed point not reached")


def gradient_tracked(graph: Graph) -> dict[str, bool]:
    """Whether autograd forms each tensor's gradient: a trainable parameter reaches it along inputs its ops send a
    gradient to (`Primitive.backward_zero`), so that parameter's gradient reads it."""
    def tracked(op, flags):
        cuts, param_zero = backward_cuts(op)
        return (any(flags[t.name] and not cut for t, cut in zip(op.inputs, cuts))
                or (gets_gradient(op, param_zero) and op.param.trainable))
    return forward_sweep(graph, tracked, lambda name: False,
                         lambda x, previous, start, ops: x or any(previous[r.output.name] for r in ops))


def _zeros(graph: Graph, pzero: dict[str, bool]) -> dict[str, bool]:
    """Tensor zero flags with these parameter zero flags."""
    return _zero_flags(_values(graph, pzero))


def _zero_flags(values: dict) -> dict[str, bool]:
    return {t: v is not None and v.zero for t, v in values.items()}


_UNDECIDED: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("undecided", default=None)
POS, NONNEG, NONZERO, SOME, FINITE = "pos", "nonneg", "nonzero", "some", "finite"     # `_signs`' properties
# Depends on a parameter of unknown value; varies in some entry with it; the current op's moved parameter leaf.
DEP, GEN, MOVED = "dep", "gen", "moved"


@dataclass(frozen=True)
class _Unevaluated:
    """`_values`: an output at known inputs the engine does not evaluate, with its certified signs."""
    signs: frozenset[str]
    moved: bool = False     # depends on a conditional variation reading, not an unrestricted draw


@structural.dependent
def _copy_state(graph: Graph, zero=frozenset(), shared=frozenset()):
    """Shift representatives and slice support. With no init equalities assumed the facts hold at every step.
    A stream keeps only guarantees common to the initial value and all returning writes."""
    from .defn import copy
    from .index_maps import centred_copies

    terms = {op: term_for(of(op), op) for op in graph.ops}
    shifts = {op: t.centres for op, t in terms.items() if t is not None and t.centres is not None}
    reductions = copy.routes(terms)
    if not shifts and not reductions:
        return {}, frozenset()

    def uniform(op):
        return op.param is not None and (op.param.name in zero or
                                         op.param.name in shared and not op.value_mapped)

    def rule(op, copies):
        ins = [copies[t.name] for t in op.inputs]
        zeros = [s.zero for s in ins]
        if (shift := shifts.get(op)) is not None and core.available() and copy.covered(shift.axes, ins[shift.i].exact):
            zeros[shift.i] = True
        # A structural zero is constant everywhere, including when added back to a live operand.
        pz = op.param.name in zero if op.param else None
        if terms[op] is not None and of(op).forward_zero(op, zeros, pz):
            return copy.Slots(frozenset(copy.slots(op.output, terms[op].out.labels).values()), zero=True)
        return copy.constant_slots(op, terms[op], ins, uniform(op))

    def common(x, prev, start, ops):
        return x.common(prev[start.output.name], *(prev[r.output.name] for r in ops))

    # Each stream slot may lose exactness and acquire the packed and split warnings.
    height = max(len(t.dims) + len(t.placement or t.physical_layout or ()) for t in graph.tensors.values())
    copies = forward_sweep(graph, rule, lambda name: copy.Slots(), common, height=1 + 3 * height)
    if reductions:
        copy.guard_reductions(graph, reductions, copies, zero, shared)
    centred = centred_copies(shifts, copies)
    # Use slice support on all ingredients, not just the value: e.g. zero times
    # a varying weight is zero but need not have a feature-constant tangent.
    tangents = set()
    for op, d in terms.items():
        if op.output.dims and d is not None and of(op).elementwise(op):
            ins = [copies[t.name] for t in op.inputs]
            same = copy.constant_slots(op, d, ins, uniform(op))
            if copy.covered(range(len(op.output.dims)), same.exact):
                tangents.add(op)
    return centred, frozenset(tangents)


@structural.dependent
def _uniform_starts(graph):
    """Known uniform starts, excluding zero (tracked separately) and unverified parameter maps."""
    return frozenset(op.param.name for op in graph.ops if op.param is not None
                     and not op.param.zero_init and copy_sets.shared(op))


def _centred(graph):
    return _copy_state(graph)[0]


def _at_state(graph, pzero, moved=frozenset()):
    zero = frozenset(p for p, z in pzero.items() if z)
    return _copy_state(graph, zero, _uniform_starts(graph) - moved)


def _at_inputs(op, values, centred, zero):
    """Use the same representative for values, epsilon floors and derivatives (also after a step)."""
    result = [values[t.name] for t in op.inputs]
    if op in centred:
        result[centred[op]] = zero
    return result


class _History(Enum):
    """What remains of an earlier known-input reading, never its initial sign."""
    ZERO = auto()
    LIVE = auto()
    MOVING = auto()
    UNKNOWN = auto()     # operands ceased to be known before the parameter moved


# Already live, but its operands are no longer known. No forward sign; later uses need PERSISTENT_SUPPORT.
_LOST = _Unevaluated(frozenset(), True)


@structural.scope()
def _values(graph: Graph, initial: dict[str, bool], moved: Collection[str] = (), step: int = 0,
            stated: set[Stated] | None = None, carried: dict[str, _History] | None = None, centred=None) -> dict:
    """By tensor name, its one value at every entry where known (`Primitive.forward_value`; a stream's only if zero).
    The parameter at this step is its init (``initial`` zero flags) plus all changes through the step (``moved``).
    A constant the engine does not evaluate reads as unknown (not identically zero) only where its term certifies it
    nonzero from the known values (`_signs`); elsewhere it refuses: it may be an exact zero read as nonzero.
    Inside `onset` refusals are collected and raised after its degeneracies; elsewhere a degeneracy at init found by
    `onset` is the more specific reason, if any."""
    if centred is None:
        centred = _at_state(graph, {p: z and p not in moved for p, z in initial.items()}, frozenset(moved))[0]

    def rule(op, values):
        changed = op.param is not None and op.param.name in moved
        initial_zero = initial[op.param.name] if op.param else None
        pz = initial_zero and not changed
        known = [values[t.name] for t in op.inputs]
        if op in centred and known[centred[op]] is None:
            known[centred[op]] = ZERO_VALUE
        value = of(op).forward_value(op, [None if isinstance(v, _Unevaluated) else v for v in known], pz)
        if changed and stated is not None and value is not None:
            # A zero output need not cut the backward read of the moved parameter.
            stated.update((MOVED_VALUES, JOINT_MOTION))
        if value is not None or not known:
            return value
        action = _uses_motion(known)
        mixed = None in known or _LOST in known or _draws(op)
        if mixed and stated is not None and carried is not None and op.output.name in carried:
            # First motion may coincide with losing the input certificate.
            previous = carried[op.output.name]
            if previous in (_History.ZERO, _History.UNKNOWN):
                # Neither a known sign nor persistence. The entire mixed path is only a candidate.
                if changed:
                    stated.add(JOINT_MOTION)
            elif changed or previous is _History.MOVING:
                stated.update((PERSISTENT_SUPPORT, JOINT_MOTION))
                return _LOST
        if mixed and not action:
            # Even without a uniform operand, a moved constant can meet itself on another path.
            if changed and stated is not None and core.available() and (initial_zero or unknown_value(op) is None):
                stated.add(JOINT_MOTION)
            return None
        if not mixed and changed:
            if stated is None:      # changed_alone only needs proven zeros; unknown means it may change
                return None
            stated.update((MOVED_VALUES, JOINT_MOTION))
        law = "joint support at mixed inputs" if mixed else "noncancelling variation at known inputs"
        if not mixed and op not in centred and _generic(graph, op, initial_zero):
            if not action:
                return None
            if not op.param.tied and stated is not None:
                stated.add(DRAW_ON_MOTION)
                return _Unevaluated(frozenset({SOME, DEP}), True)
            law = "conditional support of a repeated draw on moved operands"
            mixed = True
        param = _param_signs(op, pz, changed)
        if not mixed and SOME in (signs := _op_signs(op, known, param)):
            return _Unevaluated(signs, action or changed)
        what = f"{op.kind} of {', '.join(t.name for t in op.inputs)}" + (
            f" and {op.param.name}, of unknown value" if DEP in param else "")
        if _collected(error := _unevaluated(op.output.name, what, step, law), graph, initial):
            return None if mixed else _Unevaluated(frozenset({SOME}))
        raise error

    def combine(x, previous, start, ops):
        residuals = [previous[r.output.name] for r in ops]
        if x is None or None in residuals or x is _LOST or _LOST in residuals:
            if not _uses_motion([x, *residuals]):
                return None
            reason = "a stream mixing a moved value with unknown data"
        elif all(r == ZERO_VALUE for r in residuals):
            return x if x == ZERO_VALUE or isinstance(x, _Unevaluated) else _Unevaluated(_leaf(x))
        else:
            reason = "a stream of known residual outputs"
        error = _unevaluated(start.output.name, reason, step, "noncancellation across stream writes")
        if _collected(error, graph, initial):
            return _Unevaluated(frozenset({SOME}))
        raise error
    values = forward_sweep(graph, rule, lambda name: None, combine)
    if carried is not None:
        for op in graph.ops:
            name = op.output.name
            v = values[name]
            if isinstance(v, _Unevaluated):
                carried[name] = _History.MOVING if v.moved or carried.get(name) is _History.MOVING else _History.LIVE
            elif v is ZERO_VALUE and op.param is not None and all(values[t.name] is not None for t in op.inputs):
                carried[name] = _History.ZERO
            elif name in carried:
                carried[name] = _History.UNKNOWN
    return {name: None if isinstance(v, _Unevaluated) else v for name, v in values.items()}


def _uses_motion(values) -> bool:
    """A moved action need not stay nonzero when combined with unknown data, even if it varies itself."""
    return any(isinstance(v, _Unevaluated) and v.moved for v in values)


@structural.dependent
def _coupled_outputs(graph: Graph) -> set:
    """Reverse reach of slot reductions, including the stream feedback edges of Graph.downstream_tensors."""
    # Each stream update feeds its own predecessor; the transitive closure reaches the whole stream.
    updates = {}
    for op in graph.ops:
        if op.stream_role == "update":
            updates.setdefault(op.inputs[op.stream_input], []).append(op.output)
    todo = [op.output for op in graph.ops if couples_slots(op)]
    seen = set()
    while todo:
        t = todo.pop()
        if t not in seen:
            seen.add(t)
            if t.producer is not None:
                todo.extend(t.producer.inputs)
            todo.extend(updates.get(t, ()))
    return seen


def _generic(graph: Graph, op: Op, pz: bool | None) -> bool:
    """Whether a parameter op's output at known inputs is generic: its parameter an entrywise independent draw
    (`sign_symmetric_draw`, preserved under `MOVED_VALUES`; an update alone may be copied along an axis) varying
    along every output axis (`copy_flow` at copied inputs), and no op after it reduces over batch or positions
    (`couples_slots`), along which it is one value too: a centring along an axis it is one value along cancels."""
    copied = [frozenset(range(len(t.dims))) for t in op.inputs]
    return (op.param is not None and not pz and sign_symmetric_draw(op) and not of(op).copy_flow(op, copied, False)
            and op.output not in _coupled_outputs(graph))


def _op_signs(op: Op, known: list, param: frozenset[str]) -> frozenset[str]:
    """The signs every entry of ``op``'s output certainly has, from its term at the inputs' known values."""
    defn = term_for(of(op), op)
    factor = op.attrs.get("base_factor", 1.0)          # the multiplier: its base value times a positive power
    leaves = {"param": param, "factor": _closed({POS} if factor > 0 else {NONZERO} if factor else set()),
              "divisor": _closed({NONZERO} if of(op).divisor_nonzero(op, [_zero(v) for v in known]) else set())}
    if defn is None:
        return frozenset()
    inputs = [_leaf(v) for v in known]
    relative = MOVED in param and not op.param.tied and any(DEP in a for a in inputs)
    if relative:      # Test variation in this parameter alone (MOVED_VALUES), not independence of the result.
        inputs = [a - {DEP, GEN} for a in inputs]
    signs = _signs(defn.out, inputs, leaves)
    return (signs - {MOVED}) | {DEP} if MOVED in param else signs


def _zero(value) -> bool:
    """Whether a known value (`Uniform`) or an unevaluated one is identically zero."""
    return not isinstance(value, _Unevaluated) and value.zero


def _leaf(value) -> frozenset[str]:
    """The certified signs of a known value (`Uniform`, exact and executed) or an unevaluated one."""
    if isinstance(value, _Unevaluated):
        return value.signs
    points = [x for x, _ in value.points()]
    return _closed({FINITE} | ({NONNEG} if all(x >= 0 for x in points) else set())
                   | ({NONZERO} if all(x != 0 for x in points) else set()))


def _param_signs(op: Op, pz: bool | None, changed: bool) -> frozenset[str]:
    """Only before first motion can the init certify a sign. Translation preserves variation (`MOVED_VALUES`)."""
    from .defn import term
    if op.param is None:
        return frozenset()
    if pz:
        return frozenset({NONNEG, FINITE})
    if changed:
        return _closed({FINITE, GEN, MOVED})
    if sign_symmetric_draw(op):
        return _closed({FINITE, GEN})
    if unknown_value(op) is not None:
        return _closed({FINITE, DEP})
    c = op.param.init_constant
    if c is None:
        return _closed({POS, FINITE}) if default_start(op) is not term.Start.DRAW else frozenset({FINITE})
    return _closed({FINITE} | ({POS} if c > 0 else {NONZERO} if c != 0 else {NONNEG}))


def _closed(signs: set[str]) -> frozenset[str]:
    signs = set(signs)
    if NONNEG in signs and NONZERO in signs:
        signs.add(POS)
    if POS in signs:
        signs |= {NONNEG, NONZERO}
    if NONZERO in signs or GEN in signs:
        signs.add(SOME)
    if GEN in signs:
        signs.add(DEP)
    return frozenset(signs)


def _signs(t, inputs: list[frozenset[str]], leaves: dict[str, frozenset[str]], memo: dict | None = None
           ) -> frozenset[str]:
    """The signs every entry of term ``t`` certainly has: an exact-arithmetic rule per node (none for an unlisted one),
    so an output certified `SOME` is not identically zero. ``leaves``: the parameter's and the multiplier's; ``memo``:
    by node, its signs (a term shares subterms)."""
    memo = {} if memo is None else memo
    if id(t) not in memo:
        memo[id(t)] = _node_signs(t, inputs, leaves, memo)
    return memo[id(t)]


def _node_signs(t, inputs: list[frozenset[str]], leaves: dict[str, frozenset[str]], memo: dict) -> frozenset[str]:
    from .defn import term
    if isinstance(t, term.Input):
        return inputs[t.index]
    if isinstance(t, term.Param):
        return leaves["param"]
    if isinstance(t, term.Fac):
        return leaves["factor"]
    if isinstance(t, term.Draw):
        mean, second = t.law.moments(_BASE_STEP)
        return _closed({FINITE, POS}) if second == mean ** 2 and mean > 0 else frozenset()    # no variance: its mean
    if isinstance(t, term.Const):
        try:
            v = t.resolve(_BASE_STEP)
        except _BeyondBase:      # it reads more of a step than the base gives: no sign
            return frozenset()
        return _number_signs(v)
    if isinstance(t, term.Stop):
        return _signs(t.arg, inputs, leaves, memo)
    if isinstance(t, term.Move) and len(t.args) == 1:
        return _moved_signs(t.ix, _signs(t.args[0], inputs, leaves, memo))
    args = [_signs(a, inputs, leaves, memo) for a in t.operands]
    return _closed(_arith(t, args, leaves) | _varying(t, args))


def _varying(t, args: list[frozenset[str]]) -> set[str]:
    """`DEP` where an operand depends on an unknown parameter; `GEN` where the one that does varies with it and the
    others, constants, keep that: added to, or multiplying by a nonzero constant, or exp / square of it.
    A contraction of a moved parameter needs the action premise in `MOVED_VALUES`."""
    from .defn import term
    deps = [DEP in a for a in args]
    if not any(deps):
        return set()
    one = deps.count(True) == 1 and GEN in args[deps.index(True)]
    fn = t.fn if isinstance(t, term.Co) else None
    action = isinstance(t, term.Ein) and any(MOVED in a for a in args)
    varies = (fn in ("add", "sub") and one
              or (fn == "mul" or action) and one and all(NONZERO in a for a, d in zip(args, deps) if not d)
              or fn == "div" and one and deps[0] and NONZERO in args[1]
              or fn in ("exp", "sq") and one)
    return {DEP} | ({GEN} if varies else set())


def _arith(t, args: list[frozenset[str]], leaves: dict[str, frozenset[str]]) -> frozenset[str]:
    """The exact signs of an arithmetic node from its operands'."""
    from .activations import ACTIVATIONS
    from .defn import term
    every = (lambda *names: {n for n in names if all(n in a for a in args)})
    if isinstance(t, term.Red) and t.how in ("sum", "mean") or isinstance(t, term.Fold):
        return _closed(every(POS, NONNEG, FINITE))
    if isinstance(t, term.Red) and t.how == "max":
        return _closed(every(POS, NONNEG, FINITE))
    if not isinstance(t, term.Co):
        return frozenset()
    fn = t.fn
    if fn == "mul":
        return _closed(every(POS, NONNEG, NONZERO, FINITE))
    if fn == "add":
        positive = NONNEG in every(NONNEG) and any(POS in a for a in args)      # nonnegative terms, one positive
        return _closed(every(NONNEG, FINITE) | ({POS} if positive else set()))
    if fn == "sub":
        return _closed(every(FINITE))
    if fn == "div":
        n, d = args
        # n / sum(n): sums to one where the op's divisors are proven nonzero (`Primitive.divisor_nonzero`)
        normalised = isinstance(t.args[1], term.Red) and t.args[1].how == "sum" and t.args[1].arg is t.args[0]
        signs = (every(POS, NONNEG, NONZERO) | ({FINITE} if FINITE in n and NONZERO in d else set())
                 | ({SOME, NONNEG} if normalised and NONNEG in n and NONZERO in leaves["divisor"] else set()))
        return _closed(signs)
    if fn == "where":
        return _closed(set.intersection(*map(set, args[1:])) - {SOME, GEN})
    if fn == "exp":
        return _closed({NONNEG} | ({POS, FINITE} if FINITE in args[0] else set()))
    if fn in ("sq", "abs"):
        return _closed({NONNEG} | ({POS} if NONZERO in args[0] else set()) | (args[0] & {FINITE}))
    if fn == "rsqrt":
        return _closed({POS, FINITE} if POS in args[0] and FINITE in args[0] else set())
    a = ACTIVATIONS.get(fn.partition("@")[0])
    if a is not None and a.strictly_positive and FINITE in args[0]:
        return _closed({POS})                               # its finite outputs are positive
    return frozenset()


def _number_signs(v) -> frozenset[str]:
    """A number's signs (none for a non-finite or non-numeric one)."""
    if isinstance(v, bool) or not isinstance(v, (int, float, Fraction)) or not math.isfinite(v):
        return frozenset()
    return _closed({FINITE} | ({NONNEG} if v >= 0 else set()) | ({NONZERO} if v != 0 else set()))


def _moved_signs(ix, signs: frozenset[str]) -> frozenset[str]:
    """A one-operand move's signs: every entry is one of the operand's (a relayout, a broadcast, a selection) or, past a
    window's bounds, its fill; a selection may miss every nonzero entry, so `SOME` holds only where no entry is dropped
    (a relayout, a broadcast, a whole-axis shift, dense windows at stride 1)."""
    from .defn import term
    if isinstance(ix, (term.Bc, term.Drop, term.Radix, term.Cat)) or isinstance(ix, term.Mod) and ix.extent is None:
        return signs
    if not isinstance(ix, term.Aff):
        return _closed(set(signs) - {SOME, GEN})
    frames = ix.frames()
    if ix.mode == "zeros" and any(not (type(v) is int and v <= 0) for frame in frames for v in frame[:2]):
        signs = signs & (_number_signs(ix.fill) | {SOME, GEN, DEP})         # it may read its fill past the bounds
    if all(type(lo) is int and type(hi) is int and lo >= 0 and hi >= 0 and stride == 1 and 1 in (dilation, kernel)
           for lo, hi, stride, dilation, kernel in frames):                 # dense padded windows: every entry kept
        return _closed(signs)
    return _closed(set(signs) - {SOME, GEN})


class _BeyondBase(AttributeError):
    """A term read a step quantity (ratios, sizes) the base step does not give."""


class _BaseStep:
    """A training step at the base: its multipliers and numeric constants as declared (a draw's, a constant's context)."""
    training = True

    @staticmethod
    def factor(op):
        return op.attrs.get("base_factor", 1.0)

    @staticmethod
    def numeric(op, attribute):
        return op.attrs[attribute]

    def __getattr__(self, name):
        raise _BeyondBase(name)


_BASE_STEP = _BaseStep()


def _draws(op: Op) -> bool:
    """Whether the op draws a fresh sample of positive variance at a training step at the base (p = 0 dropout does not)."""
    from .defn import term
    defn = term_for(of(op), op)
    return defn is not None and any(isinstance(n, term.Draw) and (moments := n.law.moments(_BASE_STEP))[1] >
                                    moments[0] ** 2 for n in term.walk(defn.out))


def _collected(error: DerivationError, graph: Graph, pzero: dict[str, bool]) -> bool:
    """Whether `onset` collects ``error`` to raise after its degeneracies; else those found at ``pzero`` are raised
    first, the more specific reason."""
    if (undecided := _UNDECIDED.get()) is not None:
        undecided.append(str(error))
        return True
    token = _UNDECIDED.set(deferred := [])
    try:
        with rule_memo.discarding(lambda: deferred):
            _onset(graph, [p for p, z in pzero.items() if z], (), True)
    finally:
        _UNDECIDED.reset(token)
    return False


def _unevaluated(name: str, what: str, step: int, law: str) -> DerivationError:
    if step:
        return DerivationError(f"{name}: whether it is zero after step {step} is not derived ({what}); need {law}")
    return DerivationError(f"{name}: computed from constants at init ({what}) that the engine does not evaluate, so "
                           f"whether it is zero at init is not derived; need {law}")


def _zero_sources(graph: Graph, zero: frozenset[str]) -> dict[str, frozenset[str]]:
    """By tensor name, the ``zero`` parameters it is computed from (through a stream's earlier blocks too)."""
    def rule(op, sources):
        own = {op.param.name} & zero if op.param else set()
        return frozenset().union(own, *(sources[t.name] for t in op.inputs))
    return forward_sweep(graph, rule, lambda name: frozenset(),
                         lambda x, previous, start, ops: x.union(*(previous[r.output.name] for r in ops)))


CopyState = tuple[dict[str, bool], dict[str, frozenset[int]]]


class CopyRecurrence(NamedTuple):
    """Whole-tensor zero and copy facts: a finite prefix followed by a repeating cycle, not executed block counts."""
    states: tuple[CopyState, ...]
    cycle: int

    def at(self, index: int) -> CopyState:
        if index >= self.cycle:
            index = self.cycle + (index - self.cycle) % (len(self.states) - self.cycle)
        return self.states[index]


def _blocks(graph: Graph, pzero: dict[str, bool], every_step: bool = False) -> CopyRecurrence:
    """Iterate the streams' zero flags and identical-slice axes until their starts recur.

    Each block reads the previous block's updates. With every_step, only parameter-free ops keep copies.
    """
    centred = _centred(graph) if every_step else _at_state(graph, pzero)[0]
    last = {name: ops[-1].output.name for name, ops in _stream_ops(graph).items()}
    inputs = [t.name for t in graph.tensors.values() if t.producer is None]
    starts: dict[str, tuple[bool, frozenset[int]]] = {}
    seen, blocks = [], []
    while starts not in seen:
        seen.append(starts)
        zero, copies = dict.fromkeys(inputs, False), dict.fromkeys(inputs, frozenset())
        for op in graph.ops:
            out = op.output.name
            if out in starts:
                zero[out], copies[out] = starts[out]
            else:
                zero[out] = of(op).forward_zero(op, _at_inputs(op, zero, centred, True),
                                                pzero[op.param.name] if op.param else None)
                copies[out] = (frozenset(range(len(op.output.dims))) if zero[out] else
                               of(op).copy_flow(op, [copies[t.name] for t in op.inputs],
                                                op.param is None if every_step else
                                                copy_sets.shared(op, op.param is not None and pzero[op.param.name])))
        blocks.append((zero, copies))
        starts = {name: (zero[written], copies[written]) for name, written in last.items()}
    return CopyRecurrence(tuple(blocks), seen.index(starts))


def _init_blocks(graph: Graph, pzero: dict[str, bool]) -> tuple[dict[str, bool], dict[str, frozenset[int]]]:
    """Whether each tensor is identically zero at init at *some* depth, and the axes along which its slices are
    identical at some depth (`_blocks`). Any one depth's tie refuses."""
    blocks = _blocks(graph, pzero).states
    return ({t: any(zero[t] for zero, _ in blocks) for t in blocks[0][0]},
            {t: frozenset().union(*(copies[t] for _, copies in blocks)) for t in blocks[0][1]})


def copies_at_init(graph: Graph, zero: frozenset[str]) -> CopyRecurrence:
    """Init copies in the finite prefix and cycle of the depth recurrence."""
    from . import rule_memo
    return rule_memo.once(("init copies", graph, zero), graph,
                          lambda: _blocks(graph, {p: p in zero for p in graph.params}))


def invariant_params(graph: Graph, copies: dict[str, frozenset[int]] | None = None,
                     zero: Iterable[str] = (), finite: bool = False, every: bool = False,
                     exact: bool = False) -> frozenset[str]:
    """Parameters whose gradient is identically zero (in exact arithmetic: `assumptions.LOSS_INVARIANT_PARAMETER`): a
    reverse sweep of the ops' invariances (`Primitive.operand_invariances`), a parameter being invariant if every use
    is (`ANY`) or the signed total at its storage vanishes. ``copies``: the axes (positions) along which each tensor's slices are identical (one block's, `_blocks`), at which
    some invariances hold only; default none, the invariances of every block at every step (e.g. a position-constant bias on
    a softmax's keys). ``zero``: as `onset`'s, for `eps_dominated`. ``finite``: only those the loss ignores at
    every sign-keeping value, exactly (none of their uses only locally invariant, `LOCAL`, nor through a premised one,
    `Primitive.unpremised`); ``every``: those it ignores at every value (no positive rescaling either, `signed`).
    ``exact``: as `invariances`'."""
    return frozenset(invariant_reliance(graph, copies, zero, finite, every, exact))


def invariant_reliance(graph: Graph, copies: dict[str, frozenset[int]] | None = None, zero: Iterable[str] = (),
                       finite: bool = False, every: bool = False,
                       exact: bool = False) -> dict[str, tuple[Stated, ...]]:
    """`invariant_params` with the assumptions each one's invariance rests on (the ops' `Rescaling.stated`, e.g. a
    floored norm's `NORM_EPS_NEGLIGIBLE` for a gain before it)."""
    found = invariances(graph, copies, eps_dominated(graph, zero), finite, every, exact)
    return {p: tuple(found.reliance[p]) for p, flag in found.null.items() if flag}


def eps_dominated(graph: Graph, zero: Iterable[str] = ()) -> tuple[str, ...]:
    """The outputs of the ops whose input is zero at init (`zero_params`), so that a normaliser's eps sets them
    (`Primitive.eps_dominated`)."""
    zero = frozenset(zero)

    def compute():
        params = dict.fromkeys(graph.params, False) | dict.fromkeys(zero_params(graph, zero), True)
        z = _zeros(graph, params)
        centred = _at_state(graph, params)[0]
        return tuple(op.output.name for op in graph.ops if of(op).eps_dominated(op, _at_inputs(op, z, centred, True)))
    return rule_memo.once(("eps dominated", graph, zero), graph, compute)


class Invariances(NamedTuple):
    """`invariances`' result."""
    kinds: dict[str, frozenset]                 # per tensor, its invariance kinds
    null: dict[str, bool]                       # per parameter, whether the loss ignores its complete gradient
    null_uses: frozenset[str]                   # the outputs of the parameter uses structurally zero on their own
    reliance: dict[str, dict[Stated, None]]     # per parameter, the assumptions its invariance rests on
    relies: dict[str, dict[Stated, None]]       # per tensor, the assumptions its kinds rest on


def invariances(graph: Graph, copies: dict[str, frozenset[int]] | None = None,
                dominated: Collection[str] = (), finite: bool = False, every: bool = False,
                exact: bool = False, *, tangents=None) -> Invariances:
    """The reverse sweep of `invariant_params` (`Primitive.operand_invariances`); a parameter's reliance is what is
    stated on the slots whose invariance an op derived. ``copies`` maps tensor names to the axes they are copied along
    (default none); at a dominated floor only unpremised invariances survive (centring still cancels shifts).
    ``finite``, ``every``: as `invariant_params`'. ``exact``: without the
    rescaling kinds an op derives on a slot its `Rescaling.stated` covers (a floored norm's `SCALE`), so nothing rests
    on a statement but the loss's own. Once per arguments within a `rule_memo` scope (its readers only read it)."""
    copies = copies or {}
    key = ("invariances", graph, frozenset(copies.items()), frozenset(dominated), finite, every, exact, tangents)
    # permanent inquiries (no ``tangents``) assume no uniform starts
    return rule_memo.once(key, graph, lambda: _invariances(graph, copies, dominated, finite, every, exact,
                                                           _copy_state(graph)[1] if tangents is None else tangents))


def _invariances(graph: Graph, copies: dict[str, frozenset[int]], dominated: Collection[str], finite: bool,
                 every: bool, exact: bool, tangents) -> Invariances:
    from .defn.signed_reads import cancelled
    independent, ignored_uses, shared = cancelled(graph)
    uses: dict[str, list[frozenset]] = {t.name: [] for t in graph.tensors.values()}
    relies: dict[str, dict[Stated, None]] = {t.name: {} for t in graph.tensors.values()}
    for t in feedback_outputs(graph):
        uses[t.name].append(frozenset())  # no invariance assumed for the next layer's state read
    for t in graph.loss_inputs:
        seed = loss_invariance(t)
        uses[t.name].append(seed)
        if seed:
            relies[t.name][CROSS_ENTROPY_SHIFT] = None
    kinds_of: dict[str, frozenset] = {}
    null: dict[str, bool] = {}
    null_uses: set[str] = set()
    reliance: dict[str, dict[Stated, None]] = {}
    for op in reversed(graph.ops):
        out = ALL if op.output in independent else _joined(uses[op.output.name])
        kinds_of[op.output.name] = out
        operands, own = (
            [of(op).operand_invariances(op, o, [copies.get(t.name, frozenset()) for t in op.inputs])
             for o in (out, frozenset())])
        # A shared scalar jet maps a feature-constant tangent on a copied row to a
        # feature-constant tangent. Keep the local contrast VJP; only the shift passes.
        if FEATURES in out and op in tangents:
            operands = [k | {FEATURES} if i < len(op.inputs) else k for i, k in enumerate(operands)]
        if finite or every or op.output.name in dominated:
            operands, own = of(op).unpremised(op, out, operands), of(op).unpremised(op, frozenset(), own)
        if every:
            operands, own = signed(operands), signed(own)
        stated = of(op).rescaling(op).stated
        slots = [*range(len(op.inputs)), *([PARAM] if op.param is not None else [])]
        if exact or op.output.name in dominated:
            operands = [kinds - ((kinds - passes(out)) & {SCALE, ANY}) if stated.get(slot) else kinds
                        for slot, kinds in zip(slots, operands)]
        # a slot inherits the output's reliance where the output's invariance changed what the op derived for it, and
        # the rescaling's premises where it derived a rescaling kind (a norm's centring is exact at any eps)
        reads = [{**(relies[op.output.name] if kinds != base else {}),
                  **dict.fromkeys(stated.get(slot, ()) if (kinds - passes(out)) & {SCALE, ANY} else ())}
                 for slot, kinds, base in zip(slots, operands, own)]
        for t, kinds, read in zip(op.inputs, operands, reads):
            uses[t.name].append(kinds)
            relies[t.name] |= read
        if op.param is not None:
            invariant = op in ignored_uses or (ANY in operands[len(op.inputs)] and not (
                (finite or every) and LOCAL in operands[len(op.inputs)]))
            null[op.param.name] = null.get(op.param.name, True) and invariant
            reliance.setdefault(op.param.name, {}).update(reads[-1])
            if invariant:
                null_uses.add(op.output.name)
    null.update(dict.fromkeys(shared, True))
    for name, kinds in uses.items():
        kinds_of.setdefault(name, ALL if graph.tensors[name] in independent else _joined(kinds))
    return Invariances(kinds_of, null, frozenset(null_uses), reliance, relies)


def loss_invariance(t) -> frozenset:
    """The shifts of loss input ``t`` its cross-entropy ignores (`CROSS_ENTROPY_SHIFT`): along the keys of a pairwise
    one, the same at every class of one with one feature dim."""
    return frozenset({KEYS} if pairwise_contractions(t) else {FEATURES} if len(t.dims) == 1 else ())


def loss_ignored(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """Tensors the loss is invariant to whatever their values (`invariances`: `ANY`; ``zero``: as `invariant_params`'):
    their gradient is identically zero, by a cancellation (`cancelled`)."""
    zero = tuple(sorted(zero))
    return rule_memo.once(("loss ignored", graph, zero), graph, lambda: frozenset(
        t for t, kinds in invariances(graph, dominated=eps_dominated(graph, zero)).kinds.items() if ANY in kinds))


def loss_scale_invariant(graph: Graph) -> frozenset[str]:
    """Tensors the loss is invariant to a positive rescaling of per position (`invariances`: `SCALE`, e.g. a norm's
    input, or `ANY`)."""
    return rule_memo.once(("loss scale invariant", graph), graph, lambda: frozenset(
        t for t, kinds in invariances(graph, dominated=eps_dominated(graph)).kinds.items() if kinds & {SCALE, ANY}))


def _pull_live(graph, operands, ignored=()):
    """Least loss reach under explicit reads and the executor's implicit state edges."""
    from .roles import feedback
    previous = feedback(graph)
    pending, reached = list(graph.loss_inputs), set()
    while pending:
        t = pending.pop()
        if t in reached or t.name in ignored:
            continue
        reached.add(t)
        if t in previous:
            pending.append(previous[t])
        if t.producer is not None:
            pending.extend(operands(t.producer))
    return reached


def loss_upstream(graph: Graph) -> frozenset[str]:
    """Tensors some forward path carries to the loss, including earlier block writes."""
    return rule_memo.once(("fold reach", graph), graph, lambda: frozenset(
        t.name for t in _pull_live(graph, lambda op: op.inputs)))


def feedback_outputs(graph):
    """State writes read through a reached start. Not independent loss seeds."""
    from .roles import feedback
    previous = feedback(graph)
    if not previous:
        return ()
    reached = loss_upstream(graph)
    return tuple(y for s, y in previous.items() if s.name in reached)


def loss_read(graph: Graph) -> frozenset[str]:
    """Parameters some forward path carries to the loss."""
    upstream = loss_upstream(graph)
    return frozenset(op.param.name for op in graph.ops if op.param is not None and op.output.name in upstream)


def gradient_free(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """Parameters, frozen or not, the loss reads (`loss_read`) whose gradient is identically zero at every block (every
    use passes a stop-gradient or a tensor the loss ignores, `loss_ignored`, or the loss is invariant to the parameter,
    `invariant_params`; not `block_null`'s). ``zero``: as `invariant_params`'."""
    zero = tuple(sorted(zero))

    def compute():
        null = invariances(graph, dominated=eps_dominated(graph, zero))
        reached, _ = _live_gradients(graph, dict.fromkeys(graph.tensors), dict.fromkeys(graph.params, False), null,
                                     loss_ignored(graph, zero))
        return loss_read(graph) - reached
    return rule_memo.once(("gradient free", graph, zero), graph, compute)


def gradient_cut(graph: Graph) -> frozenset[str]:
    """The `gradient_free` parameters whose every gradient path is cut by the graph's structure (a stop-gradient, a
    detached use), through no invariance: their gradient is zero in any arithmetic."""
    # (cut is a subset of gradient_free, so no `zero` argument is needed)
    reached, _ = _live_gradients(graph, dict.fromkeys(graph.tensors), dict.fromkeys(graph.params, False),
                                 centred={})
    return loss_read(graph) - reached


def gradient_cuts(graph: Graph) -> tuple[frozenset[str], dict[str, frozenset]]:
    """What zeroes a loss gradient beyond the ops' terms (the certificate's trusted `ign` and `cut`): the tensors the
    loss ignores (`loss_ignored`), and per op (by output name) the slots (input index, `PARAM`) whose gradient is zero
    at every reachable value: flat, detached, loss-invariant, or dead on a persistent shift representative.
    Unlike `gradient_cut`, these include exact-arithmetic cancellations."""
    null = invariances(graph, dominated=eps_dominated(graph)).null_uses
    centred = _centred(graph)

    def cut(op):
        values = [None] * len(op.inputs)
        if op in centred:
            values[centred[op]] = ZERO_VALUE
        flats, param_flat = of(op).flat_at(op, values, graph)
        if op in centred:
            # Certificate cuts are exact-arithmetic facts, unlike gradient_cut.
            dead, param_dead = of(op).backward_zero(op, [v is ZERO_VALUE for v in values], False if op.param else None)
            flats = [a or b for a, b in zip(flats, dead)]
            param_flat = param_flat or param_dead
        detached = bool(op.attrs.get("parameter_detached"))
        own = op.param is not None and (param_flat or detached or op.output.name in null)
        return frozenset([i for i, flat in enumerate(flats) if flat] + [PARAM] * own)
    return loss_ignored(graph), {op.output.name: cut(op) for op in graph.ops}


def gradient_reach(graph: Graph) -> tuple[frozenset[str], frozenset[str]]:
    """`gradient_free`'s reach once every zero-init parameter has grown (no ``zero`` set): the tensors whose loss
    gradient is not identically zero, neither cut by the graph's structure (`Primitive.backward_zero`) nor ignored by
    the loss (`loss_ignored`); and the parameter uses (by output name) among them passing one to their parameter
    (`gets_gradient`) through no parameter cut (`gradient_cuts`: flat, detached or one the loss is invariant to in
    it). The certificate's core decides both for an op with a term (`Cert.decideLives`, from `gradient_cuts`)."""
    def compute():
        ignored, cuts = gradient_cuts(graph)
        _, gzero = _live_gradients(graph, dict.fromkeys(graph.tensors), dict.fromkeys(graph.params, False),
                                   ignored=ignored)
        reached = frozenset(t for t, zero in gzero.items() if not zero)
        return reached, frozenset(op.output.name for op in graph.ops if op.output.name in reached
                                  and PARAM not in cuts[op.output.name] and gets_gradient(op, backward_cuts(op)[1]))
    return rule_memo.once(("gradient reach", graph), graph, compute)


def untrained(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """The trainable `gradient_free` parameters: the derivation does not step them (`solve.unstepped_graph`)."""
    return frozenset(p for p in gradient_free(graph, zero) if graph.params[p].trainable)


def _joined(kinds: list[frozenset]) -> frozenset:
    """A tensor's invariances from its uses': those of every use, `LOCAL` if any use's is only local (a meet with a
    local invariance holds of small changes only)."""
    if not kinds:
        return frozenset()
    every = frozenset.intersection(*kinds)
    return every | frozenset.union(*kinds) & {LOCAL} if every - {LOCAL} else every


def block_null(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """Parameters whose gradient is identically zero at init in some block of their stream (and not in every block) by
    copy symmetry: the block starts as identical copies (the first, from an expand; a later one, after a constant
    mixing's consensus), a normalising consumer ignores a weighted read's scalar, so the read and mixing gates are not
    seen by the loss (`invariant_params` at that block's copies). A block whose start the earlier writes made distinct
    reads them live. A cancellation (`cancelled`): in floats a rounding residue."""
    return cancelled(graph, zero) - invariant_params(graph, zero=zero)


def cancelled(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """Parameters whose gradient is zero by a cancellation, not a product with an exact zero: the loss's invariance,
    at every block's copies included (`_block_invariances`)."""
    return frozenset(p for found in _block_invariances(graph, zero) for p, null in found.null.items() if null)


def _block_invariances(graph: Graph, zero: Iterable[str]) -> list[Invariances]:
    """Per block of `_blocks` (the parameters `zero_params` zero), the loss's invariances at its copies (a zero tensor's
    own copies left out, its consumers' kept: an invariance at a zero is a zero product)."""
    zero = frozenset(zero)

    def compute():
        pzero = dict.fromkeys(graph.params, False) | dict.fromkeys(zero_params(graph, zero), True)
        dominated = eps_dominated(graph, zero)
        return [invariances(graph, {t: c for t, c in copies.items() if not zeros[t]}, dominated)
                for zeros, copies in _blocks(graph, pzero).states]
    return rule_memo.once(("block invariances", graph, zero), graph, compute)


def null_blocks(graph: Graph, zero: Iterable[str] = ()) -> dict[tuple[str, str], tuple[bool, ...]]:
    """Per `block_null` parameter used only in a stream's block, not depth-tied (one copy per block): whether its init
    gradient cancels at each block's copies (`_block_invariances`), the last standing for every later block. Keyed as
    its "param" row. In floats a rounding residue."""
    # parameters only: a tensor's invariance at copies can zero only its gradient's tangent part (mHC's B: live)
    found, inside = _block_invariances(graph, zero), roles.containing(graph)
    outside = {op.param.name for op in graph.ops if op.param is not None and id(op) not in inside}
    flags = {("param", p): tuple(f.null.get(p, False) for f in found)
             for p in block_null(graph, zero) - outside if not graph.params[p].depth_tied}
    return {key: null for key, null in flags.items() if not all(null)}


class NullChanges(NamedTuple):
    """`null_changes`' result."""
    flags: dict[tuple[str, str], tuple[bool, ...]]      # per "delta" row and "grad" slice: null per block
    rests: dict[str, frozenset[str]]                    # per "delta" row: the row slices its null blocks rest on


def null_changes(graph: Graph, steps_rows: Callable[[str], bool], zero: Iterable[str] = ()) -> NullChanges:
    """Per tensor of a stream's block whose first-step change at some block lacks every own step: each block parameter
    upstream either has a gradient that cancels at that block's copies (`_block_invariances`) or reaches it only through
    a row slice the loss ignores there (`parts.row_slices`: the slice reads its rows' whole gradient, zero), whose rows
    then take no step where ``steps_rows`` (its optimizer moves a zero-gradient row nowhere at step one: no decay, no
    whole-matrix manifold); a depth-tied parameter or one used outside the block steps on every block's gradient. Keyed
    as its "delta" row, per block as `null_blocks`; each row slice it rests on as its "grad" row, whose null blocks the
    caller checks to cancel (`validate._cancellations`): the slice's invariance at copies is read as its zero gradient
    on that check alone (a tensor's invariance at copies zeros only its tangent part in general)."""
    from .parts import row_slices       # cycle: parts imports solve, which imports this module's callers
    found, inside = _block_invariances(graph, zero), roles.containing(graph)
    outside = {op.param.name for op in graph.ops if op.param is not None and id(op) not in inside}

    def stepped(p: str) -> bool:
        return p in graph.depth_tied or p in outside

    rows = {t: root for t, (root, tree) in row_slices(graph).items()
            if all(steps_rows(p) and not stepped(p) for p in tree)}
    flags, rests = {}, {}
    for op in graph.ops:
        if id(op) in inside:
            walks = [_own_steps_null(op.output, f, inside, rows, stepped) for f in found]
            null = tuple(w is not None for w in walks)
            if any(null) and not all(null):
                flags["delta", op.output.name] = null
                rests[op.output.name] = frozenset().union(*filter(None, walks))
                for t in rests[op.output.name]:     # a slice several rows rest on: null where any is
                    before = flags.get(("grad", t), (False,) * len(walks))
                    flags["grad", t] = tuple(a or t in (w or ()) for a, w in zip(before, walks))
    return NullChanges(flags, rests)


def _own_steps_null(t, found: Invariances, inside: dict, rows: dict[str, Op], stepped: Callable[[str], bool]
                    ) -> frozenset[str] | None:
    """The row slices (``rows``: each -> the use it slices) ``t``'s null own steps rest on, where some block
    parameter's own step reaches ``t`` through the block and every one is null at ``found`` (its gradient cancels
    there, or the path passes a row slice the loss ignores there, whose use's input is read on); else None. The walk
    stays in ``t``'s own streams' blocks: another stream's ops (an encoder a decoder reads) are read at that stream's
    last block, not this block's, and step no parameter of this one."""
    streams = set(inside[id(t.producer)])
    reached, slices, pending, seen = set(), set(), [t], set()
    while pending:
        x = pending.pop()
        op = x.producer
        if op is None or not streams & set(inside.get(id(op), ())) or id(x) in seen:
            continue
        seen.add(id(x))
        if x.name in rows and ANY in found.kinds[x.name]:     # its rows take no step: on to the projection's input
            reached.add(False)
            slices.add(x.name)
            pending += rows[x.name].inputs
            continue
        if op.param is not None:
            reached.add(stepped(op.param.name) or not found.null.get(op.param.name, False))
        pending += op.inputs
    return frozenset(slices) if reached == {False} else None


class Ignored(NamedTuple):
    """`invariant_layers`' entry."""
    layers: tuple[bool, ...]        # per layer whether the loss ignores the parameter there; the last: every later one
    reliance: tuple[Stated, ...]    # what that rests on (`invariant_reliance`)


def invariant_layers(graph: Graph) -> dict[str, Ignored]:
    """The parameters the loss ignores at some layer at every point training reaches: by its invariance at no copies
    (every layer), or at a block's copies (`_blocks` with ``every_step``) for a parameter, not depth-tied, used only
    in the block of a stream reading no other stream's, the copies kept upstream of it (its layers are the lockstep
    blocks there). Sound since `Primitive.invariance` only gains kinds as copies grow, so dropping copies elsewhere
    leaves the copy-free kinds (e.g. a residual's POSITION), which hold at every point."""
    def compute():
        blocks = _blocks(graph, dict.fromkeys(graph.params, False), every_step=True).states
        last = {name: ops[-1].output.name for name, ops in _stream_ops(graph).items()}
        if len(blocks) > 1 and any(blocks[-1][0][w] != blocks[-2][0][w] or blocks[-1][1][w] != blocks[-2][1][w]
                                   for w in last.values()):
            raise RuntimeError("invariant_layers: the stream starts reach no fixed point")

        def entry(p, per_block):
            return Ignored(tuple(p in found for found in per_block),
                           tuple(dict.fromkeys(s for found in per_block for s in found.get(p, ()))))
        whole = [invariant_reliance(graph)] * len(blocks)
        out = {p: entry(p, whole) for p in whole[0]}
        for upstream, params in _alone_streams(graph):
            per_block = [invariant_reliance(graph, {t: c for t, c in copies.items() if not zeros[t] and t in upstream})
                         for zeros, copies in blocks]
            out |= {p: entry(p, per_block) for p in params - out.keys() if any(p in found for found in per_block)}
        return out
    return rule_memo.once(("invariant layers", graph), graph, compute)


def _alone_streams(graph: Graph) -> list[tuple[frozenset[str], frozenset[str]]]:
    """Per stream whose start and block read no other stream's block: the tensors upstream of its block, and the
    parameters, not depth-tied, used only in its block."""
    containing = roles.containing(graph)
    uses: dict[str, set[tuple[str, ...]]] = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, set()).add(tuple(containing.get(id(op), ())))
    out = []
    for name, block in roles.blocks(graph).items():
        seen, stack, upstream = set(), [block.stream.producer, *block.ops], set()
        while stack:
            op = stack.pop()
            if id(op) not in seen:
                seen.add(id(op))
                upstream |= {op.output.name, *(t.name for t in op.inputs)}
                stack.extend(t.producer for t in op.inputs if t.producer is not None)
                if not set(containing.get(id(op), ())) <= {name}:
                    break
        else:
            out.append((frozenset(upstream), frozenset(p for p, streams in uses.items()
                                                       if streams == {(name,)} and not graph.params[p].depth_tied)))
    return out


def _live_gradients(graph: Graph, values: dict, pzero: dict[str, bool], cuts: Invariances | None = None,
                    ignored: frozenset[str] = frozenset(), *, centred=None) -> tuple[set[str], dict[str, bool]]:
    """Parameters whose loss gradient is not identically zero (a live use and no cut on the shared total,
    `Invariances.null_uses` and `Invariances.null`), and the zero flags of every tensor's loss
    gradient (an ``ignored`` tensor's, one the loss is invariant to, is zero), at the tensors' known ``values``
    (`_values`; None: not known one), read by `Primitive.backward_zero` (as zero flags) and `Primitive.flat_at`."""
    z = _zero_flags(values)
    if centred is None:
        centred = _centred(graph)  # all-value queries cannot assume any init equalities
    live = set()

    def operands(op):
        flags, param_zero = of(op).backward_zero(op, _at_inputs(op, z, centred, True),
                                                 pzero[op.param.name] if op.param else None)
        flats, param_flat = of(op).flat_at(op, _at_inputs(op, values, centred, ZERO_VALUE), graph)
        param_zero = param_zero or (param_flat if param_zero is not None else None)
        if gets_gradient(op, param_zero) and (cuts is None or
                not cuts.null[op.param.name] and op.output.name not in cuts.null_uses):
            live.add(op.param.name)
        return [t for t, blocked, flat in zip(op.inputs, flags, flats) if not blocked and not flat]

    reached = _pull_live(graph, operands, ignored)
    return live, {t.name: t not in reached for t in graph.tensors.values()}


@dataclass
class Onset:
    """Structural onset of every parameter's update and every tensor's change.

    Steps are optimizer steps k = 1, 2, ...: step k uses the gradient at theta_{k-1} and produces theta_k
    (theta_0 = init). ``update[p]``: the first k whose gradient of p, so its gradient-driven update, is nonzero (it
    stays nonzero after: liveness only grows). ``moved[p]``: the first k whose step of p is nonzero (``update``, or 1
    for a nonzero ``stepping`` parameter). ``nonzero[x]``: the first index j with x(theta_j) not identically zero (0: at init), for
    parameters and tensors. ``change[t]``: the first k with t(theta_k) - t(theta_{k-1}) not identically zero.
    ``grad[t]``: the first k with a tensor loss gradient (taken at theta_{k-1}) not identically zero.
    None: never (the analysis runs to its fixed point). Dates are conditional where `possible_only`.
    Without the core
    (`core.UNAVAILABLE` in ``stated``), liveness is only possible: no exact onset or delay is certified."""
    zero: frozenset[str]
    update: dict[str, int | None]
    nonzero: dict[str, int | None]
    change: dict[str, int | None]
    grad: dict[str, int | None] = field(default_factory=dict)
    unused: list[str] = field(default_factory=list)   # parameters the loss does not depend on at all (or is invariant to)
    # norms whose input is identically zero at init: their output and Jacobian (gain / sqrt(eps)) are set by eps,
    # so they pass gradients here, but the unit-output lower bound (rms_norm_output_lower: eps <= ms) fails
    eps_dominated: list[str] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)   # never updated by design (`Param.trainable`; untrained: `unused`)
    # parameters whose gradient is identically zero at init in some block of their stream because that block starts as
    # identical copies (`block_null`); the blocks whose start is distinct read them live
    block_null: frozenset[str] = frozenset()
    # re-selecting ops (`rules.reselects`) whose ranking tensor is identically zero at init in some block
    # (`_init_blocks`), each with the zero parameters it is computed from: every position ties there, the margin is 0
    # surely (the margin's power-law small-ball bound, `assumptions.ROUTE_MARGIN`, fails at that query)
    tied: dict[str, list[str]] = field(default_factory=dict)
    # the other re-selecting ops whose ranking tensor is identical copies at init along the dim it ranks (its last) at
    # some query (`_init_blocks`, any block's; e.g. one score broadcast to every member), with that dim: it ties there
    copied: dict[str, str] = field(default_factory=dict)
    moved: dict[str, int | None] = field(default_factory=dict)
    copy_release: tuple[Stated, ...] = ()
    stated: tuple[Stated, ...] = ()

    @property
    def possible_only(self) -> bool:
        """Reported dates are only candidate dates until the support premises (and core availability) hold."""
        return bool(self.stated)

    @property
    def never(self) -> list[str]:
        """Trained parameters the loss reads with no live gradient. Decay alone supplies no gradient-driven rate."""
        return sorted(p for p, k in self.update.items() if k is None and p not in self.unused and p not in self.frozen)

    def check(self) -> "Onset":
        if self.never:
            raise DegenerateInit(
                f"zero-initialised parameters {sorted(self.zero)} make the gradient of {self.never} identically "
                "zero at every step (an exact saddle without independent motion: e.g. two consecutive zero matrices "
                "with zero biases, or a zero "
                "matrix plus a constant on an activation's flat piece), exactly "
                f"so only while values are finite and eps does not vanish in the state dtype ({ZERO_PRODUCTS.name}). "
                "No rate is derived for them; change the init.")
        if self.tied or self.copied:
            params = sorted(set().union(*self.tied.values()))
            causes = ([f"zero-initialised parameters {params} make the ranking of {sorted(self.tied)} identically "
                       f"zero at init in some block ({ZERO_PRODUCTS.name})"] if self.tied else []) + [
                f"the ranking of {op!r} is identical copies along {dim!r} at init in some block (one score for every "
                f"member: `onset._init_blocks`; computed copies exactly so only in exact arithmetic, "
                f"{EXACT_COPIES.name})"
                for op, dim in sorted(self.copied.items())]
            raise DegenerateInit(
                "; ".join(causes) + ": every position ties (with a selection bias b: while b is equal across members "
                "at init, e.g. b = 0), so the selection sits on its boundary (margin 0) and is "
                "discontinuous at lr -> 0 at every width: at lr = 0 the tie-break selects, for lr > 0 the gradient's "
                "direction does. Change the init, or give each member its own score.")
        return self


def zero_params(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """The parameters zero at init: the graph's ``zero_init`` ones plus ``zero`` (as ``derive(init={name: "zero"})``),
    but no pretrained one (`Param.pretrained`: it carries what training added)."""
    zero = set(zero)
    unknown = zero - set(graph.params)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    return provenance.zero_params(graph, dict.fromkeys(zero, "zero"))


def zero_at_init(graph: Graph, zero: Iterable[str] = ()) -> tuple[frozenset[str], dict[str, bool]]:
    """The parameters zero at init (`zero_params`) and, by tensor name, whether each tensor is identically zero."""
    params = zero_params(graph, zero)
    return params, _zeros(graph, {p: p in params for p in graph.params})


@structural.scope()
def onset(graph: Graph, zero: Iterable[str] = (), strict: bool = True, stepping: Collection[str] = ()) -> Onset:
    """Structural onset analysis, with the parameters `zero_params` zero at init. ``strict``: raise `DegenerateInit` on
    an exact saddle (else it is listed in ``Onset.never``). ``stepping``: the parameters whose step is nonzero on a
    zero gradient (`Optimizer.moves_at_zero_gradient`); nonzero at init, they move from step 1."""
    if _UNDECIDED.get() is not None:                # within an onset: the outermost raises
        return _onset(graph, zero, stepping, strict)
    undecided: list[str] = []                       # raised after the degeneracies, which refuse more specifically
    token = _UNDECIDED.set(undecided)
    try:
        with rule_memo.discarding(lambda: undecided):     # what was read under a deferred refusal is not replayed
            result = _onset(graph, zero, stepping, strict)
    finally:
        _UNDECIDED.reset(token)
    if undecided:
        raise DerivationError(undecided[0])
    return result


def _released(graph, before, after, first, gradient):
    """Validate lost certificates under the same first-contrast premise for joint and isolated moves."""
    from .defn.copy import guard_release
    lost = {op: i for op, i in before.items() if op not in after}
    if not lost:
        return ()
    live, dead = gradient
    guard_release(graph, lost, first & live, dead)
    return tuple(op.output.name for op in lost)


def _state_cuts(graph, dominated, tangents):
    found = invariances(graph, dominated=dominated, tangents=tangents)
    return found, frozenset(t for t, kinds in found.kinds.items() if ANY in kinds)


def _onset(graph: Graph, zero: Iterable[str], stepping: Collection[str], strict: bool) -> Onset:
    zero = zero_params(graph, zero)
    initial = {p: p in zero for p in graph.params}
    moved: dict[str, int] = {}
    carried: dict[str, _History] = {}
    stated: set[Stated] = set() if core.available() else {core.UNAVAILABLE}
    update: dict[str, int | None] = {}
    grad: dict[str, int | None] = {t: None for t in graph.tensors}
    dominated = eps_dominated(graph, zero)
    states = []  # parameter zeros, tensor zeros, shift representatives at theta_j
    released = set()
    initial_sharing = _uniform_starts(graph) | zero
    j = 0
    while True:
        pzero = {p: p in zero and p not in moved for p in graph.params}
        centred, tangents = _at_state(graph, pzero, frozenset(moved))
        if states:
            first = {p for p, step in update.items() if step == j and p in initial_sharing}
            released.update(_released(graph, states[-1][2], centred, first, (live, gzero)))
        values = _values(graph, initial, moved, j, stated, carried, centred)
        z = _zero_flags(values)
        states.append((pzero, z, centred))
        null, ignored = _state_cuts(graph, dominated, tangents)
        live, gzero = _live_gradients(graph, values, pzero, null, ignored, centred=centred)
        for t, is_zero in gzero.items():
            if not is_zero and grad[t] is None:
                grad[t] = j + 1
        before = len(moved)
        if j == 0:
            moved.update((p, 1) for p in graph.params if p in stepping and p not in zero and graph.params[p].trainable)
        for p in live:
            if p not in update and graph.params[p].trainable:
                update[p] = j + 1
                moved.setdefault(p, j + 1)
        if len(moved) == before:
            break
        j += 1
    if any(param.trainable and p not in zero and update.get(p) != 1 for p, param in graph.params.items()):
        stated.add(EARLY_DECAY)
    states.append(states[-1])                       # nothing new after the fixed point
    nonzero = {p: moved.get(p) if p in zero else 0 for p in graph.params}
    for t in graph.tensors.values():
        nonzero[t.name] = next((i for i, (_, z, _) in enumerate(states) if not z[t.name]), None)
    change: dict[str, int | None] = {t: None for t in graph.tensors}
    for k in range(1, len(states)):
        flags = _step_changes(graph, states[k - 1], states[k], {p for p, s in moved.items() if s <= k})
        for t, flag in flags.items():
            if flag and change[t] is None:
                change[t] = k
    null, ignored = _state_cuts(graph, dominated, None)
    used, _ = _live_gradients(graph, dict.fromkeys(graph.tensors), dict.fromkeys(graph.params, False), null, ignored)
    rankings = {op.output.name: rules.ranking_tensor(rules.ranked(op)) for op in graph.ops if rules.reselects(op)}
    zeros, copies = _init_blocks(graph, states[0][0]) if rankings else ({}, {})
    sources = _zero_sources(graph, zero) if any(zeros[t.name] for t in rankings.values()) else {}
    tied = {op: sorted(sources[t.name]) for op, t in rankings.items() if zeros[t.name]}
    copied = {op: t.dims[-1].name for op, t in rankings.items()
              if op not in tied and len(t.dims) - 1 in copies[t.name]}
    result = Onset(zero, {p: update.get(p) for p in graph.params}, nonzero, change, grad,
                   sorted(set(graph.params) - used), list(eps_dominated(graph, zero)),
                   sorted(p for p, prm in graph.params.items() if not prm.trainable), block_null(graph, zero), tied,
                   copied, {p: moved.get(p) for p in graph.params},
                   (replace(COPY_RELEASE, at=tuple(sorted(released))),) if released else (),
                   tuple(sorted(stated, key=lambda s: s.name)))
    return result.check() if strict else result


def _step_changes(graph: Graph, start, finish, steps: Collection[str]) -> dict[str, bool]:
    """First motion on the finite trajectory assumed by ZERO_PRODUCTS, including survival of eps."""
    pz0, z0, before = start
    _, z1, after = finish
    common = {op: i for op, i in before.items() if after.get(op) == i}

    def rule(op, d):
        p = op.param.name if op.param else None
        return of(op).changes(op, _at_inputs(op, d, common, False), _at_inputs(op, z0, before, True),
                              _at_inputs(op, z1, after, True), p in steps, pz0[p] if p else None)
    return forward_sweep(graph, rule, lambda name: False,
                         lambda x, previous, start, ops: x or any(previous[r.output.name] for r in ops))


@structural.scope()
def changed_alone(graph: Graph, param: str, zero: Iterable[str] = ()) -> frozenset[str]:
    """Tensors a first step moving ``param`` alone may change (a class's own step, or its decay, as `validate`
    probes it). Only certified zeros can rule out change: no genericity premise about the moved parameter.
    As in `onset`, release of a covered fibre requires the witness and assumes `COPY_RELEASE`."""
    pz0 = dict.fromkeys(graph.params, False) | dict.fromkeys(zero_params(graph, zero), True)
    pz1 = pz0 | {param: False}
    before, tangents = _at_state(graph, pz0)
    after, _ = _at_state(graph, pz1, {param})
    initial = _values(graph, pz0, centred=before)
    if before.keys() - after.keys():
        zeros = frozenset(p for p, z in pz0.items() if z)
        null, ignored = _state_cuts(graph, eps_dominated(graph, zeros), tangents)
        gradient = _live_gradients(graph, initial, pz0, null, ignored, centred=before)
        _released(graph, before, after, {param}, gradient)
    z1 = _zero_flags(_values(graph, pz0, {param}, 1, centred=after))
    changes = _step_changes(graph, (pz0, _zero_flags(initial), before), (pz1, z1, after), {param})
    return frozenset(t for t, changed in changes.items() if changed)


QUANTITIES = ("grad", "update", "tensor_grad", "delta")


@dataclass
class Orders:
    """Transient orders; list index k - 1 holds step k, and the last step is the fixed point."""
    grad: list[dict[str, Mono | None]]
    update: list[dict[str, Mono | None]]
    tensor_grad: list[dict[str, Mono | None]]
    delta: list[dict[str, Mono | None]]
    steady: dict[str, dict[str, Mono | None]]
    stated: tuple[Stated, ...]
    # quantity -> the names whose fixed-point order rests on `TRAINED_ALIGNMENT`
    trained_alignment: dict[str, frozenset[str]] = field(default_factory=dict)
    # the unaligned recurrence (`_recurrence`'s ``aligned`` false): the lower bracket; None: it refused a state
    lower: Orders | None = None
    # False: cut at the round limit while still changing (a fractional slope converges only geometrically)
    converged: bool = True
    # by step, each parameter's gradient at the representative layer then each differing earliest one, where its stream
    # blocks' layers read it differently (`solve.state`): ``grad`` holds their largest
    layer_grad: list[dict[str, tuple]] = field(default_factory=list)
    # by input tensor, what its interval read rests on: a rule falling in it at some step (`_falls_reads`), or a kink
    # reading it at a possibly singular density (`_singular_kinks`)
    interval_inputs: dict[str, tuple[Stated, ...]] = field(default_factory=dict)
    # by input tensor, the premises of a box read at a raised lower corner (`_lower_corners`): they reach a parameter
    # only where the raise changes its readings (`interval_params`)
    raised: dict[str, tuple[Stated, ...]] = field(default_factory=dict)
    # the parameters whose readings a raised corner changes (`_raise_bears`), computed on first call: only
    # `interval_params` reads them
    raise_bears: Callable[[], set[str]] = set
    # by step and quantity, the names read there as an upper bound only: moved by a step read above what it attains
    # (a falling step's cap, `stepAttained`; an earlier, larger gradient, which a memoryless step does not carry),
    # so nothing is sized at them or attained there (`first`)
    upper: list[dict[str, frozenset[str]]] = field(default_factory=list)
    # each trained parameter's step as the core's `round` reads it (`_time_step`), with its onsets
    time: dict[str, core.TimeParam] = field(default_factory=dict)
    onset: Onset | None = None     # same trajectory as the order readings
    # Consumer joins whose strict dominance was checked again at every gradient state in this bracket.
    uniform_consumers: set[str] = field(default_factory=set)

    def at(self, quantity: str, name: str, k: int) -> Mono | None:
        """The order of ``quantity`` of ``name`` at step k >= 1 (past the fixed point, the fixed point's)."""
        steps = getattr(self, quantity)
        if k < 1 or name not in steps[0]:
            raise ValueError(f"no step {k} of {quantity} {name}")
        return steps[min(k, len(steps)) - 1][name]

    def fixed_point(self) -> int | None:
        """The first step from which the recurrence's orders stop changing (a run of fewer steps never reads the rules'
        orders everywhere); None where they change at every fixed step (not `converged`). Attained there only off
        `trained_alignment`: an order on it holds from here on `TRAINED_ALIGNMENT` only."""
        if not self.converged:
            return None
        k = len(self.grad)
        while k > 1 and all(getattr(self, q)[k - 2] == getattr(self, q)[-1] for q in QUANTITIES):
            k -= 1
        return k

    @property
    def bracketed(self) -> bool:
        """Whether both brackets are derived through their fixed points: the unaligned recurrence not refused, neither
        cut. A minimum or maximum over a run's readings is complete only then."""
        return self.converged and self.lower is not None and self.lower.converged

    def rests_on_alignment(self, quantity: str, name: str) -> bool:
        """Whether ``quantity`` of ``name`` holds at the fixed point only on `TRAINED_ALIGNMENT`."""
        return name in self.trained_alignment.get(quantity, ())

    def first(self, quantity: str, name: str, read=lambda order: order) -> int | None:
        """The first step from which ``quantity`` of ``name`` has its steady order in the recurrence, compared through
        ``read`` (attained there on `rests_on_alignment`'s condition); None: at no fixed step (exactly zero for good, a
        deficit that closes only after a number of steps growing with the width, or a cut run: not `converged`)."""
        steps, claim = getattr(self, quantity), read(self.steady[quantity][name])
        if not self.converged or read(steps[-1][name]) != claim or self.upper_at(quantity, name, len(steps)):
            return None
        k = len(steps)
        while k > 1 and read(steps[k - 2][name]) == claim and not self.upper_at(quantity, name, k - 1):
            k -= 1
        return k

    def upper_at(self, quantity: str, name: str, k: int) -> bool:
        """Whether ``quantity`` of ``name`` at step k is an upper reading only (`upper`)."""
        return bool(self.upper) and name in self.upper[k - 1][quantity]

    def bounded_only(self, quantity: str, name: str) -> bool:
        """Whether some step reads ``quantity`` of ``name`` as an upper bound only: where `first` is None, attainment is
        not shown, not refuted."""
        return any(name in step[quantity] for step in self.upper)


@dataclass(frozen=True)
class CommonPart:
    """A training-built mean the derivation states on its parameters (a coherent copy sum, `solve._copy_stated`; a
    broadcast parameter's gradient mean) though nothing derives its size: the statement's name, the parameters it is
    stated on, the tensors or parameters whose gradient sum reads it, and the assumptions with that mean zero (`orders`'
    ``reading``)."""
    stated: str
    params: tuple[str, ...]
    tensors: tuple[str, ...]
    params_summed: tuple[str, ...]
    without: Assumptions


def alignment_params(derivation, optimizer) -> tuple[frozenset[str], Stated]:
    """(parameters, what they state): those whose update, or whose op's output change, holds at onset's fixed point
    only on `TRAINED_ALIGNMENT` (`Orders.trained_alignment`); every trained one, `REFUSED_RECURRENCE`, where the
    recurrence refuses a state (`Stated.refused_by`: with the refusal's message, as is `TRAINED_ALIGNMENT` where the
    init-coherence recurrence it is compared with refuses one). A gradient resting on it alone is read by no rule but
    a coupled L2 decay (the lr reads the peak, `peak_gradients`, both brackets; eps its smallest reading,
    `solve.eps_readings`); its other readers state it themselves (`gradient_rests`)."""
    try:
        out = orders(derivation, optimizer)
    except DerivationError as error:
        return derivation.stepped, REFUSED_RECURRENCE.refused_by(error)
    rests = out.trained_alignment
    changed = {op.param.name for op in derivation.graph.ops
               if op.param is not None and op.output.name in rests.get("delta", ())}
    # a gradient-coupled L2 decay is sized against the gradient (`parameterization`): it reads the gradient's order
    coupled = {p for p in rests.get("grad", ()) if p in derivation.params
               and optimizer.gradient_coupled_l2_for(derivation.params[p].param, derivation.params[p].geometry)}
    return frozenset(rests.get("update", frozenset()) | changed | coupled), _alignment(out)


def _alignment(out: Orders) -> Stated:
    """The `TRAINED_ALIGNMENT` ``out`` states (with the refusal of its unaligned recurrence, if any)."""
    return next((s for s in out.stated if s.name == TRAINED_ALIGNMENT.name), TRAINED_ALIGNMENT)


class GradientRests(NamedTuple):
    params: frozenset[str]
    tensors: frozenset[str]
    stated: Stated


def gradient_rests(derivation, optimizer) -> GradientRests:
    """The parameters and tensors whose gradient order at onset's fixed point holds only on `TRAINED_ALIGNMENT`
    (`Orders.trained_alignment`), and what they state; every trained parameter and every tensor, `REFUSED_RECURRENCE`,
    where the recurrence refuses. Each reader of those orders states it: the derivation (`solve.derive_uncertified`),
    `compounding.exponents`, the range rows (`precision.range`), a coupled L2 decay's rule (`alignment_params`)."""
    try:
        out = orders(derivation, optimizer)
    except DerivationError as error:
        return GradientRests(frozenset(derivation.stepped), frozenset(derivation.graph.tensors),
                             REFUSED_RECURRENCE.refused_by(error))
    rests = out.trained_alignment
    return GradientRests(frozenset(rests.get("grad", ())), frozenset(rests.get("tensor_grad", ())), _alignment(out))


def common_parts(derivation) -> tuple[CommonPart, ...]:
    """Every `CommonPart` the derivation states on some parameter (`Derivation.param_stated`)."""
    a = derivation.assumptions
    ops = {op.output.name: op for op in derivation.graph.ops}

    def on(stated: str) -> tuple[str, ...]:
        return tuple(n for n, items in derivation.param_stated.items() if any(s.name == stated for s in items))
    copies = tuple(a.copy_common or ())
    parts = [CommonPart(f"{COPY_COMMON_PREFIX}{site}", on(f"{COPY_COMMON_PREFIX}{site}"),
                        tuple(t.name for t in ops[site].inputs), (),
                        replace(a, copy_common=tuple(s for s in copies if s != site))) for site in copies]
    means = dict(a.broadcast_means or ())
    for site, mean in means.items():
        if mean.statistic is not None and mean.exponent is not None:
            zero = tuple(sorted({**means, site: replace(mean, exponent=None)}.items()))
            parts.append(CommonPart(f"{BROADCAST_MEAN_PREFIX}{site}", on(f"{BROADCAST_MEAN_PREFIX}{site}"), (),
                                    (ops[site].param.name,), replace(a, broadcast_means=zero)))
    return tuple(p for p in parts if p.params)


def _upper_reads(graph, inflated: set[str], trained) -> dict[str, frozenset[str]]:
    """By quantity, the names read at a state the parameters ``inflated`` moved by an upper reading only
    (`_recurrence`): the tensors they move (delta); the tensors whose gradient passes an op reading a moved input or an
    inflated weight, or the seed of a moved loss input (tensor_grad); the parameters whose gradient reads a moved input
    or such an output gradient (grad)."""
    if not inflated:
        return {"grad": frozenset(), "tensor_grad": frozenset(), "delta": frozenset()}
    moved = {id(t) for t in graph.downstream_tensors([op.output for op in graph.ops
                                                       if op.param is not None and op.param.name in inflated])}
    reading = {id(op.output) for op in graph.ops if any(id(t) in moved for t in op.inputs)
               or op.param is not None and op.param.name in inflated}
    seeded = {id(t) for t in graph.loss_inputs if id(t) in moved}
    upper = frozenset(t.name for t in graph.tensors.values() if any(
        id(u) in seeded or id(u) in reading and u is not t for u in graph.downstream_tensors([t])))
    return {"grad": frozenset(op.param.name for op in graph.ops if op.param is not None and op.param.name in trained
                              and (op.output.name in upper or any(id(t) in moved for t in op.inputs))),
            "tensor_grad": upper, "delta": frozenset(t.name for t in graph.tensors.values() if id(t) in moved)}


def _eps_at(derivation, optimizer, p: str, geometry, training: Mono, damping: bool) -> Scale | None:
    """The gradient below which ``p``'s eps damps its step (`ParamResult.eps_gradient`, else ``training``): read with
    ``damping``, and always for a falling step, unbounded without it (`calculus.FALLING_STEP`); None: not read."""
    param = derivation.graph.params[p]
    if optimizer.below_damping_degree(param, geometry) is None:
        return None
    if damping or optimizer.noise_powers(param, geometry)[0] < 0:
        return derivation.params[p].eps_gradient or training
    return None


def _time_step(optimizer, param, geometry, mu: Scale, sized_by: Scale, eps_at: Scale | None) -> core.TimeStep:
    """``param``'s step as the core's `round` reads it (`Core/TimeStep.lean` `stepOrder`): homogeneous of
    `Optimizer.noise_powers`' degree in the gradient, its lr sized at ``sized_by`` (`_recurrence`'s ``sized``), and
    below ``eps_at`` (None: no damping read) of `below_damping_degree`. A step nondecreasing in its gradient reads the
    largest earlier one too (a history-max form, on paper); a falling step (degree < 0) is largest where its
    damping meets eps (`calculus.FALLING_STEP`), read at that cap (times its window's largest gradient over eps's size
    without matched memory)."""
    return core.TimeStep(Fraction(optimizer.noise_powers(param, geometry)[0]),
                         None if (damped := optimizer.below_damping_degree(param, geometry)) is None
                         else Fraction(damped),
                         optimizer.matched_memory(param, geometry), mu, sized_by, eps_at)


def _copy_readings(grads: dict[str, Scale | None], layers: dict[str, tuple]) -> core.Orders:
    """Each copy's reading of a step: the representative layer's and the earliest one's (`Orders.layer_grad`), where
    the parameter's gradient is read at all."""
    reads = {}
    for p, g in grads.items():
        if g is not None:
            seen = layers.get(p, (g,))
            reads.update({(p, c): r for c, r in ((0, seen[0]), (1, seen[-1])) if r is not None})
    return reads


def _staircase(run: Orders, time: dict[str, core.TimeParam] | None = None) -> bool:
    """Whether ``run``'s bracket, stepped at ``time`` (default its own steps), is in the staircase class on its own
    readings (`core.time_class`): every update is then `mu` at any readings at or above eps (`staircase_feedback`).
    Undecided without the core, or refused by it: not. On the undamped run (no eps read) the damped one's class is
    `_damps_nothing`'s."""
    try:
        return core.time_class(run.time if time is None else time, len(run.grad) - 1,
                               [_copy_readings(g, l) for g, l in zip(run.grad, run.layer_grad)]) is True
    except core.CoreError:
        return False


def _damps_nothing(derivation, optimizer, free: Orders) -> bool:
    """Whether the damped recurrence is ``free``, the undamped one (both brackets): no step reads an eps ``free`` does
    not, or the damped steps stay in the staircase class on ``free``'s own readings (`_staircase`). Its
    ``steady["grad"]`` is `_start`'s training reading, the one `_recurrence` sizes its eps by."""
    if not free.bracketed:
        return False
    geometry = param_geometry(derivation.graph)

    def damped(run: Orders) -> dict[str, core.TimeParam]:
        return {p: replace(t, desc=replace(t.desc, eps=_eps_at(derivation, optimizer, p, geometry[p],
                                                                run.steady["grad"][p], True)))
                for p, t in run.time.items()}
    return all(damped(run) == run.time or _staircase(run, damped(run)) for run in (free, free.lower))


def _overstep(updates: core.Orders, grads: dict[str, Scale | None], steady: dict[str, Scale]) -> Overstep:
    """The refusal for ``updates`` (by (parameter, copy)) above their steady order."""
    over: dict[str, Scale] = {}
    for (p, _), update in updates.items():
        over[p] = update if p not in over else mono_max([over[p], update])
    return Overstep({p: grads[p] for p in over if grads[p] is not None}, "orders: " + "; ".join(
        f"transient update order for parameter {p} exceeds its steady bound on the ray "
        f"{ray_label(witness(value, steady[p]))}: {value} > {steady[p]}" for p, value in over.items()))


def _vanishing(v: Scale, zetas: set[str]) -> tuple[Scale | None, Scale]:
    """(``v``'s limit as every axis in ``zetas`` grows faster than every other, None where it vanishes; ``v`` with those
    axes at rate 0). A max of mins: a min group vanishes with any monomial falling in some zeta and loses its monomials
    rising in one; a group of rising monomials alone, or a monomial falling in one zeta and rising in another, has no
    limit (refused)."""
    groups, terms = [], v.groups if is_envelope(v) else ((v,),)
    for g in terms:
        signs = [{z: m.get(z) for z in zetas if m.get(z)} for m in g]
        if any(min(e.values()) < 0 < max(e.values()) for e in signs if e):
            raise NoLimit(f"onset: {v} divides one parameter still zero by another: no limit")
        if any(e and min(e.values()) < 0 for e in signs):
            continue
        kept = [m for m, e in zip(g, signs) if not e]
        if not kept:
            raise NoLimit(f"onset: {v} grows as a parameter still zero vanishes (it divides by it): no limit")
        groups.append(kept)
    return (normal(groups) if groups else None), _at_rate_zero(v, zetas)


def _at_rate_zero(v: Scale, zetas: set[str]) -> Scale:
    """``v`` with the axes in ``zetas`` at rate 0."""
    return normal([[Mono.from_dict({a: q for a, q in m.powers if a not in zetas}) for m in g]
                   for g in (v.groups if is_envelope(v) else ((v,),))])


def _exceeds_in_limit(excess: Scale, zetas: set[str]) -> bool:
    """Whether a requirement's ``excess`` is above 1 as every axis in ``zetas`` grows faster than every other: a min
    group vanishes with a monomial falling in each zeta it reads and drops every other monomial reading one (an
    over-read); a group left empty grows."""
    kept = []
    for g in excess.groups if is_envelope(excess) else ((excess,),):
        signs = [[m.get(z) for z in zetas if m.get(z)] for m in g]
        if any(e and max(e) < 0 for e in signs):
            continue
        free = [m for m, e in zip(g, signs) if not e]
        if not free:
            return True
        kept.append(free)
    return bool(kept) and not normal(kept).le(ONE)


def _forward_at(derivation, now: dict, a, zero: set[str], live: set[str], held: dict | None = None,
                checked: bool = True) -> dict[str, Scale]:
    """Forward scales at a state: each parameter at ``now``, those in ``zero`` exactly zero (`_zeroed`), and every
    ``live`` tensor (nonzero at the state) is the limit zeta -> infinity of its forward (`_vanishing`; a rule's
    comparison is read on every ray, the zetas' included; requirements are read in that limit too). A tensor still zero
    keeps its forward at the steady grown parts (zeta at rate 0), the bound the steady forward reads it at, where its
    requirements must hold as well: its own gradient and change rows are masked by its onset; a rule multiplying by it
    over-reads the step (orders stay above); one dividing by it (a norm of a zero input) is `Onset.eps_dominated`.
    ``held``: tensors read at a given scale (`solve.forward_scales`); without ``checked`` a failed requirement is not
    refused (an earliest layer's, which the derivation reports, `solve.earliest_layer`)."""
    at, axes = _zeroed(derivation, now, zero)
    forward, violations = forward_scales(derivation, at, a, held)
    failed = [v.issue for v in violations if _exceeds_in_limit(v.excess, axes)
              or v.tensor not in live and not _at_rate_zero(v.excess, axes).le(ONE)]
    if failed and checked:
        raise InvalidState("invalid forward state: " + "; ".join(failed))
    out = {}
    for t, v in forward.items():
        limit, bound = _vanishing(v, axes)
        if t in live and limit is None:
            raise NoLimit(f"onset: {t} is nonzero at the state but its forward vanishes with {sorted(zero)}")
        out[t] = limit if t in live else bound
    return out


def zero_init_params(derivation) -> frozenset[str]:
    """The parameters exactly zero at init: zero-init (no sigma), trained or not (a frozen one stays zero: its scales'
    grown part is a stand-in), but no pretrained one (its grown part is its init)."""
    graph = derivation.graph
    return frozenset(p for p, s in derivation.scales.items() if s.sigma is None and not graph.params[p].pretrained)


def init_forward(derivation) -> dict[str, Scale | None]:
    """The forward at init (`_forward_at` with every `zero_init_params` one zero and no trained one grown); None where a
    tensor is exactly zero there (`zero_at_init`). Raises `DerivationError` where the zeta limit has none."""
    graph = derivation.graph
    zero = zero_init_params(derivation)
    trained = derivation.stepped
    _, exact = zero_at_init(graph, zero)
    now = {p: replace(s, mu=None, grown=None) if p in trained else s for p, s in derivation.scales.items()}
    a = replace(derivation.assumptions, gradient_scale=GradientScale.INIT)
    forward = _forward_at(derivation, now, a, set(zero), {t for t, z in exact.items() if not z})
    return {t: None if exact[t] else v for t, v in forward.items()}


def init_reading(derivation, gradient_scale=GradientScale.INIT):
    """``derivation``'s forward, gradient and parameter-gradient rows under ``gradient_scale`` with each
    `zero_init_params` one exactly zero (`_zeroed`), each the limit zeta -> infinity (`_vanishing`; None where it
    vanishes), their attainment too. Unlike `init_forward` it keeps the trained parameters' grown parts and the
    derivation's requirement verdicts: it reads the derivation's claims at init, not the literal init state. Raises
    `NoLimit` where a row has none."""
    zero = zero_init_params(derivation)
    a = replace(derivation.assumptions, gradient_scale=gradient_scale)
    if not zero and a == derivation.assumptions:
        return derivation
    at, axes = _zeroed(derivation, derivation.scales, zero)

    def limit(v):
        return None if v is None else _vanishing(v, axes)[0]

    with provenance.scoped(provenance.zero_set(derivation)):
        e = evaluate_resolved(derivation.graph, at, a, derivation.evaluated_factors, limit=limit)
    return replace(e, forward={t: limit(v) for t, v in e.forward.items()},
                   grad={t: limit(v) for t, v in e.grad.items()},
                   tensor_layers={t: tuple(map(limit, found)) for t, found in e.tensor_layers.items()},
                   params={p: replace(r, grad=limit(r.grad), layer_grads=tuple(map(limit, r.layer_grads)))
                           for p, r in e.params.items()})


def _zeroed(derivation, now: dict, zero: Collection[str]) -> tuple[dict, set[str]]:
    """``now`` with each parameter in ``zero`` exactly zero, which no exponent is: its steady grown part times zeta^-1
    on a fresh axis of its own (one frozen at zero has none: no scale at all); and those axes."""
    zetas = {p: f"zero[{p}]" for p in zero if derivation.scales[p].grown is not None}
    return ({p: replace(s, grown=derivation.scales[p].grown - Mono.from_dict({zetas[p]: 1})) if p in zetas else s
             for p, s in now.items()}, set(zetas.values()))


def orders(derivation, optimizer, damping: bool = True, reading=None, peak: dict[str, Scale] | None = None) -> Orders:
    """Stepwise orders through the fixed point; ``damping`` damps each step below its eps size (`_eps_at`); ``peak``:
    the gradient each gradient-linear step is sized at (default `Optimizer.step_gradient`'s, under
    `GradientScale.TRAINING` `peak_gradients`' where none is set). ``reading``:
    the assumptions the steps' gradients and changes are read under (default the derivation's; `CommonPart.without`),
    with the built shares they imply at the derivation's scales (the gradients the shares read change with them), the
    rules' reference scales staying the derivation's; shares that do not settle are read as the whole change built and
    stated (`Orders.stated`, "unsettled built shares"), as are those read at an upper bound (`Checked.BOUNDED`) and
    the nested-share premise of those below 1. The
    orders whose fixed point the training-scale reading sets are `Orders.trained_alignment` (`TRAINED_ALIGNMENT`);
    memoised on the derivation (`Derivation.orders_memo`)."""
    read = (derivation.graph, derivation.assumptions, derivation.params, derivation.scales, derivation.forward,
            derivation.evaluated_factors, optimizer, reading)
    if peak is None:
        linear = {p: r for p, r in derivation.params.items()
                  if r.mu is not None and optimizer.sized_by_peak(r.param, r.geometry)}
        peak = ({p: optimizer.step_gradient(r) for p, r in linear.items()}
                if derivation.assumptions.gradient_scale is not GradientScale.TRAINING
                or all(r.grad_peak is not None for r in linear.values()) else peak_gradients(derivation, optimizer))
    sized = tuple(sorted(peak.items()))
    key, memo = (*map(id, read), damping, _eps_key(derivation, optimizer, damping), sized), derivation.orders_memo
    if key not in memo:
        free = None
        if damping:     # the undamped recurrence, as memoised if read already (not memoised here)
            free_key = (*map(id, read), False, _eps_key(derivation, optimizer, False), sized)
            try:
                free = (memo[free_key][1] if free_key in memo
                        else _scoped(derivation, optimizer, False, reading, peak))
            except DerivationError:
                free = None
        damped = free is None or not _damps_nothing(derivation, optimizer, free)
        memo[key] = read, (_scoped(derivation, optimizer, damping, reading, peak) if damped else free)
    return memo[key][1]


class Overstep(DerivationError):
    """A step's update order above its steady one: its lr is sized below that step's gradient (``grads``, by
    parameter), which `peak_gradients` raises the peak to; anywhere else a refusal (no stable step)."""

    def __init__(self, grads: dict[str, Scale], message: str):
        super().__init__(message)
        self.grads = grads


def peak_gradients(derivation, optimizer) -> dict[str, Scale]:
    """Each gradient-linear step's peak P (`Optimizer.sized_by_peak`, `ParamResult.grad_peak`), lr = mu - P: from its
    training-scale gradient, each undamped recurrence (both brackets) where a step over-steps raises P to that step's
    gradient, until none does. Nondecreasing on the exponent lattice; it need not stop at the least stable P (the
    gradients need not be monotone in P: open). Raises the recurrence's refusal, and refuses where a
    recurrence is cut before its fixed point (later steps unread) or no stable peak is found."""
    peak = {p: r.grad for p, r in derivation.params.items()
            if r.mu is not None and optimizer.sized_by_peak(r.param, r.geometry)}
    rounds = len(derivation.graph.tensors) + len(peak) + 1
    for _ in range(rounds):
        try:
            run = orders(derivation, optimizer, damping=False, peak=peak)
        except Overstep as over:
            if not over.grads or not over.grads.keys() <= peak.keys():
                raise
            peak = peak | {p: peak[p].max(g) for p, g in over.grads.items()}
            continue
        if not run.bracketed:
            raise DerivationError("peak_gradients: a recurrence is refused or cut before its fixed point, so a later "
                                  "step may over-step its peak")
        return peak
    raise DerivationError(f"peak_gradients: no stable peak within {rounds} rounds: {peak}")


def _eps_key(derivation, optimizer, damping: bool) -> tuple:
    """The eps sizes the recurrence reads (`_eps_at`), which `solve.size_eps` mutates: part of `orders`' memo key."""
    return tuple((p, r.eps_gradient) for p, r in derivation.params.items()
                 if r.mu is not None and r.grad is not None
                 and optimizer.below_damping_degree(r.param, r.geometry) is not None
                 and (damping or optimizer.noise_powers(r.param, r.geometry)[0] < 0))


def _scoped(derivation, optimizer, damping: bool, reading, peak: dict[str, Scale]) -> Orders:
    with rule_memo.scope(), provenance.scoped(provenance.zero_set(derivation)):
        return _orders(derivation, optimizer, damping, reading, peak)


def _orders(derivation, optimizer, damping: bool, reading, peak: dict[str, Scale]) -> Orders:
    # both recurrences start from one reading and steady state (`rule_memo.once`: the second replays its logs)
    read = (derivation.graph, rule_memo.token(derivation.assumptions), derivation.scales, derivation.forward,
            derivation.evaluated_factors, reading, optimizer)
    def start():
        return rule_memo.once(("orders start", *map(id, read)), read, lambda: _start(derivation, reading))
    out = _recurrence(derivation, optimizer, damping, start, peak, aligned=True)

    def unraised():     # may run after `_scoped` exits: reopen its scopes
        with rule_memo.scope(), provenance.scoped(provenance.zero_set(derivation)):
            return _recurrence(derivation, optimizer, damping, start, peak, aligned=True, raising=False)
    if out.raised:
        out.raise_bears = functools.cache(lambda: _raise_bears(out, unraised))
    alignment = TRAINED_ALIGNMENT
    try:
        unaligned = _recurrence(derivation, optimizer, damping, start, peak, aligned=False)
    except (InvalidState, NoLimit, ScaleTooComplex) as error:   # no order to compare with: every order rests on it
        unaligned, alignment = None, TRAINED_ALIGNMENT.refused_by(error)
    inputs = {t for t, tensor in derivation.graph.tensors.items() if tensor.producer is None}   # gradients unused
    rests = {q: frozenset(n for n, v in getattr(out, q)[-1].items()
                          if (v is not None if unaligned is None else getattr(unaligned, q)[-1][n] != v)
                          and not (q == "tensor_grad" and n in inputs))
             for q in QUANTITIES}
    out.trained_alignment = {q: names for q, names in rests.items() if names}
    out.lower = unaligned
    if out.trained_alignment:
        out.stated += (alignment,)
    return out


def _raise_bears(out: Orders, unraised: Callable[[], Orders]) -> set[str]:
    """The parameters whose readings in ``out`` differ from those of the run with no corner raised (``unraised``;
    refused: all), the only ones a raise's premises reach (`interval_params`). Gradients, layer readings and updates
    are all a raise can move: the core's time state reads only them, and the tensor gradient is read at step 1 only."""
    try:
        other = unraised()
    except DerivationError:
        return set(out.time)
    if len(other.grad) != len(out.grad):
        return set(out.time)
    return {p for p in out.time for q in ("grad", "layer_grad", "update")
            if any(x.get(p) != y.get(p) for x, y in zip(getattr(out, q), getattr(other, q)))}


def _start(derivation, reading) -> tuple:
    """(the assumptions the steps are read under, their built-share statements, the training state's change, tensor
    gradient and parameter gradient): what `_recurrence` starts from."""
    scales, a = derivation.scales, derivation.assumptions
    shares = ()
    if reading is None:
        read = a
    else:
        evaluated = evaluate_with_shares(derivation.graph, scales, replace(reading, propagation=None),
                                         derivation.evaluated_factors)
        if not evaluated.settled:       # no orders are read off an unsettled evaluation (`solve.Unsettled`)
            raise Unsettled(evaluated.unsettled)
        read = evaluated.assumptions
        shares = (*(Stated("unsettled built shares", i) for i in evaluated.issues if i.startswith(UNSETTLED_SHARES)),
                  *(joint_rule(Checked.BOUNDED, (), (note.reason,)) for note in evaluated.joint_optimality_unchecked
                    if note.kind is Checked.BOUNDED),
                  *(s for s in evaluated.stated if s.name in (NESTED_BUILT_SHARE, PROPAGATION_START)))
    return read, shares, *state(derivation, scales, replace(a, gradient_scale=GradientScale.TRAINING), layers=False)[:3]


def interval_params(derivation, optimizer) -> dict[str, tuple[Stated, ...]]:
    """By trained parameter, what its readings rest on: where some step passed a rule falling in an input or a kink
    (`Orders.interval_inputs`), the parameters upstream of each such input, then every parameter whose later gradient
    reads a tensor one of those moves (`_moved_by`). Nothing where the recurrence refuses (`alignment_params` states
    that). A raised corner's premises (`Orders.raised`) only where it changes the parameter's readings
    (`Orders.raise_bears`). In the staircase class (both brackets, `_staircase`) without `BOX_CORNER_PEAK` and those
    where eps is not sized at a boxed reading (`_sized_off_box`): the box's largest value is an upper
    enclosure, which no other coefficient reads there (every update is `mu` at readings at or above eps); its lower
    edge's premises size eps too and stay. The run still states it (`Orders.stated`)."""
    try:
        out = orders(derivation, optimizer)
    except DerivationError:
        return {}
    staircase = out.bracketed and _staircase(out) and _staircase(out.lower)
    found: dict[str, tuple[Stated, ...]] = {}
    for t, stated in out.interval_inputs.items():
        raise_only = out.raised.get(t, ())
        for p in _moved_by(derivation.graph, upstream_params([derivation.graph.tensors[t]])) & derivation.stepped:
            drop = staircase and _sized_off_box(derivation, out, p)
            kept = tuple(s for s in stated if not (drop and s is BOX_CORNER_PEAK)
                         and not ((drop or p not in out.raise_bears()) and s in raise_only))
            found[p] = tuple(dict.fromkeys((*found.get(p, ()), *kept)))
    return {p: stated for p, stated in found.items() if stated}


def _sized_off_box(derivation, run: Orders, p: str) -> bool:
    """Whether ``p``'s eps (none sized: true) is at or above a reading no box raises: its steady gradient or a lower
    bracket's (`solve.labelled_eps_readings` sizes it at their smallest)."""
    eps = derivation.params[p].eps_gradient
    reads = [derivation.params[p].grad, *(step.get(p) for step in run.lower.grad),
             *(g for step in run.lower.layer_grad for g in step.get(p, ()))]
    return eps is None or any(r is not None and r.le(eps) for r in reads)


def _moved_by(graph, params: set[str]) -> set[str]:
    """``params`` and every parameter whose gradient at a later step reads what they move, closed over the unrolled
    steps: an op its gradient passes (its use and everything downstream) reads a tensor they move or is a use of one of
    them (its backward reads the weight), or a loss input it passes is moved (its seed reads it)."""
    uses = [op for op in graph.ops if op.param is not None]
    reads, weights = {}, {}     # by use, the tensors and weights its gradient's backward reads
    for op in uses:
        passed = {id(t) for t in graph.downstream_tensors([op.output])}
        reads[id(op)] = ({id(t) for o in graph.ops if id(o.output) in passed for t in o.inputs}
                         | {id(t) for t in graph.loss_inputs if id(t) in passed})
        weights[id(op)] = {o.param.name for o in uses if id(o.output) in passed}
    moved, found = set(), set(params)
    while found - moved:
        moved |= found
        touched = {id(t) for t in graph.downstream_tensors([op.output for op in uses if op.param.name in moved])}
        found = {op.param.name for op in uses if reads[id(op)] & touched or weights[id(op)] & moved}
    return moved


def _singular_kinks(graph) -> list[str]:
    """Scalar breakpoints whose input density is not shown bounded (`INIT_KINK_DENSITY`).
    Selection margins and norm floors are not scalar breakpoints. Without the core we cannot exclude either."""
    from .scalar_maps import scalar_map_of      # cycle: scalar_maps reads provenance, which reads solve
    prov = provenance.init_provenance(graph)

    def scalar_kink(op):
        p = of(op)
        return p.kinked(op) and (not core.available() or p.scalar_function(op) is not None)

    return list(dict.fromkeys(t.name for op in graph.ops if scalar_kink(op)
                              and scalar_map_of(graph, op, prov, lambda t: False) is None for t in op.inputs))


def _falls_reads(derivation, t: str, boxed: set[bool], x0: Scale | None, change: Scale | None,
                 dropped: dict[str, Stated]) -> tuple[Stated, ...]:
    """What the reads of input ``t`` that a rule falls in rest on at a state whose accumulated change of it is
    ``change`` (nothing where none: the init forward the derivation reads). Read at its upper order alone (``boxed``
    holds False): Cor 3b (N3), `NORMALISER_ATTAINED`, or why its box was dropped (``dropped``). Read through its box
    (True): `BOX_CORNER_PEAK`; where it is pinned (N2: a renormalised output), its floor's attainment in training;
    where its init order ``x0`` is attained by its rows (`Derivation.attained_forward`) and the change strictly below
    it (N1), `NORMALISER_INIT_ROWS` and those rows' premises (`solve.forward_premises`); else what is missing of N1:
    `NORMALISER_INIT_ATTAINED`, `NORMALISER_NO_CANCELLATION`."""
    if change is None:
        return ()
    found = [dropped.get(t, NORMALISER_ATTAINED)] if False in boxed else []
    if True in boxed:
        found.append(BOX_CORNER_PEAK)
        producer = derivation.graph.tensors[t].producer
        if producer is not None and of(producer).renormalises_output(producer):
            found.append(floor_attained("output", t).remainder)
        else:
            rows = derivation.forward.get(t) == derivation.attained_forward.get(t) == x0
            strict = is_mono(change) and is_mono(x0) and change.strictly_below(x0)
            found.extend([NORMALISER_INIT_ROWS, *forward_premises(derivation, t)] if rows and strict else
                         [s for s, missing in ((NORMALISER_INIT_ATTAINED, not rows),
                                               (NORMALISER_NO_CANCELLATION, not strict)) if missing])
    return tuple(found)


RAISED_CORNER = (UPDATE_INPUT_ALIGNMENT, FIXED_ID_LAW, ROW_MEMORY, NORMALISER_NO_CANCELLATION)     # `_lower_corners`


def rows_recur(graph: Graph, name: str) -> Passed:
    """The gate of a raised box corner (`_lower_corners`) at tensor ``name``: a necessary filter, not a sufficient one.
    It fails where some input upstream through the forward is dense or ids over a growing dim, whose fresh draws
    overlap the last at CLT order (Model C). Where it passes (every tensor of a token LM; noise-channel ops such as
    dropout pass too), the update's coherence with later steps' rows is the stated `UPDATE_INPUT_ALIGNMENT`, with
    `FIXED_ID_LAW` and `ROW_MEMORY`."""
    stack, seen = [graph.tensors[name]], set()
    while stack:
        t = stack.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        if t.producer is not None:
            stack.extend(t.producer.inputs)
        elif t.encoding == DENSE or any(d.size.powers for d in t.dims):
            return False
    return True


def _lower_corners(derivation, kept: dict[str, Scale], recur: set[str], grown: dict[str, Scale | None],
                   a: Assumptions, forward: dict[str, Scale]) -> tuple[dict[str, Scale], dict[str, tuple[Stated, ...]]]:
    """Each kept box's lower corner at a state (`core.box_corner`): its init order, raised where ``recur``
    (`rows_recur`) to its change attained there (`solve.state`'s ``attained``), and what each raised one rests on
    (`RAISED_CORNER`; `attained_change_uncancelled` where the change's unattained part is not shown below it). The
    change is the accumulated update ``grown`` (each parameter's core-attained order) on the init weights, propagated
    at the state's ``forward`` (order bookkeeping, not the literal init forward)."""
    scales = {p: replace(s, mu=grown[p], grown=None) if p in grown else s for p, s in derivation.scales.items()}
    attained: dict[str, tuple[Scale, bool]] = {}
    state(derivation, scales, a, forward, layers=False, attained=attained)
    corners = {t: core.box_corner(t in recur, x, attained[t][0] if t in attained else None) for t, x in kept.items()}
    rests = {t: RAISED_CORNER + (() if attained[t][1] else
                                 (attained_change_uncancelled([(t, "a raised box corner")]),))
             for t, x in corners.items() if not x.le(kept[t])}
    return corners, rests


def _map_key(scales: dict | None) -> tuple | None:
    return None if scales is None else tuple((t, exact_key(v)) for t, v in scales.items())


def zero_gradient_steps(graph: Graph, optimizer, geometry) -> frozenset[str]:
    """The solver and its transient recurrence read the same first motions, including coupled steps."""
    return frozenset(p for p, param in graph.params.items()
                     if param.trainable and optimizer.moves_at_zero_gradient(param, geometry[p]))


def onset_of(derivation, strict: bool = True, *, optimizer=None) -> Onset:
    """Re-read the derivation's actual zero set and its optimizer's independent motions."""
    graph = derivation.graph
    optimizer = derivation.eps_sized if optimizer is None else optimizer
    stepping = zero_gradient_steps(graph, optimizer, param_geometry(graph)) if optimizer is not None else ()
    return onset(graph, zero_init_params(derivation), strict=strict, stepping=stepping)


def _full_steps(on: Onset, graph: Graph, optimizer, geometry, trained) -> frozenset[str]:
    """The time core can replace an absent gradient by mu only for a full normalized step."""
    full = frozenset(p for p in trained if optimizer.steps_at_zero_gradient(graph.params[p], geometry[p]))
    unsupported = sorted(p for p in trained if on.moved[p] != on.update[p] and p not in full)
    if unsupported:
        raise DerivationError(f"orders: decay moves {unsupported} before their loss gradient; need the order of "
                              "the decay-only step, not a full normalized update")
    return full


def _recurrence(derivation, optimizer, damping: bool, start: Callable[[], tuple], peak: dict[str, Scale],
                aligned: bool, raising: bool = True) -> Orders:
    """`orders`' recurrence from ``start()`` (`_start`); ``aligned`` false: every step's gradients and changes at the
    init-scale coherence (the alignment training builds never built). A gradient-linear step's lr is sized at the
    larger of its ``peak`` and its training-scale gradient (under `GradientScale.INIT` the over-step that hides is
    `INIT_SIZED_STEP`'s), any other step's at the training-scale one. Each step is the core's `round`; closed when
    a step leaves every decoded order and mark as it found it, cut at the round limit while still changing (not
    `Orders.converged`)."""
    graph = derivation.graph
    geometry = param_geometry(graph)
    trained = [p for p, r in derivation.params.items() if r.mu is not None]      # not frozen or untrained
    zero = zero_init_params(derivation)
    dormant = zero - set(trained)       # frozen zero-init: zero for good, never read at its stand-in growth
    on = onset_of(derivation, strict=False, optimizer=optimizer)
    stepping = _full_steps(on, graph, optimizer, geometry, trained)
    # the interval read (aligned only): each rule also read at its falling inputs' lower corners (`_lower_corners`:
    # init orders, none where exactly zero there, raised where rows recur); a box through which a stream diverges is
    # dropped, its input read at its upper order (`_falls_reads`)
    init = {t: v for t, v in init_forward(derivation).items() if v is not None} if aligned else {}
    kept = dict(init) if aligned else None
    low = dict(init) if aligned else None
    recur = {t for t in init if rows_recur(graph, t)}
    corners_at: dict[tuple, tuple] = {}         # `_lower_corners` by what it reads
    raised: dict[str, tuple[Stated, ...]] = {}      # this state's raised corners' premises
    edge: dict[str, frozenset[Stated]] = {}         # by input, what its box's reads state but a raise
    fell: dict[str, set[bool]] | None = {} if aligned else None
    dropped: dict[str, Stated] = {}
    scales = derivation.scales
    states: dict = {}       # `solve.state` by its exact inputs, with its falls: equal steps read one state

    def boxed_state(at_scales, a, forward, at_early=None, **kwargs):
        """`solve.state` under the boxes kept: a box with no finite state there is dropped, its input read at its upper
        order (N3), the reason stated. ``at_early``: the (zero, live) tensors of `_forward_at` at the earliest layer."""
        if at_early is not None:
            kwargs["forward_at"] = lambda b, held: _forward_at(derivation, kwargs["earliest"], b, *at_early, held,
                                                               checked=False)
        while True:
            token = rule_memo.token(a)      # kept with the entry: its id is in the key
            key = (rule_memo.scales_key(at_scales), rule_memo.scales_key(kwargs.get("earliest")), _map_key(forward),
                   _map_key(low), id(token), kwargs.get("layers", True), at_early)
            if key in states:
                _, found, falls = states[key]
                if fell is not None:
                    fell.clear()
                    fell.update((t, set(boxed)) for t, boxed in falls.items())
                break
            if fell is not None:
                fell.clear()        # this state's falls only, read against its own step's change
            try:
                found = state(derivation, at_scales, a, forward, low=low, fell=fell,
                              uniform=out.uniform_consumers, **kwargs)
                states[key] = token, found, {t: set(boxed) for t, boxed in (fell or {}).items()}
                break
            except BoxDiverges as error:
                if low is None or not error.tensors & low.keys():      # not a kept box's divergence
                    raise
                refused = NORMALISER_ATTAINED.refused_by(error, tuple(sorted(error.tensors)))
                for t in error.tensors:
                    low.pop(t, None)
                    kept.pop(t, None)
                    dropped[t] = refused
        for t, boxed in (fell or {}).items():
            change = out.delta[-1].get(t) if out.delta else None
            rests = _falls_reads(derivation, t, boxed, init.get(t), change, dropped)
            edge[t] = edge.get(t, frozenset()) | set(rests)
            if True in boxed and change is not None and t in raised:
                rests = (*rests, *raised[t])
                out.raised[t] = (*out.raised.get(t, ()), *raised[t])
            if t in out.raised:     # the raise's own premises: those its box's edge does not state
                out.raised[t] = tuple(s for s in dict.fromkeys(out.raised[t]) if s not in edge[t])
            if rests:
                out.interval_inputs[t] = tuple(dict.fromkeys((*out.interval_inputs.get(t, ()), *rests)))
                out.stated = tuple(dict.fromkeys((*out.stated, *rests)))
        return found
    read, shares, change, tensor_grad, training = start()
    eps_at = {p: _eps_at(derivation, optimizer, p, geometry[p], training[p], damping) for p in trained}
    sized = {p: training[p].max(peak[p]) if p in peak else training[p] for p in trained}
    prop = read.propagation or Propagation()

    def built_by(k: int, scale: GradientScale):
        """The assumptions for the changes made by steps 1 .. k."""
        dead = [(t, None) for t, j in on.grad.items() if j is None or j > k]
        return replace(read, gradient_scale=scale, propagation=Propagation((*prop.shares, *dead), prop.default))

    steady = {"grad": {p: training[p] for p in trained}, "update": {p: scales[p].mu for p in trained},
              "tensor_grad": tensor_grad, "delta": change}
    time = {p: core.TimeParam(_time_step(optimizer, graph.params[p], geometry[p], scales[p].mu, sized[p], eps_at[p]),
                              on.update[p], p in stepping, on.moved[p] if p in stepping else None)
            for p in trained}
    out = Orders([], [], [], [], steady, (TRANSIENT_PROPAGATION, *on.stated, *shares), time=time, onset=on,
                 uniform_consumers=set(derivation.strict_consumers))
    if aligned and (kinks := _singular_kinks(graph)):
        out.interval_inputs.update((t, (INIT_KINK_DENSITY,)) for t in kinks)
        out.stated = (*out.stated, INIT_KINK_DENSITY)
    readings = [(derivation.assumptions, GradientScale.TRAINING), (read, GradientScale.INIT)]
    if aligned:
        readings.append((read, GradientScale.TRAINING))
    for assumptions, scale in readings:
        regimes = provenance.backward_regimes_at(graph, assumptions, scales, scale, trained,
                                                 solve_axes=derivation.solve_axes)
        out.stated = regimes.added_to(out.stated)
    last = max((k for flags in (on.update, on.grad, on.change) for k in flags.values() if k is not None), default=1)
    fixed_start = max(1, last)
    round_limit = len(graph.tensors) + len(trained)
    prev = core.TimeState()         # after the step before; copy 0 the representative's, 1 the earliest layer's
    k = 1
    zero_init = [p for p in trained if p in zero]

    def at(sizes):
        return {p: replace(s, mu=sizes[p], grown=sizes[p]) if p in sizes else s for p, s in scales.items()}

    def copy(orders: core.Orders, c: int) -> dict[str, Scale | None]:
        return {p: orders.get((p, c)) for p in trained}

    while True:
        grown, early = copy(prev.grown, 0), copy(prev.grown, 1)
        now, now_early = at(grown), at(early)
        scale = GradientScale.TRAINING if aligned and k > 1 else GradientScale.INIT
        before = built_by(k - 1, scale)
        # the forward at theta_{k-1}, which reads a zero-init parameter's grown part only: what it grew so far (under
        # ``reading`` too: it changes how changes and gradients are read, not the forward)
        still_zero = {p for p in zero_init if grown[p] is None}
        nonzero = {t for t in graph.tensors if on.nonzero[t] is not None and on.nonzero[t] < k}
        plain = not dormant and all(grown[p] == scales[p].grown for p in zero_init)
        forward = derivation.forward if plain else _forward_at(derivation, now, before, still_zero | dormant, nonzero)
        if aligned and raising and k > 1 and recur & kept.keys():
            attained = {p: None if (p, 0) in prev.inflated else prev.attained.get((p, 0)) for p in trained}
            dead = frozenset(t for t, j in on.grad.items() if j is None or j > k - 1)
            key = (tuple(attained.items()), dead, tuple(kept))     # cached at the plain forward only: others vary
            corners = corners_at.get(key) if plain else None
            if corners is None:
                corners = _lower_corners(derivation, kept, recur, attained, built_by(k - 1, GradientScale.TRAINING),
                                         forward)
                if plain:
                    corners_at[key] = corners
            low.clear()
            low.update(corners[0])
            raised.clear()
            raised.update(corners[1])

        # the same state's forward at a block's earliest layer (`solve.earliest_layer`)
        at_early = None if plain and early == grown else (frozenset(still_zero | dormant), frozenset(nonzero))
        _, tensor_grad, grads, layers = boxed_state(now, before, forward, at_early, earliest=now_early)
        grads = {p: grads.get(p) if on.update[p] is not None and on.update[p] <= k else None for p in trained}
        # each copy steps at its own reading, damped where its eps binds: the representative's, the earliest one's
        if prev.inflated:
            out.uniform_consumers.clear()
        upper = _upper_reads(graph, {p for p, _ in prev.inflated}, trained)
        try:
            after = core.time_round(time, k, _copy_readings(grads, layers), upper["grad"], prev)
        except core.TimeOverstep as error:      # before the state it would step to, which the rules may refuse
            raise _overstep(error.updates, grads, steady["update"]) from None
        except core.CoreError as error:
            raise DerivationError(f"orders: the verified core refused the onset recurrence at step {k}: {error}") from None
        if after is core.UNKNOWN:
            raise DerivationError(f"orders: the onset recurrence is stepped {core.NOT_BUILT}")
        update, update_early = copy(after.update, 0), copy(after.update, 1)
        moved_upper = _upper_reads(graph, {p for p, _ in after.inflated}, trained)
        out.upper.append({"grad": upper["grad"], "tensor_grad": upper["tensor_grad"], "delta": moved_upper["delta"],
                          "update": frozenset(p for p, _ in after.bounded)})
        step = {p: replace(s, mu=update[p], grown=grown[p]) if p in grown else s for p, s in scales.items()}
        changed = GradientScale.TRAINING if aligned else GradientScale.INIT
        change = boxed_state(step, built_by(k, changed), forward, layers=False)[0]
        out.grad.append(grads)
        out.layer_grad.append({p: found for p, found in layers.items() if grads.get(p) is not None})
        out.update.append({p: mono_max(m for m in (update[p], update_early[p]) if m is not None) for p in trained})
        out.tensor_grad.append({t: v if on.grad[t] is not None and on.grad[t] <= k else None
                                for t, v in tensor_grad.items()})
        out.delta.append({t: v if on.change[t] is not None and on.change[t] <= k else None for t, v in change.items()})
        if k > fixed_start:
            if after == prev:       # step k + 1 reads the state step k read
                return out
            # integer slopes stabilise within one round per quantity (Bellman-Ford, no positive cycle); a fractional
            # slope may converge only geometrically: at no fixed step
            if k >= fixed_start + round_limit:
                out.converged = False
                return out
        prev = after
        k += 1
