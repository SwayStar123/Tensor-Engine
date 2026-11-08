"""Onset ("Theta(1) from step k"): which tensors, gradients and updates are identically zero at each step, and
(`orders`) their width orders step by step until they reach the derivation's steady orders.

A structural-zero analysis over the graph with one small rule per primitive (`Primitive.forward_zero`,
`backward_zero`, `changes`), given the zero-initialised parameters. A parameter's update at step k is nonzero iff its
gradient at theta_{k-1} is (every update transform has T(g) = 0 iff g = 0: the pairing claims; weight decay keeps 0 at
0). A parameter whose gradient is zero at the analysis's fixed point never moves: an exact saddle
(zero_gradient_fixed_point), reported as `DegenerateInit` (`solve.derive` rejects it), not as a rate; so is a selection
whose ranking is zero or copied along the ranked dim at init (every position ties). Generically: a sum
of structurally nonzero terms is nonzero (analyticity makes exact cancellation non-generic).

Floats: a zero that is a product with an exact zero is exact in IEEE arithmetic under any rounding or summation order
while every value is finite and no eps vanishes in the state dtype (`compounding.vanishes`); a zero by cancellation
(`cancelled`) or identical copies (`copies.computed`) holds only in exact arithmetic (`assumptions.EXACT_CANCELLATION`).

Activations declare phi(0) == 0 and phi'(0) == 0 (`activations.Activation`); a function traced as a composition is
analysed as one (`activations.SHIFTED`). Used by `solve.derive` (kept free of the LP machinery, see `nondegeneracy`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Callable, Collection, Iterable, NamedTuple

from . import provenance, rules
from .assumptions import EXACT_COPIES, ZERO_PRODUCTS, GradientScale, Propagation, Stated
from .exponents import Mono, mono_max, ray_label, witness
from .graph import Graph, Op
from .param_geometry import param_geometry
from .primitives import of
from .primitives.base import ANY, LOCAL, PARAM, passes
from .solve import DerivationError, state


class DegenerateInit(DerivationError):
    """An exact degeneracy at init: some parameters never receive a nonzero gradient (an exact saddle), or a selection's
    ranking is identically zero or identical copies along the ranked dim, so every position ties (`Onset.tied`,
    `Onset.copied`)."""


TRANSIENT_PROPAGATION = Stated(
    "steady-state transient propagation",
    "Transient orders approximate each nonzero gradient path's propagation share by its steady-state share; "
    "structural zeros are computed exactly.",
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
    out: dict[str, list[Op]] = {}
    for op in graph.ops:
        if of(op).stream_role == "update":
            out.setdefault(Graph.stream_of(op.output).name, []).append(op)
    return out


def forward_sweep(graph: Graph, rule, start: Callable[[str], bool], combine) -> dict[str, bool]:
    """A forward sweep of ``rule`` (op -> flag) over the graph. A stream start stands for the stream at a
    typical layer, which also carries the outputs of earlier blocks' residual adds: iterate to the fixed point,
    ``combine(input flag, residual-output flags)``."""
    residuals = _stream_ops(graph)
    flags: dict[str, bool] = {t.name: start(t.name) for t in graph.tensors.values() if t.producer is None}
    previous: dict[str, bool] = {}
    for _ in range(len(graph.ops) + 2):
        for op in graph.ops:
            value = rule(op, flags)
            if of(op).stream_role == "start" and previous:
                stream_ops = residuals.get(op.output.name, ())
                value = combine(value, previous, op, stream_ops)
            flags[op.output.name] = value
        if flags == previous:
            return flags
        previous = dict(flags)
    raise RuntimeError("onset: stream fixed point not reached")


def _zeros(graph: Graph, pzero: dict[str, bool]) -> dict[str, bool]:
    """Tensor zero flags with these parameter zero flags."""
    def rule(op, z):
        return of(op).forward_zero(op, [z[t.name] for t in op.inputs], pzero[op.param.name] if op.param else None)
    return forward_sweep(
        graph, rule, lambda name: False,
        lambda x, previous, start, ops: x and all(previous[r.output.name] for r in ops))


def _zero_sources(graph: Graph, zero: frozenset[str]) -> dict[str, frozenset[str]]:
    """By tensor name, the ``zero`` parameters it is computed from (through a stream's earlier blocks too)."""
    def rule(op, sources):
        own = {op.param.name} & zero if op.param else set()
        return frozenset().union(own, *(sources[t.name] for t in op.inputs))
    return forward_sweep(graph, rule, lambda name: frozenset(),
                         lambda x, previous, start, ops: x.union(*(previous[r.output.name] for r in ops)))


def _copies(graph: Graph) -> dict[str, frozenset[str]]:
    """The dim names along which each tensor's slices are identical in the *first* block of a stream (one forward pass: a
    stream start sees only its input, not yet the residual outputs of earlier blocks, which `_sweep` feeds back for the
    typical layer): copies come from `expand` (`Primitive.copy_axes`) and flow through equivariant ops and
    exact-column-sum mixings (`Primitive.copy_flow`); a parameter indexed by the axis, or a write that differs between
    the copies, ends them."""
    from .copies import exact_axes
    return exact_axes(graph)


def _init_blocks(graph: Graph, pzero: dict[str, bool]) -> tuple[dict[str, bool], dict[str, frozenset[str]]]:
    """Whether each tensor is identically zero at init (``pzero`` parameters zero) at *some* depth, and the dim names
    along which its slices are identical at some depth (a zero tensor along all, else `Primitive.copy_flow`): block by
    block, each stream start reading what its last update wrote, until the starts repeat. Any one depth's tie refuses."""
    last = {name: ops[-1].output.name for name, ops in _stream_ops(graph).items()}
    zero = {t.name: False for t in graph.tensors.values() if t.producer is None}
    ever_zero, ever_copies = dict(zero), {name: frozenset() for name in zero}
    starts: dict[str, tuple[bool, frozenset[str]]] = {}
    seen = []
    while starts not in seen:
        seen.append(starts)
        copies: dict[str, frozenset[str]] = {name: frozenset() for name in zero}
        for op in graph.ops:
            out = op.output.name
            if out in starts:
                zero[out], copies[out] = starts[out]
            else:
                zero[out] = of(op).forward_zero(op, [zero[t.name] for t in op.inputs],
                                                pzero[op.param.name] if op.param else None)
                copies[out] = (frozenset(d.name for d in op.output.dims) if zero[out] else
                               of(op).copy_flow(op, [copies[t.name] for t in op.inputs]))
            ever_zero[out] = ever_zero.get(out, False) or zero[out]
            ever_copies[out] = ever_copies.get(out, frozenset()) | copies[out]
        starts = {name: (zero[written], copies[written]) for name, written in last.items()}
    return ever_zero, ever_copies


def invariant_params(graph: Graph, copies: dict[str, frozenset[str]] | None = None,
                     zero: Iterable[str] = (), finite: bool = False) -> frozenset[str]:
    """Parameters whose gradient is identically zero (in exact arithmetic: `assumptions.LOSS_INVARIANT_PARAMETER`): a
    reverse sweep of the ops' invariances (`Primitive.operand_invariances`), a parameter being invariant (`ANY`) if every
    use of it is. ``copies``: the dims along which each tensor's slices are identical (`_copies`), at which some
    invariances hold only; default none, the invariances of every block at every step (e.g. a position-constant bias on
    a softmax's keys). ``zero``: as `onset`'s, for `eps_dominated`. ``finite``: only those the loss ignores whatever
    their values (none of their uses only locally invariant, `LOCAL`)."""
    return frozenset(invariant_reliance(graph, copies, zero, finite))


def invariant_reliance(graph: Graph, copies: dict[str, frozenset[str]] | None = None,
                       zero: Iterable[str] = (), finite: bool = False) -> dict[str, tuple[Stated, ...]]:
    """`invariant_params` with the assumptions each one's invariance rests on (the ops' `Rescaling.stated`, e.g. a
    norm's eps dominance for a gain before it)."""
    found = invariances(graph, copies, eps_dominated(graph, zero), finite)
    return {p: tuple(found.reliance[p]) for p, flag in found.null.items() if flag}


def eps_dominated(graph: Graph, zero: Iterable[str] = ()) -> tuple[str, ...]:
    """The outputs of the ops whose input is zero at init (`zero_params`), so that a normaliser's eps sets them
    (`Primitive.eps_dominated`)."""
    z = _zeros(graph, dict.fromkeys(graph.params, False) | dict.fromkeys(zero_params(graph, zero), True))
    return tuple(op.output.name for op in graph.ops if of(op).eps_dominated(op, [z[t.name] for t in op.inputs]))


class Invariances(NamedTuple):
    """`invariances`' result."""
    kinds: dict[str, frozenset]                 # per tensor, its invariance kinds
    null: dict[str, bool]                       # per parameter, whether the loss ignores its complete gradient
    null_uses: frozenset[str]                   # the outputs of the parameter uses structurally zero on their own
    reliance: dict[str, dict[Stated, None]]     # per parameter, the assumptions its invariance rests on


def invariances(graph: Graph, copies: dict[str, frozenset[str]] | None = None,
                dominated: Collection[str] = (), finite: bool = False) -> Invariances:
    """The reverse sweep of `invariant_params` (`Primitive.operand_invariances`); a parameter's reliance is what is
    stated on the slots whose invariance an op derived. ``copies`` maps tensor names to the axes they are copied along
    (default none); an op whose output is in ``dominated`` (`eps_dominated`) has none of its own invariances, which need
    its normalising moment above its eps; ``finite``: as `invariant_params`'."""
    copies = copies or {}
    uses: dict[str, list[frozenset]] = {t.name: [] for t in graph.tensors.values()}
    for t in graph.loss_inputs:
        uses[t.name].append(frozenset())
    kinds_of: dict[str, frozenset] = {}
    null: dict[str, bool] = {}
    null_uses: set[str] = set()
    relies: dict[str, dict[Stated, None]] = {t.name: {} for t in graph.tensors.values()}
    reliance: dict[str, dict[Stated, None]] = {}
    for op in reversed(graph.ops):
        out = _joined(uses[op.output.name])
        kinds_of[op.output.name] = out
        operands, own = (
            [of(op).operand_invariances(op, o, [copies.get(t.name, frozenset()) for t in op.inputs])
             if op.output.name not in dominated else [passes(o)] * (len(op.inputs) + (op.param is not None))
             for o in (out, frozenset())])
        stated = of(op).rescaling(op).stated
        slots = [*range(len(op.inputs)), *([PARAM] if op.param is not None else [])]
        # a slot inherits the output's reliance where the output's invariance changed what the op derived for it
        reads = [{**(relies[op.output.name] if kinds != base else {}),
                  **dict.fromkeys(stated.get(slot, ()) if kinds - passes(out) else ())}
                 for slot, kinds, base in zip(slots, operands, own)]
        for t, kinds, read in zip(op.inputs, operands, reads):
            uses[t.name].append(kinds)
            relies[t.name] |= read
        if op.param is not None:
            invariant = ANY in operands[len(op.inputs)] and not (finite and LOCAL in operands[len(op.inputs)])
            null[op.param.name] = null.get(op.param.name, True) and invariant
            reliance.setdefault(op.param.name, {}).update(reads[-1])
            if invariant:
                null_uses.add(op.output.name)
    for name, kinds in uses.items():
        kinds_of.setdefault(name, _joined(kinds))
    return Invariances(kinds_of, null, frozenset(null_uses), reliance)


def _joined(kinds: list[frozenset]) -> frozenset:
    """A tensor's invariances from its uses': those of every use, `LOCAL` if any use's is only local."""
    if not kinds:
        return frozenset()
    every = frozenset.intersection(*kinds)
    return every | frozenset.union(*kinds) & {LOCAL} if ANY in every else every


def first_block_null(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """Parameters whose gradient is identically zero in the first block of their stream (and not in every block) by copy
    symmetry: the stream starts as identical copies, a normalising consumer ignores a weighted read's scalar, so the
    read and mixing gates are not seen by the loss (`invariant_params` at the first block's copies). Later blocks read
    streams the first write made distinct. A cancellation (`cancelled`): in floats a rounding residue."""
    return cancelled(graph, zero) - invariant_params(graph, zero=zero)


def cancelled(graph: Graph, zero: Iterable[str] = ()) -> frozenset[str]:
    """Parameters whose gradient is zero by a cancellation, not a product with an exact zero: the loss's invariance,
    at the first block's copies included (`invariant_params`, `first_block_null`)."""
    return invariant_params(graph, _copies(graph), zero)


def _live_gradients(graph: Graph, z: dict[str, bool], pzero: dict[str, bool],
                    null: frozenset[str] = frozenset()) -> tuple[set[str], dict[str, bool]]:
    """Parameters whose loss gradient is not identically zero (a shared parameter: any use; not a ``null`` one, whose
    gradient is zero by invariance), and the zero flags of every tensor's loss gradient."""
    gzero = {t: True for t in graph.tensors}
    for t in graph.loss_inputs:             # d(cross-entropy)/d(logits) = p - onehot, never zero
        gzero[t.name] = False
    live = set()
    for op in reversed(graph.ops):
        if gzero[op.output.name]:
            continue
        flags, param_zero = of(op).backward_zero(op, [z[t.name] for t in op.inputs],
                                                 pzero[op.param.name] if op.param else None)
        for t, flag in zip(op.inputs, flags):
            gzero[t.name] = gzero[t.name] and flag
        if op.param is not None and param_zero is False and op.param.name not in null:
            live.add(op.param.name)
    return live, gzero


@dataclass
class Onset:
    """Structural onset of every parameter's update and every tensor's change.

    Steps are optimizer steps k = 1, 2, ...: step k uses the gradient at theta_{k-1} and produces theta_k
    (theta_0 = init). ``update[p]``: the first k whose update of p is nonzero (it stays nonzero after: liveness
    only grows). ``nonzero[x]``: the first index j with x(theta_j) not identically zero (0: at init), for
    parameters and tensors. ``change[t]``: the first k with t(theta_k) - t(theta_{k-1}) not identically zero.
    ``grad[t]``: the first k with a tensor loss gradient (taken at theta_{k-1}) not identically zero.
    None: never (exactly, not "within a horizon": the analysis runs to its fixed point)."""
    zero: frozenset[str]
    update: dict[str, int | None]
    nonzero: dict[str, int | None]
    change: dict[str, int | None]
    grad: dict[str, int | None] = field(default_factory=dict)
    unused: list[str] = field(default_factory=list)   # parameters the loss does not depend on at all (or is invariant to)
    # norms whose input is identically zero at init: their output and Jacobian (gain / sqrt(eps)) are set by eps,
    # so they pass gradients here, but the unit-output lower bound (rms_norm_output_lower: eps <= ms) fails
    eps_dominated: list[str] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)   # never updated by design (`Param.trainable`)
    # parameters whose gradient is identically zero in the first block of their stream, at every step, because the stream
    # starts as identical copies (`first_block_null`); the later blocks' copies of them are live
    first_block_null: frozenset[str] = frozenset()
    # re-selecting ops (`rules.reselects`) whose ranking tensor is identically zero at init in some block
    # (`_init_blocks`), each with the zero parameters it is computed from: every position ties there, the margin is 0
    # surely (p22 eq. 38 fails at that query)
    tied: dict[str, list[str]] = field(default_factory=dict)
    # the other re-selecting ops whose ranking tensor is identical copies at init along the dim it ranks (its last) at
    # some query (`_init_blocks`, any block's; e.g. one score broadcast to every member), with that dim: it ties there
    copied: dict[str, str] = field(default_factory=dict)

    @property
    def never(self) -> list[str]:
        """Trained parameters that affect the loss but never move: the init is an exact saddle for them."""
        return sorted(p for p, k in self.update.items() if k is None and p not in self.unused and p not in self.frozen)

    def check(self) -> "Onset":
        if self.never:
            raise DegenerateInit(
                f"zero-initialised parameters {sorted(self.zero)} make the gradient of {self.never} identically "
                "zero at every step (an exact saddle: e.g. two consecutive zero matrices with zero biases), exactly "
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
                "at init, e.g. b = 0), so the selection sits on its boundary (margin 0, p22 eq. 38) and is "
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


def onset(graph: Graph, zero: Iterable[str] = (), strict: bool = True) -> Onset:
    """Structural onset analysis, with the parameters `zero_params` zero at init. ``strict``: raise `DegenerateInit` on
    an exact saddle (else it is listed in ``Onset.never``)."""
    zero = zero_params(graph, zero)
    nonzero: dict[str, int | None] = {p: None if p in zero else 0 for p in graph.params}
    update: dict[str, int | None] = {}
    grad: dict[str, int | None] = {t: None for t in graph.tensors}
    null = invariant_params(graph, zero=zero)
    first_null = invariant_params(graph, _copies(graph), zero) - null
    states = []                                     # (param zero flags, tensor zero flags) at theta_j
    j = 0
    while True:
        pzero = {p: nonzero[p] is None or nonzero[p] > j for p in graph.params}
        z = _zeros(graph, pzero)
        states.append((pzero, z))
        new = False
        live, gzero = _live_gradients(graph, z, pzero, null)
        for t, is_zero in gzero.items():
            if not is_zero and grad[t] is None:
                grad[t] = j + 1
        for p in live:
            if p not in update and graph.params[p].trainable:
                update[p], new = j + 1, True
                if nonzero[p] is None:
                    nonzero[p] = j + 1
        if not new:
            break
        j += 1
    states.append(states[-1])                       # nothing new after the fixed point
    for t in graph.tensors.values():
        nonzero[t.name] = next((i for i, (_, z) in enumerate(states) if not z[t.name]), None)
    change: dict[str, int | None] = {t: None for t in graph.tensors}
    for k in range(1, len(states)):
        (pz0, z0), (_, z1) = states[k - 1], states[k]
        moved = {p for p, s in update.items() if s <= k}

        def rule(op, d, z0=z0, z1=z1, pz0=pz0, moved=moved):
            p = op.param.name if op.param else None
            return of(op).changes(op, [d[t.name] for t in op.inputs], [z0[t.name] for t in op.inputs],
                                  [z1[t.name] for t in op.inputs], p in moved, pz0[p] if p else None)
        flags = forward_sweep(
            graph, rule, lambda name: False,
            lambda x, previous, start, ops: x or any(previous[r.output.name] for r in ops))
        for t, flag in flags.items():
            if flag and change[t] is None:
                change[t] = k
    used, _ = _live_gradients(graph, {t: False for t in graph.tensors}, {p: False for p in graph.params}, null)
    rankings = {op.output.name: rules.ranking_tensor(rules.ranked(op)) for op in graph.ops if rules.reselects(op)}
    zeros, copies = _init_blocks(graph, states[0][0]) if rankings else ({}, {})
    sources = _zero_sources(graph, zero) if any(zeros[t.name] for t in rankings.values()) else {}
    tied = {op: sorted(sources[t.name]) for op, t in rankings.items() if zeros[t.name]}
    copied = {op: t.dims[-1].name for op, t in rankings.items()
              if op not in tied and t.dims[-1].name in copies[t.name]}
    result = Onset(zero, {p: update.get(p) for p in graph.params}, nonzero, change, grad,
                   sorted(set(graph.params) - used), list(eps_dominated(graph, zero)),
                   sorted(p for p, prm in graph.params.items() if not prm.trainable), first_null, tied, copied)
    return result.check() if strict else result


@dataclass
class Orders:
    """Transient orders; list index k - 1 holds step k, and the last step is the fixed point."""
    grad: list[dict[str, Mono | None]]
    update: list[dict[str, Mono | None]]
    tensor_grad: list[dict[str, Mono | None]]
    delta: list[dict[str, Mono | None]]
    steady: dict[str, dict[str, Mono | None]]
    stated: tuple[Stated, ...]

    def at(self, quantity: str, name: str, k: int) -> Mono | None:
        """The order of ``quantity`` of ``name`` at step k >= 1 (past the fixed point, the fixed point's)."""
        steps = getattr(self, quantity)
        if k < 1 or name not in steps[0]:
            raise ValueError(f"no step {k} of {quantity} {name}")
        return steps[min(k, len(steps)) - 1][name]

    def first(self, quantity: str, name: str) -> int | None:
        """The first step from which ``quantity`` of ``name`` has its steady order; None: at no fixed step (exactly zero
        for good, or a deficit that closes only after a number of steps growing with the width)."""
        steps, claim = getattr(self, quantity), self.steady[quantity][name]
        if steps[-1][name] != claim:
            return None
        k = len(steps)
        while k > 1 and steps[k - 2][name] == claim:
            k -= 1
        return k

def _step_order(optimizer, param, geometry, mu: Mono, g: Mono | None, training: Mono, peak: Mono,
                damping: bool) -> Mono | None:
    if g is None:
        return None
    degree = optimizer.noise_powers(param, geometry)[0]
    damped = optimizer.below_damping_degree(param, geometry)
    # Below the training-scale damping, measure the transform's stated homogeneity from that scale.
    if damping and damped is not None and g != g.max(training):
        return mu + (g - g.max(training)) * damped
    return mu + (g - peak) * degree


def orders(derivation, optimizer, damping: bool = True) -> Orders:
    """Stepwise orders through the fixed point; ``damping`` places eps at the training gradient's scale."""
    graph = derivation.graph
    geometry = param_geometry(graph)
    trained = [p for p, r in derivation.params.items() if r.param.trainable]      # not those the loss ignores
    on = onset(graph, [p for p in trained if derivation.params[p].sigma is None], strict=False)
    scales, a = derivation.scales, derivation.assumptions
    prop = a.propagation or Propagation()

    def built_by(k: int, scale: GradientScale):
        """The assumptions for the changes made by steps 1 .. k."""
        dead = [(t, None) for t, j in on.grad.items() if j is None or j > k]
        return replace(a, gradient_scale=scale, propagation=Propagation((*prop.shares, *dead), prop.default))

    change, tensor_grad, training = state(derivation, scales, replace(a, gradient_scale=GradientScale.TRAINING))
    at_init = state(derivation, scales, replace(a, gradient_scale=GradientScale.INIT))[2]
    steady = {"grad": {p: training[p] for p in trained}, "update": {p: scales[p].mu for p in trained},
              "tensor_grad": tensor_grad, "delta": change}
    out = Orders([], [], [], [], steady, (TRANSIENT_PROPAGATION,))
    last = max((k for flags in (on.update, on.grad, on.change) for k in flags.values() if k is not None), default=1)
    fixed_start = max(1, last)
    round_limit = len(graph.tensors) + len(trained)
    grown: dict[str, Mono | None] = {p: None for p in trained}
    k = 1
    while True:
        now = {p: replace(s, mu=grown[p], grown=grown[p]) if p in grown else s for p, s in scales.items()}
        scale = GradientScale.INIT if k == 1 else GradientScale.TRAINING
        _, tensor_grad, grads = state(derivation, now, built_by(k - 1, scale))
        grads = {p: grads.get(p) if on.update[p] is not None and on.update[p] <= k else None for p in trained}
        update = {p: _step_order(optimizer, graph.params[p], geometry[p], scales[p].mu, grads[p], training[p],
                                 training[p].max(at_init[p]), damping) for p in trained}
        step = {p: replace(s, mu=update[p], grown=grown[p]) if p in grown else s for p, s in scales.items()}
        change = state(derivation, step, built_by(k, GradientScale.TRAINING))[0]
        out.grad.append(grads)
        out.update.append(update)
        out.tensor_grad.append({t: v if on.grad[t] is not None and on.grad[t] <= k else None
                                for t, v in tensor_grad.items()})
        out.delta.append({t: v if on.change[t] is not None and on.change[t] <= k else None for t, v in change.items()})
        after = {p: mono_max(m for m in (grown[p], update[p]) if m is not None) for p in trained}
        for p, value in after.items():
            bound = steady["update"][p]
            if value is not None and bound is not None and not value.le(bound):
                raise RuntimeError(
                    f"orders: transient update order for parameter {p} exceeds its steady bound "
                    f"on the ray {ray_label(witness(value, bound))}: {value} > {bound}"
                )
        if k > fixed_start:
            if after == grown:                        # step k + 1 reads the state step k read
                return out
            # Bellman-Ford stabilises within one round per quantity unless the finite max-plus graph has a positive cycle.
            if k >= fixed_start + round_limit:
                changing = [f"update {p}" for p in trained if after[p] != grown[p]]
                raise RuntimeError(
                    f"orders: max-plus recurrence did not reach a fixed point within {round_limit} rounds; "
                    f"changing quantities: {', '.join(changing)}"
                )
        grown = after
        k += 1
