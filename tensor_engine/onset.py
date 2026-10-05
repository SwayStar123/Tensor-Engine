"""Onset ("Theta(1) from step k"): which tensors, gradients and updates are identically zero at each step.

A structural-zero analysis over the graph with one small rule per primitive (`Primitive.forward_zero`,
`backward_zero`, `changes`), given the zero-initialised parameters. A parameter's update at optimizer step k
(theta_{k-1} -> theta_k) is nonzero iff its gradient at theta_{k-1} is, for every update transform with T(g) = 0 iff g = 0 (the pairing claims);
weight decay keeps 0 at 0. A parameter whose gradient is identically zero at the fixed point of this analysis never
moves: an exact saddle (zero_gradient_fixed_point), reported as `DegenerateInit` (`solve.derive` rejects it), not as
a rate. "Generically" means: a sum of structurally nonzero terms is taken to be nonzero (no exact cancellation at the
actual constants; analyticity makes cancellation non-generic).

Activations: phi(0) == 0 and phi'(0) == 0 are declared per activation (`activations.Activation`), checked against
the executed functions. A function the frontend traces as a composition is analysed as that composition (cos as an
offset by pi/2 then sin, `activations.SHIFTED`).

Used by `solve.derive` (kept free of the LP / witness machinery, see `nondegeneracy`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from .graph import Graph, Op
from .primitives import of
from .solve import DerivationError


class DegenerateInit(DerivationError):
    """Some parameters never receive a nonzero gradient: the initialisation is an exact saddle for them."""


def _stream_ops(graph: Graph) -> dict[str, list[Op]]:
    """The ops updating each stream (by the stream-start tensor's name)."""
    out: dict[str, list[Op]] = {}
    for op in graph.ops:
        if of(op).stream_role == "update":
            out.setdefault(Graph.stream_of(op.output).name, []).append(op)
    return out


def _sweep(graph: Graph, rule, start: Callable[[str], bool], combine) -> dict[str, bool]:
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
                value = combine(value, [previous[r.output.name] for r in residuals.get(op.output.name, ())])
            flags[op.output.name] = value
        if flags == previous:
            return flags
        previous = dict(flags)
    raise RuntimeError("onset: stream fixed point not reached")


def _zeros(graph: Graph, pzero: dict[str, bool]) -> dict[str, bool]:
    """Tensor zero flags with these parameter zero flags."""
    def rule(op, z):
        return of(op).forward_zero(op, [z[t.name] for t in op.inputs], pzero[op.param.name] if op.param else None)
    return _sweep(graph, rule, lambda name: False, lambda x, rs: x and all(rs))


def _null_params(graph: Graph) -> frozenset[str]:
    """Parameters the loss is invariant to, whatever their values: an additive shift of a tensor that the loss does not
    see (`Primitive.null_shifts`: the same bias at every position added to the keys of a softmax, which only shifts every
    score of a query by one constant, softmax shift invariance). A reverse sweep: a tensor's invariance is the one every
    consumer (each input slot) agrees on; a parameter is null if every use of it adds such a shift."""
    kind: dict[str, str | None] = {t.name: None for t in graph.tensors.values()}
    uses: dict[str, list[str | None]] = {t.name: [] for t in graph.tensors.values()}
    null: dict[str, bool] = {}
    for op in reversed(graph.ops):
        out = kind[op.output.name]
        shifts = of(op).null_shifts(op, out)
        for t, k in zip(op.inputs, shifts):
            uses[t.name].append(k)
        for t in op.inputs:
            ks = uses[t.name]
            kind[t.name] = ks[0] if ks and ks[0] is not None and all(k == ks[0] for k in ks) else None
        if op.param is not None:
            null[op.param.name] = null.get(op.param.name, True) and of(op).null_param(op, out)
    return frozenset(p for p, flag in null.items() if flag)


def _copies(graph: Graph) -> dict[str, frozenset[str]]:
    """The dim names along which each tensor's slices are identical in the *first* block of a stream (one forward pass: a
    stream start sees only its input, not yet the residual outputs of earlier blocks, which `_sweep` feeds back for the
    typical layer): copies come from `expand` (`Primitive.copy_axes`) and flow through equivariant ops and
    doubly-stochastic mixings (`Primitive.copy_flow`); a parameter indexed by the axis, or a write that differs between
    the copies, ends them."""
    copies: dict[str, frozenset[str]] = {t.name: frozenset() for t in graph.tensors.values()}
    for op in graph.ops:
        copies[op.output.name] = of(op).copy_flow(op, [copies[t.name] for t in op.inputs])
    return copies


def first_block_null(graph: Graph) -> frozenset[str]:
    """Parameters whose gradient is identically zero in the first block of their stream, by copy symmetry: the stream
    starts as identical copies, a weighted read of them is (the weights' sum) x, and a normalising consumer ignores that
    scalar, so the weights, and everything that only makes them (the read gates, and the mixing gates through a
    doubly-stochastic mixing of identical streams), are not seen by the loss (`Primitive.free_inputs`). A reverse sweep:
    a tensor is free when every consumer says so for its slot (an op whose output is free frees all its inputs and its
    parameter); it is read up to scale when every consumer is scale-invariant (`Primitive.scale_invariant`).
    Exact at every step while the copies persist, which the first block's do (its input is the embedding's copies, whatever
    the parameters); later blocks read streams the first write made distinct, so they are not in this set."""
    copies = _copies(graph)
    free: dict[str, bool] = {}
    scale_only: dict[str, bool] = {}
    uses: dict[str, list[bool]] = {t.name: [] for t in graph.tensors.values()}
    scale_uses: dict[str, list[bool]] = {t.name: [] for t in graph.tensors.values()}
    null: dict[str, bool] = {}
    for op in reversed(graph.ops):
        out = op.output.name
        free[out] = bool(uses[out]) and all(uses[out])
        scale_only[out] = bool(scale_uses[out]) and all(scale_uses[out])
        primitive = of(op)
        flags = [free[out]] * len(op.inputs) if free[out] else primitive.free_inputs(
            op, scale_only[out], [copies[t.name] for t in op.inputs])
        invariant = primitive.scale_invariant(op)
        for i, (t, flag) in enumerate(zip(op.inputs, flags)):
            uses[t.name].append(flag)
            scale_uses[t.name].append(i in invariant)
        if op.param is not None:
            null[op.param.name] = null.get(op.param.name, True) and free[out]
    return frozenset(p for p, flag in null.items() if flag)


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
    ``grad[t]``: the first k whose update uses a loss gradient of t (taken at theta_{k-1}) not identically zero.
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

    @property
    def never(self) -> list[str]:
        """Trained parameters that affect the loss but never move: the init is an exact saddle for them."""
        return sorted(p for p, k in self.update.items() if k is None and p not in self.unused and p not in self.frozen)

    def check(self) -> "Onset":
        if self.never:
            raise DegenerateInit(
                f"zero-initialised parameters {sorted(self.zero)} make the gradient of {self.never} identically "
                "zero at every step (an exact saddle: e.g. two consecutive zero matrices with zero biases). "
                "No rate is derived for them; change the init.")
        return self


def onset(graph: Graph, zero: Iterable[str] = (), strict: bool = True) -> Onset:
    """Structural onset analysis. Zero-initialised parameters: the graph's ``zero_init`` ones plus ``zero``
    (as ``derive(init={name: "zero"})``); a pretrained one (`Param.pretrained`) is not zero, it carries what training
    added. ``strict``: raise `DegenerateInit` on an exact saddle (else it is listed in ``Onset.never``)."""
    zero = frozenset(zero) | {p for p, prm in graph.params.items() if prm.zero_init and not prm.pretrained}
    unknown = zero - set(graph.params)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    nonzero: dict[str, int | None] = {p: None if p in zero else 0 for p in graph.params}
    update: dict[str, int | None] = {}
    grad: dict[str, int | None] = {t: None for t in graph.tensors}
    null = _null_params(graph)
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
        flags = _sweep(graph, rule, lambda name: False, lambda x, rs: x or any(rs))
        for t, flag in flags.items():
            if flag and change[t] is None:
                change[t] = k
    used, _ = _live_gradients(graph, {t: False for t in graph.tensors}, {p: False for p in graph.params}, null)
    init_zero = states[0][1]
    eps_dominated = [op.output.name for op in graph.ops
                     if of(op).eps_dominated(op, [init_zero[t.name] for t in op.inputs])]
    result = Onset(zero, {p: update.get(p) for p in graph.params}, nonzero, change, grad,
                   sorted(set(graph.params) - used), eps_dominated,
                   sorted(p for p, prm in graph.params.items() if not prm.trainable), first_block_null(graph))
    return result.check() if strict else result
