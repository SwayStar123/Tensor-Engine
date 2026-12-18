"""A tensor's gradient through the entrywise ops reading it: the sum of its paths, which can cancel where it vanishes.

u's cone: the fixed scalar functions (`Primitive.scalar_function`; no parameter or stream role) after u reading only
u or cone tensors, or affine ones (`Primitive.affine`) reading some. Each exit e (read outside the cone) sends u
d_e(u) g_e, d_e its executed pullback through the cone, so the cone sends u their sum, not its paths' max (the KL's
d/du (1 + u - e^u) = 1 - e^u). Where u vanishes, d_e(u) ~ u^k at d_e's first nonzero coefficient at 0, composed
exactly from the primitives' `jet` rules (`jets`). A cone of two paths whose order no rule derives keeps the max, an
upper bound (`UNCANCELLED_PATHS`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import core, rule_memo
from .assumptions import Stated
from .exponents import ONE
from .graph import Graph, Op, Tensor
from .jets import Jet
from .primitives import of

UNCANCELLED_PATHS = Stated(
    "uncancelled entrywise paths",
    "a tensor read by entrywise ops on two or more paths that meet again (`entrywise_cones`) whose sum the backward "
    "sweep does not read (no primitive's exact expansion derives it, or the sweep sums the tensor's reads otherwise: "
    "over a stack's blocks, at some positions only): its gradient through them is their max, an upper bound where they "
    "cancel")


@dataclass(frozen=True)
class Cone:
    """``source``'s cone: its direct reads by cone ops, and each exit's order k (d_e(u) ~ u^k at u -> 0)."""
    source: Tensor
    reads: frozenset[tuple[int, int]]     # (id(op), input index)
    orders: dict[Tensor, int]


def cones(graph: Graph) -> tuple[dict[Tensor, Cone], tuple[Tensor, ...]]:
    """The cones where two paths meet (a chain's ops read their own forward scales): those whose orders are derived,
    every exit read outside the cone only, and the sources of the others."""
    if not core.available():
        # A missing scalar reader cannot establish that two paths do not meet.
        possible = {t for op in graph.ops if len(op.inputs) > 1 for t in op.inputs}
        for op in reversed(graph.ops):
            if op.output in possible:
                possible.update(op.inputs)
        return {}, tuple(t for t in graph.tensors.values() if t in possible)
    return rule_memo.once(("entrywise cones", graph), graph, lambda: _cones(graph))


def stated(sources: tuple[Tensor, ...]) -> tuple[Stated, ...]:
    """`UNCANCELLED_PATHS` for the cone ``sources`` whose gradient keeps the max."""
    if not sources:
        return ()
    return (replace(UNCANCELLED_PATHS, at=tuple(t.name for t in sources)),)


def scalar_cone_op(op: Op) -> bool:
    """A cone op: a fixed scalar function with no growing factor (a growing one bounds the cone: its output is a source)."""
    return (op.param is None and of(op).scalar_function(op) is not None and of(op).stream_role is None
            and (not op.has_factor or op.attrs.get("factor") == ONE))


def _cones(graph: Graph) -> tuple[dict[Tensor, Cone], tuple[Tensor, ...]]:
    readers: dict[Tensor, list[Op]] = {}
    for op in graph.ops:
        for t in op.inputs:
            readers.setdefault(t, []).append(op)
    index = {op: i for i, op in enumerate(graph.ops)}
    found, undetermined = {}, []
    for u in graph.tensors.values():
        if u.producer is not None and scalar_cone_op(u.producer):
            continue            # a cone tensor of its own source's cone
        ops = _cone_ops(u, readers, index)
        inside = set(ops)
        exits = [op.output for op in ops if op.output in graph.loss_inputs
                 or any(r not in inside for r in readers.get(op.output, ()))]
        paths = {u: 1}
        for op in ops:
            paths[op.output] = sum(paths.get(t, 0) for t in op.inputs)
        if not any(count > 1 for count in paths.values()):
            continue
        # an exit the cone also reads sends its gradient through the cone too: not summed here (the max, stated)
        orders = None if any(r in inside for e in exits for r in readers.get(e, ())) else _orders(u, ops, exits)
        if orders is None:
            undetermined.append(u)
        else:
            reads = frozenset((id(op), i) for op in ops for i, t in enumerate(op.inputs) if t is u)
            found[u] = Cone(u, reads, orders)
    return found, tuple(undetermined)


def _cone_ops(u: Tensor, readers: dict, index: dict) -> list[Op]:
    """u's cone in graph order: ops reading only u or cone tensors whose own inputs it holds (pure), or affine ones."""
    reached, todo = set(), [u]
    while todo:
        for op in readers.get(todo.pop(), ()):
            if op not in reached and scalar_cone_op(op):
                reached.add(op)
                todo.append(op.output)
    pure, mixed, ops = {u}, set(), []
    for op in sorted(reached, key=index.__getitem__):
        if all(t in pure for t in op.inputs):
            pure.add(op.output)
        elif of(op).affine(op) and any(t in pure or t in mixed for t in op.inputs):
            mixed.add(op.output)
        else:
            continue
        ops.append(op)
    return ops


def _orders(u: Tensor, ops: list[Op], exits: list[Tensor]) -> dict[Tensor, int] | None:
    """Each exit's k, or None where a primitive states no exact expansion or a pullback vanishes to `jets.DEGREE`."""
    jets = {u: Jet.source()}
    for op in ops:
        # an affine op's other inputs: its partial reads none (their value series is not read past it)
        jet = of(op).jet(op, [jets.get(t, Jet.constant(0)) for t in op.inputs])
        if jet is None:
            return None
        jets[op.output] = jet
    orders = {e: jets[e].order for e in exits}
    return None if None in orders.values() else orders
