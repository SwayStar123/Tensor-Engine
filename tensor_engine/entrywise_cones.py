"""A tensor's gradient through the entrywise ops reading it: the sum of its paths, which can cancel where it vanishes.

u's cone: the fixed scalar functions (`Primitive.scalar_function`; no parameter or stream role) after u reading only
u or cone tensors, or affine ones (`Primitive.affine`) reading some. Each seed s (an edge leaving the cone, or the
loss reading a cone tensor) sends u d_s(u) g_s, d_s its executed pullback through the cone, so the cone sends u their
sum, not its paths' max (the KL's d/du (1 + u - e^u) = 1 - e^u). Where u vanishes, d_s(u) ~ u^k at d_s's first nonzero
coefficient at 0: the cone's jets forward from u, then a reverse pass (`dataflow.backward`) whose partials are the
primitives' own `jet` rules (`jets`). A cone of two paths whose order no rule derives keeps the max, an upper bound
(`UNCANCELLED_PATHS`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import dataflow, jets, rule_memo
from .assumptions import Stated
from .exponents import ONE
from .graph import Graph, Op, Tensor
from .jets import Jet, order, plus, times
from .primitives import of

UNCANCELLED_PATHS = Stated(
    "uncancelled entrywise paths",
    "a tensor read by entrywise ops on two or more paths that meet again (`entrywise_cones`) whose sum the backward "
    "sweep does not read (no primitive's exact expansion derives it, or the sweep sums the tensor's reads otherwise: "
    "over a stack's blocks, at some positions only): its gradient through them is their max, an upper bound where they "
    "cancel")


@dataclass(frozen=True)
class Cone:
    """``source``'s cone: its direct reads by cone ops, and each seed's order k (d_s(u) ~ u^k at u -> 0): an edge
    (id(op), input index) leaving the cone, or a cone tensor the loss reads."""
    source: Tensor
    reads: frozenset[tuple[int, int]]     # (id(op), input index)
    orders: dict[tuple[int, int] | Tensor, int]


def cones(graph: Graph) -> tuple[dict[Tensor, Cone], tuple[Tensor, ...]]:
    """The cones where two paths meet (a chain's ops read their own forward scales): those whose orders are derived,
    and the sources of the others."""
    return rule_memo.once(("entrywise cones", graph), graph, lambda: _cones(graph))


def stated(sources: tuple[Tensor, ...]) -> tuple[Stated, ...]:
    """`UNCANCELLED_PATHS` for the cone ``sources`` whose gradient keeps the max."""
    if not sources:
        return ()
    names = ", ".join(t.name for t in sources)
    return (replace(UNCANCELLED_PATHS, statement=f"{names}: {UNCANCELLED_PATHS.statement}"),)


def _passes(op: Op) -> bool:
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
        if u.producer is not None and _passes(u.producer):
            continue            # a cone tensor of its own source's cone
        ops = _cone_ops(u, readers, index)
        paths = {u: 1}
        for op in ops:
            paths[op.output] = sum(paths.get(t, 0) for t in op.inputs)
        if not any(count > 1 for count in paths.values()):
            continue
        orders = _orders(graph, u, ops)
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
            if op not in reached and _passes(op):
                reached.add(op)
                todo.append(op.output)
    pure, mixed, ops = {u}, set(), []
    for op in sorted(reached, key=index.__getitem__):
        if all(t in pure for t in op.inputs):
            pure.add(op.output)
        elif of(op).affine and any(t in pure or t in mixed for t in op.inputs):
            mixed.add(op.output)
        else:
            continue
        ops.append(op)
    return ops


def _orders(graph: Graph, u: Tensor, ops: list[Op]) -> dict | None:
    """Each seed's k: the cone's jets forward from u, then the executed pullback in reverse, one formal seed per edge
    leaving the cone and per loss read of a cone tensor; None where a primitive states no exact expansion or a seed's
    pullback is not known to a nonzero coefficient within `jets.DEGREE`."""
    inside, name = set(ops), f"entrywise cone of {u.name}"
    tensors = {op.output for op in ops}

    def source(t):
        return Jet.source() if t is u else Jet.constant(0)

    def transfer(op, xs):
        if op.output is u:
            return Jet.source()
        if op not in inside:        # no series in u is read off the cone (an affine op's partials read none of it)
            return Jet.constant(0)
        return None if None in xs else of(op).jet(op, xs)
    values = dataflow.forward(graph, name, source, transfer)
    if any(values[op.output] is None for op in ops):
        return None
    partials = {(op, i): _partial(op, [values[t] for t in op.inputs], i)
                for op in ops for i, t in enumerate(op.inputs) if t in tensors or t is u}
    if None in partials.values():
        return None

    def pull(op, cotangent):
        if op not in inside:
            return [{(id(op), i): jets.ONE} if t in tensors else {} for i, t in enumerate(op.inputs)]
        return [{seed: times(s, partials[(op, i)]) for seed, s in cotangent.items()} if (op, i) in partials else {}
                for i in range(len(op.inputs))]
    seeds = {t: {t: jets.ONE} for t in graph.loss_inputs if t in tensors}
    cotangents, _ = dataflow.backward(graph, name, seeds, pull, _added, {})
    orders = {seed: order(s) for seed, s in cotangents[u].items()}
    return None if None in orders.values() else orders


def _partial(op: Op, xs: list[Jet], i: int):
    """d op / d input i as a series in u: the op's own `jet` rule at its inputs' values, input i's pullback one and the
    others' zero (a detached input's partial is its rule's zero)."""
    jet = of(op).jet(op, [Jet(x.value, jets.ONE if j == i else jets.ZERO) for j, x in enumerate(xs)])
    return None if jet is None else jet.pullback


def _added(a: dict, b: dict) -> dict:
    return {seed: plus(a[seed], b[seed]) if seed in a and seed in b else a.get(seed, b.get(seed)) for seed in a | b}
