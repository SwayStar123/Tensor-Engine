"""A tensor's gradient through the entrywise ops reading it: the sum of its paths, where they cancel at a vanishing value.

The ops after a tensor u that are fixed scalar functions of their inputs' entries (`Primitive.scalar_function`), with
no parameter, stream role or growing factor, form u's cone where they read only u or cone tensors, or are affine
(`Primitive.affine`: a partial derivative in each input that reads no input) and read some. A cone tensor some op
outside it reads (or the loss) is an exit e, whose partial derivative in u through the cone is phi_e'(u) entrywise, so
the cone sends u sum_e phi_e'(u) g_e exactly, where a backward sweep's max over its paths is an upper bound: two paths
can cancel (the KL's d/du (1 + u - e^u) = 1 - e^u). Where u vanishes, phi_e'(u) ~ u^k at the first k with
phi_e^(k+1)(0) != 0. The derivatives are evaluated at u = 0 (the affine ops' other inputs at 0) in float64 on the ops'
executors (autograd, as `activations.at_zero`), where an exact identity evaluates to 0.0 exactly; a cancellation
rounding misses reads as none (the max). A kink at 0, or no nonzero derivative up to `MAX_ORDER`, leaves the cone
unread.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from . import rule_memo
from .exponents import ONE
from .graph import Graph, Op, Tensor
from .primitives import of

MAX_ORDER = 4       # derivatives of phi_e' at 0 read before a cone is left to the max


@dataclass(frozen=True)
class Cone:
    """``source``'s cone: its direct reads by cone ops, and each exit's order k (phi_e'(u) ~ u^k at u -> 0)."""
    source: Tensor
    reads: frozenset[tuple[int, int]]     # (id(op), input index)
    orders: dict[Tensor, int]


def cones(graph: Graph) -> dict[Tensor, Cone]:
    """The cones with two paths to an exit (a chain's ops read their own forward scales), every exit read by ops
    outside the cone only, smooth at u = 0."""
    return rule_memo.once(("entrywise cones", graph), graph, lambda: _cones(graph))


def _passes(op: Op) -> bool:
    return (op.param is None and of(op).scalar_function(op) is not None and of(op).stream_role is None
            and (not op.has_factor or op.factor == ONE))


def _cones(graph: Graph) -> dict[Tensor, Cone]:
    readers: dict[Tensor, list[Op]] = {}
    for op in graph.ops:
        for t in op.inputs:
            readers.setdefault(t, []).append(op)
    index = {op: i for i, op in enumerate(graph.ops)}
    out = {}
    for u in graph.tensors.values():
        if u.producer is not None and _passes(u.producer):
            continue            # a cone tensor of its own source's cone
        ops = _cone_ops(u, readers, index)
        inside = set(ops)
        exits = [op.output for op in ops if op.output in graph.loss_inputs
                 or any(r not in inside for r in readers.get(op.output, ()))]
        paths = {u: 1}
        for op in ops:
            paths[op.output] = sum(paths.get(t, 0) for t in op.inputs)
        if any(r in inside for e in exits for r in readers.get(e, ())) or not any(paths[e] > 1 for e in exits):
            continue
        orders = _orders(u, ops, exits)
        if orders is not None:
            reads = frozenset((id(op), i) for op in ops for i, t in enumerate(op.inputs) if t is u)
            out[u] = Cone(u, reads, orders)
    return out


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


def _orders(u: Tensor, ops: list[Op], exits: list[Tensor]) -> dict[Tensor, int] | None:
    """Each exit's k, or None where an op is kinked at u = 0 or some exit has no nonzero derivative read."""
    import torch            # only for a graph with such a cone
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    ctx = SimpleNamespace(factor=lambda op: op.attrs.get("base_factor", 1.0))      # fixed factors of scale ONE
    zero = torch.zeros((), dtype=torch.float64)
    values = {u: x}
    for op in ops:
        xs = [values.get(t, zero) for t in op.inputs]      # an affine op's other inputs: its partial reads none
        if any(xs[0].item() == kink for kink in of(op).scalar_function(op)):
            return None
        values[op.output] = of(op).run(op, xs, None, ctx)
    orders = {}
    for e in exits:
        y = values[e]
        for k in range(MAX_ORDER + 1):
            (y,) = torch.autograd.grad(y, x, create_graph=True, allow_unused=True) if y.requires_grad else (None,)
            if y is None:
                return None
            if y.item() != 0.0:
                orders[e] = k
                break
        else:
            return None
    return orders
