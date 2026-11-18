"""A residual stack's branches, read from the graph: where `tp.adam_gauss`'s Gaussian readout elimination applies.

A branch adds y = W_out o to its stream x (an add, or a residual's stream + alpha y): o = F(a_1, ..., a_k) of projections a_b = W_b x_hat, x_hat the stream through
norms over all its features (the pre-map), F (the interior) ops that read only the projections, each other and their
own parameters. The readout reads the last stream through norms too (the final map). W_out and the W_b are untied
matrices whose two sides grow; whether F acts per unit (a fixed-size map of each index of the growing dims, so that
W_out's fresh Gaussian columns read every unit alike: P119's backward isotropy) is read off the executed map
(`head_state.units`), not here. A parameter is a site of one branch: a projection, its W_out or an interior parameter
with a growing dim (per-unit coordinates), used by one op once.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..errors import LimitRefusal
from ..graph import Dim, Graph, Op, Tensor
from .tape import Layout


@dataclass(frozen=True)
class Branch:
    add: Op                     # stream_out = add(stream, y)
    stream: Tensor
    pre: tuple[Op, ...]         # norms from the stream to the projections' input, in order
    projections: tuple[Op, ...]
    interior: tuple[Op, ...]    # graph order
    out: Op                     # y = W_out o

    @property
    def read(self) -> Tensor:
        """x_hat, every projection's input."""
        return self.projections[0].inputs[0]


@dataclass(frozen=True)
class Stack:
    origin: Tensor              # the first branch's stream
    branches: tuple[Branch, ...]
    final: tuple[Op, ...]       # norms from the last stream to the readout's input
    readout: Op


def _matrix(op: Op | None, graph: Graph) -> bool:
    """An untied, unstacked, plain linear map whose two sides grow, used once."""
    from ..primitives.linear import executes_plain_linear
    if op is None or op.param is None or op.kind != "linear" or not executes_plain_linear(op):
        return False
    p = op.param
    return (not p.tied and not p.group_dims and not op.attrs.get("transpose") and op.attrs.get("parameter_map") is None
            and any(map(Layout.grows, p.in_dims)) and any(map(Layout.grows, p.out_dims))
            and sum(o.param is p for o in graph.ops) == 1)


def _norm(op: Op | None) -> bool:
    """A norm over all of its input's features, one statistic per row."""
    if op is None or op.kind != "norm" or len(op.inputs) != 1:
        return False
    over = op.attrs["over"]
    return (over.groups == 1 and set(over.extents) == set(op.inputs[0].dims)
            and all(isinstance(d, Dim) and Layout.grows(d) for d in over.extents))


def _norms_back(t: Tensor) -> tuple[tuple[Op, ...], Tensor]:
    """(the norms producing ``t`` from a tensor, in forward order; that tensor)."""
    chain = []
    while _norm(t.producer):
        chain.append(t.producer)
        t = t.producer.inputs[0]
    return tuple(reversed(chain)), t


def _ancestors(t: Tensor) -> set[str]:
    seen, todo = set(), [t]
    while todo:
        u = todo.pop()
        if u.name not in seen:
            seen.add(u.name)
            todo += [] if u.producer is None else list(u.producer.inputs)
    return seen


def _adds(op: Op | None) -> bool:
    """A plain sum of two tensors, or a residual's stream + factor x branch (not normalised, no parameter)."""
    return op is not None and len(op.inputs) == 2 and (
        op.kind == "add" or op.kind == "residual" and op.param is None and not op.attrs.get("normalized"))


def _branch(graph: Graph, add: Op) -> Branch:
    a, b = add.inputs
    stream, y = (a, b) if add.kind == "residual" or a.name in _ancestors(b) else (b, a)
    if stream.name not in _ancestors(y) or not _matrix(y.producer, graph):
        raise LimitRefusal(f"{add.output.name}: not a residual add of a branch y = W_out o (W_out untied, both sides "
                           "growing) that reads its stream")
    out = y.producer
    projections, interior, todo, seen = {}, {}, [out.inputs[0]], set()
    while todo:
        t = todo.pop()
        if t.name in seen:
            continue
        seen.add(t.name)
        op = t.producer
        if _matrix(op, graph):
            projections[op.output.name] = op
        elif op is None or t.name == stream.name:
            raise LimitRefusal(f"{add.output.name}: its interior reads {t.name} other than through an untied matrix "
                               "projection (a map of the stream every unit shares, e.g. a fixed-size bottleneck): not "
                               "a per-unit map")
        else:
            interior[op.output.name] = op
            todo += list(op.inputs)
    reads = {op.inputs[0].name for op in projections.values()}
    if len(reads) != 1:
        raise LimitRefusal(f"{add.output.name}: its projections read {sorted(reads)}, not one normalised stream")
    pre, start = _norms_back(next(iter(projections.values())).inputs[0])
    if start.name != stream.name:
        raise LimitRefusal(f"{add.output.name}: its projections' input is not its stream through norms")
    order = {op.output.name: i for i, op in enumerate(graph.ops)}
    by_order = lambda ops: tuple(sorted(ops, key=lambda op: order[op.output.name]))
    return Branch(add, stream, pre, by_order(projections.values()), by_order(interior.values()), out)


def stack(graph: Graph, readout: Op) -> Stack:
    """The residual stack the readout reads, or why the graph is not one (`LimitRefusal`)."""
    final, x = _norms_back(readout.inputs[0])
    branches = []
    while _adds(x.producer):
        branch = _branch(graph, x.producer)
        branches.append(branch)
        x = branch.stream
    if not branches:
        raise LimitRefusal("the readout does not read a residual stack through norms")
    return Stack(x, tuple(reversed(branches)), final, readout)


def site(stack: Stack, name: str) -> tuple[int, str] | None:
    """(branch index, role: "projection", "out" or "interior") of parameter ``name``, or None: not a branch site."""
    for i, branch in enumerate(stack.branches):
        if any(op.param.name == name for op in branch.projections):
            return i, "projection"
        if branch.out.param.name == name:
            return i, "out"
        uses = [op for op in branch.interior if op.param is not None and op.param.name == name]
        if len(uses) == 1 and not uses[0].param.tied and any(map(Layout.grows, uses[0].param.shape)):
            return i, "interior"
    return None
