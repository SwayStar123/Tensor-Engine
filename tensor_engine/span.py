"""Upper bounds on the dimension of the span of a tensor's vectors over a step's uses (forward) and of their gradients
(backward), read off the fixed linear maps of the features (`Primitive.span_map`): a weight gradient sum_u delta_u
x_u^T has rank at most either span.

A map y = W x over dims in -> out bounds span(y) by min(span(x), |in|, |out|) and, backward, span(dx) = span(W^T dy)
by min(span(dy), |in|, |out|). A bound is on the vectors along stated dims; read along other trailing dims, it grows by
the dims the two do not share. A tensor's gradient sums its readers', unbounded where one is no such map; so are a
stream's tensors, which every block writes."""
from __future__ import annotations

from collections import defaultdict

from .graph import Dim, Graph, Op, Tensor
from .input_set import Bound, _dims, _product, _sum
from .primitives import of

Span = tuple[tuple[Dim, ...], Bound]            # the dims of the vectors spanned, and the bound on their span's dimension


def _tighter(a: Bound, b: Bound) -> Bound:
    """Either bound holds: the one smaller as the axes grow (``a`` where neither is)."""
    (size, base), (other, at_base) = a, b
    if other.le(size) and (other != size or None not in (base, at_base) and at_base < base):
        return b
    return a


def _along(span: Span | None, dims: tuple[Dim, ...]) -> Bound | None:
    """``span`` read for the vectors along ``dims``, both trailing dims of one tensor."""
    if span is None:
        return None
    held, bound = span
    short, long = sorted((held, dims), key=len)
    if long[len(long) - len(short):] != short:
        return None
    return _product((bound, _dims(long[:len(long) - len(short)])))


def _through(span: Span | None, read: tuple[Dim, ...], sides: tuple) -> Bound:
    """The bound past a map with ``sides`` (in, out) of the vectors it reads along ``read``, spanned within ``span``."""
    bound = _tighter(_dims(sides[0]), _dims(sides[1]))
    along = _along(span, read)
    return bound if along is None else _tighter(along, bound)


def _map(op: Op) -> tuple | None:
    return None if op.stream_role is not None else of(op).span_map(op)


def param_spans(graph: Graph) -> dict[str, tuple[Bound, Bound]]:
    """Per parameter whose every gradient-contributing use is a fixed linear map, outside a depth-tied stack: the sum
    over its uses of its inputs' span and of its outputs' gradient span."""
    forward: dict[str, Span] = {}
    for op in graph.ops:
        if (sides := _map(op)) is not None:
            forward[op.output.name] = (sides[1], _through(forward.get(op.inputs[0].name), sides[0], sides))
    readers: dict[str, list[Op]] = defaultdict(list)
    for op in graph.ops:
        for t in op.inputs:
            readers[t.name].append(op)
    backward: dict[str, Span] = {}

    def cotangent(t: Tensor) -> Span | None:
        found = [(t.dims, _dims(t.dims))] if t in graph.loss_inputs else []
        for reader in readers[t.name]:
            if (sides := _map(reader)) is None:
                return None
            found.append((sides[0], _through(backward.get(reader.output.name), sides[1], sides)))
        if not found:
            return None
        parts = [_along((dims, bound), found[0][0]) for dims, bound in found]
        return None if None in parts else (found[0][0], parts[0] if len(parts) == 1 else _sum(parts))

    for op in reversed(graph.ops):
        if (span := cotangent(op.output)) is not None:
            backward[op.output.name] = span
    uses: dict[str, list] = defaultdict(list)
    for op in graph.ops:
        if op.param is None or op.attrs.get("parameter_detached"):
            continue
        sides = None if op.param.depth_tied else _map(op)
        if sides is None:
            uses[op.param.name].append(None)
            continue
        read = _along(forward.get(op.inputs[0].name), sides[0])
        written = _along(backward.get(op.output.name), sides[1])
        uses[op.param.name].append(tuple(_dims(side) if bound is None else _tighter(_dims(side), bound)
                                         for side, bound in zip(sides, (read, written))))
    return {name: tuple(parts[0] if len(parts) == 1 else _sum(list(parts)) for parts in zip(*found))
            for name, found in uses.items() if None not in found}
