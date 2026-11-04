"""How many distinct values a tensor takes per step at one position: a cap on the rank of the weight gradients reading it.

A weight gradient G = sum_u delta_u x_u^T has rank at most the number of distinct x_u. A tensor computed position-wise
(`Primitive.position_wise`) from lookup inputs (`param_geometry.is_lookup_input`: one id per position out of a fixed
set) is at each position a function of those ids, so it takes at most the product of their set sizes values per step,
whatever the batch and sequence length. Parameters are fixed within a step and add nothing.

A residual stream's tensors are its value at a typical layer: besides the start's input it carries every block's
writes, so a stream start also reads what its updates write (a fixed point over the stream's cycle).
"""
from __future__ import annotations

from collections import Counter

from .exponents import ONE, Mono
from .graph import Graph, Op
from .param_geometry import is_lookup_input
from .primitives import of

Bound = tuple[Mono, int | None]         # a count's growth over the scaling axes and its value at the base build


def _union(*leaves: frozenset[str] | None) -> frozenset[str] | None:
    return None if any(s is None for s in leaves) else frozenset().union(*leaves)


def _leaves(graph: Graph) -> dict[str, frozenset[str] | None]:
    """The lookup inputs each tensor is a position-wise function of (None: not one)."""
    written: dict[str, frozenset[str] | None] = {}
    while True:
        leaves = {t.name: (frozenset({t.name}) if is_lookup_input(t) else None)
                  for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            reads = (_union(*(leaves[t.name] for t in op.inputs)) if of(op).position_wise(op) else None)
            if of(op).stream_role == "start":
                reads = _union(reads, written.get(op.output.name, frozenset()))
            leaves[op.output.name] = reads
        writes: dict[str, frozenset[str] | None] = {}
        for op in graph.ops:
            if of(op).stream_role == "update":
                start = Graph.stream_of(op.output).name
                writes[start] = _union(writes.get(start, frozenset()), leaves[op.output.name])
        if writes == written:
            return leaves
        written = writes


def _product(dims) -> Bound:
    size, base = ONE, 1
    for dim in dims:
        size = size + dim.size
        base = None if base is None or dim.base_size is None else base * dim.base_size
    return size, base


def distinct_inputs(graph: Graph) -> dict[str, Bound | None]:
    """Per tensor name, the distinct values it takes at one position per step (None: not bounded by the graph)."""
    return {name: None if leaves is None else _product(d for t in leaves for d in graph.tensors[t].dims)
            for name, leaves in _leaves(graph).items()}


def use_bound(op: Op, bounds: dict[str, Bound | None]) -> Bound | None:
    """The distinct inputs x_u of a matrix use's gradient outer products per step, from `distinct_inputs`: its input's
    count times the input dims the matrix neither contracts nor indexes members by (each a further use per position);
    None where x_u spans several positions (a convolution's window) or its input is unbounded."""
    primitive = of(op)
    if not primitive.applies_matrix:
        raise ValueError(f"{op.output.name}: not a matrix use")
    if len(op.inputs) != 1:
        raise ValueError(f"{op.output.name}: a matrix use with {len(op.inputs)} inputs, not a single-input one")
    x = op.inputs[0]
    bound = bounds[x.name]
    if bound is None or not primitive.position_wise(op):
        return None
    read = Counter(d for d, role in zip(op.param.shape, primitive.param_roles(op)) if role in ("in", "diag"))
    extra, base = _product((Counter(x.dims) - read).elements())
    return bound[0] + extra, None if bound[1] is None or base is None else bound[1] * base
