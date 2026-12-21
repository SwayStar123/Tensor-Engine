"""How many distinct values a tensor takes per step at one position: a cap on the rank of the weight gradients reading it.

A weight gradient G = sum_u delta_u x_u^T has rank at most the number of distinct x_u. A tensor computed position-wise
(`index_maps.position_map`) is at each position a function of factors taking few values there: lookup inputs
(`param_geometry.is_lookup_input`: one id per position out of a fixed set), the rows of fixed tables read by position,
and tensors gathered across positions (at most the sum of their inputs' values). It takes at most the product of their
counts per step, whatever the batch and sequence length; a constant output (zero whatever its inputs,
`Primitive.forward_zero`) takes one. Parameters are fixed within a step and add nothing. A sum's growth is its terms'
largest exponent per axis, sound as the axes grow.

A residual stream's tensors are its value at a typical layer: besides the start's input it carries every block's
writes, so a stream start also reads what its updates write (a fixed point over the stream's cycle).

The backward side adds no cap: delta_u is a function of the values downstream of the use at its position (themselves
of x_u's factors and more) and of the loss's target, which the graph does not bound, so it never counts fewer values.
"""
from __future__ import annotations

from .exponents import ONE, Mono
from .graph import Dim, Graph, Op, Tensor
from .param_geometry import is_lookup_input
from .index_maps import position_map
from .primitives import of

Bound = tuple[Mono, int | None]         # a count's growth over the scaling axes and its value at the base build
Factors = frozenset[str] | None         # the factors a tensor is a position-wise function of (None: not one)


def _union(*factors: Factors) -> Factors:
    return None if any(s is None for s in factors) else frozenset().union(*factors)


def _product(bounds) -> Bound:
    size, base = ONE, 1
    for grows, at_base in bounds:
        size = size + grows
        base = None if base is None or at_base is None else base * at_base
    return size, base


def _sum(bounds: list[Bound]) -> Bound:
    axes = set().union(*(grows.axes for grows, _ in bounds))
    bases = [at_base for _, at_base in bounds]
    return (Mono.from_dict({axis: max(grows.get(axis) for grows, _ in bounds) for axis in axes}),
            None if None in bases else sum(bases))


def _dims(dims) -> Bound:
    return _product((dim.size, dim.base_size) for dim in dims)


def _reads(op: Op, factors: dict[str, Factors], counts: dict[str, Bound]) -> Factors:
    """The factors ``op``'s output is a position-wise function of, recording in ``counts`` a factor it adds."""
    primitive = of(op)
    if primitive.forward_zero(op, [False] * len(op.inputs), None if op.param is None else False):
        return frozenset()
    positions = position_map(op)
    if positions.gathers:
        parts = [factors[name] for name in dict.fromkeys(t.name for t in op.inputs)]   # a repeated part adds none
        if None in parts:
            return None
        counts[op.output.name] = _sum([_product(counts[f] for f in part) for part in parts])
        return frozenset({op.output.name})
    rows = positions.rows
    reads = None if rows is None else _union(*(factors[t.name] for t in op.inputs))
    if reads is None or rows == 1:
        return reads
    counts[op.output.name] = (ONE, rows)
    return reads | {op.output.name}


def _factors(graph: Graph) -> tuple[dict[str, Factors], dict[str, Bound]]:
    """Per tensor its factors, and each factor's count. A tensor read before it is produced (a cycle in the ops) has
    no entry, nor has what reads it (`use_bound` refuses such an input)."""
    written: dict[str, Factors] = {}
    unordered: set[str] = set()         # stream starts an update of which has no entry
    while True:
        known = len(unordered)
        counts = {t.name: _dims(t.dims) if t.ids is None else (t.ids.count, t.ids.rows)
                  for t in graph.tensors.values() if t.producer is None and is_lookup_input(t)}
        factors: dict[str, Factors] = {t.name: (frozenset({t.name}) if t.name in counts else None)
                                       for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            if op.output.name in unordered or any(t.name not in factors for t in op.inputs):
                continue
            reads = _reads(op, factors, counts)
            if op.stream_role == "start":
                reads = _union(reads, written.get(op.output.name, frozenset()))
            factors[op.output.name] = reads
        writes: dict[str, Factors] = {}
        for op in graph.ops:
            if op.stream_role == "update":
                start = Graph.stream_of(op.output).name
                if op.output.name not in factors:
                    unordered.add(start)
                writes[start] = _union(writes.get(start, frozenset()), factors.get(op.output.name))
        if writes == written and len(unordered) == known:
            return factors, counts
        written = writes


def distinct_inputs(graph: Graph) -> dict[str, Bound | None]:
    """Per tensor name, the distinct values it takes at one position per step (None: not bounded by the graph; no
    entry: read before it is produced, `_factors`)."""
    factors, counts = _factors(graph)
    return {name: None if read is None else _product(counts[f] for f in read) for name, read in factors.items()}


def drifting(graph: Graph) -> set[str]:
    """The tensors whose values move with training: produced by an op with a trainable parameter or reading one (a
    stream start also its blocks' writes), so a bound on their distinct values holds within a step, not across the
    steps a momentum history spans (`calculus.INPUT_SET_DRIFT`)."""
    out: set[str] = set()
    while True:
        known = len(out)
        for op in graph.ops:
            if (op.param is not None and op.param.trainable) or any(t.name in out for t in op.inputs):
                out.add(op.output.name)
            if op.stream_role == "update" and op.output.name in out:
                out.add(Graph.stream_of(op.output).name)
        if len(out) == known:
            return out


def further_uses(op: Op, *, distinct_bound: bool = False) -> list[Dim] | None:
    """The input dims a single-input matrix use neither contracts nor indexes members by: each a further use of the
    matrix per position. None where x_u spans several positions (a convolution's window). For the distinct-input
    bound retain all free dimensions: a regroup can mix features and positions."""
    primitive = of(op)
    if not primitive.applies_matrix(op):
        raise ValueError(f"{op.output.name}: not a matrix use")
    if len(op.inputs) != 1:
        raise ValueError(f"{op.output.name}: a matrix use with {len(op.inputs)} inputs, not a single-input one")
    if position_map(op).rows is None:
        return None
    from .defn.structure import use
    from .defn.term import FEATURE
    p = use(op)
    # Executed lead entries already count Dim-valued positions.
    return [l.dim for l in p.source.labels if l.dim is not None and l not in p.weight.labels
            and (distinct_bound or l.sort == FEATURE)]


def use_terms(op: Op) -> tuple[Tensor, list[Dim]]:
    """Where a single-input matrix use's outer-product terms per step are counted: (a tensor with one term per entry
    per further use, those `further_uses`). A windowed use (further None) has one term per output position."""
    further = further_uses(op)
    return (op.output, []) if further is None else (op.inputs[0], further)


def use_bound(op: Op, bounds: dict[str, Bound | None]) -> Bound | None:
    """The distinct inputs x_u of a matrix use's gradient outer products per step, from `distinct_inputs`: its input's
    count times its `further_uses`; None where x_u spans several positions or its input is unbounded."""
    further = further_uses(op, distinct_bound=True)
    x = op.inputs[0]
    if x.name not in bounds:
        raise ValueError(f"{op.output.name}: its input {x.name} is read before it is produced (a cycle in the graph's "
                         "ops), so its distinct inputs per step have no bound to read")
    bound = bounds[x.name]
    if bound is None or further is None:
        return None
    return _product((bound, _dims(further)))
