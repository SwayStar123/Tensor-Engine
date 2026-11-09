"""Per-sample position counts from the executed layouts and primitive position maps."""
from __future__ import annotations

from .exponents import ONE, Mono, mono_max, mono_min
from .graph import Dim


def extent_scale(graph, extent) -> Mono:
    """The leading power of an executed extent; refuse sums with no single leading monomial."""
    if isinstance(extent, Mono):
        return extent
    if isinstance(extent, Dim):
        return extent.size
    if isinstance(extent, int) or extent == "batch":
        return ONE
    if extent is None:
        return graph.seq
    if not isinstance(extent, tuple):
        raise ValueError(f"position count: unrecorded extent {extent!r}")
    kind, *args = extent
    if kind == "input":
        scale = graph.position_extents.get(tuple(args), (None, None))[1]
        if scale is None:
            raise ValueError(f"position count: no scaling law for input extent {extent}")
        return scale
    scales = [extent_scale(graph, arg) for arg in args]
    if kind == "mul":
        return sum(scales, ONE)
    if kind == "floordiv":
        return scales[0] - scales[1]
    if kind == "add" and (top := leading(scales)) is not None:
        return top
    if kind in ("conv", "pool") and all(s == ONE for s in scales[1:]):
        return scales[0]
    if kind == "slice":
        source, start, stop, step = args
        return selected_count(extent_scale(graph, source), slice(start, stop, step))
    raise ValueError(f"position count: no monomial law for extent {extent!r}")


def selected_count(source: Mono, index) -> Mono:
    """A fixed index list or bounded end slice has O(1) slots; a fixed-stride interior keeps the source's power."""
    if isinstance(index, (int, tuple, list)):
        return ONE
    if isinstance(index, slice) and all(value is None or isinstance(value, int)
                                        for value in (index.start, index.stop, index.step)):
        if index.step == 0:
            raise ValueError("position count: slice step must be nonzero")
        reverse = index.step is not None and index.step < 0
        bounded_start = index.start is not None and (index.start >= 0 if reverse else index.start < 0)
        bounded_stop = index.stop is not None and (index.stop < 0 if reverse else index.stop >= 0)
        return ONE if bounded_start or bounded_stop else source
    raise ValueError(f"position count: selector {index!r} has no monomial law")


def count(graph, tensor, known=None) -> Mono:
    """Positions of one sample, excluding feature coordinates and the batch; ``known`` memoises one counting pass
    (graphs are mutated after their ops are built, e.g. the frontend's recorded shapes, so no count outlives it)."""
    known = {} if known is None else known
    pending = [tensor]
    while pending:
        current = pending[-1]
        if current in known:
            pending.pop()
            continue
        op = current.producer
        missing = [] if op is None else [x for x in op.inputs if x not in known]
        if missing:
            pending.extend(missing)
            continue
        pending.pop()
        known[current] = _count(graph, current, [] if op is None else [known[x] for x in op.inputs])
    return known[tensor]


def _count(graph, tensor, inputs: list[Mono]) -> Mono:
    from .primitives import of

    op = tensor.producer
    layout = tensor.physical_layout
    if layout is not None and "infer" not in layout:
        return sum((extent_scale(graph, e) for e in layout), ONE) - tensor.size
    if op is None:
        return graph.seq
    return of(op).position_count(op, inputs)


def parameter_count(graph, op, known=None) -> Mono:
    """The positions over which a primitive averages one use's parameter gradient."""
    from .primitives import of
    known = {} if known is None else known
    return of(op).position_count(op, [count(graph, t, known) for t in op.inputs],
                                 parameter=count(graph, op.output, known))


def leading(counts) -> Mono | None:
    """The count every other one is at most, if any."""
    return next((c for c in counts if all(other.le(c) for other in counts)), None)


def anchor(graph, tensors, declared: Mono, known=None) -> Mono:
    """The graph-input count a growing declaration about ``tensors``' data is stated at: their upstream inputs' one
    count, or the one of them that can hold ``declared``; refuse when that is ambiguous (each input its own
    declaration is open, docs/todo.md)."""
    from .graph import Graph
    sources = [x for x in tensors if x.producer is None]
    sources += [x for op in Graph.upstream_ops(tuple(tensors)) for x in op.inputs if x.producer is None]
    counts = {count(graph, x, known) for x in sources}
    holding = counts if len(counts) == 1 else {c for c in counts if declared.le(c)}
    if len(holding) != 1:
        raise ValueError(f"transporting the declared {declared} needs one graph-input position count to state it at; "
                         f"the inputs upstream of {sorted(x.name for x in tensors)} have {sorted(map(str, counts))}")
    return next(iter(holding))


def transported(declared: Mono, use: Mono, data) -> Mono:
    """A declared P_eff at the inputs' ``data()`` positions read at a use's: equicorrelated positions
    (claims.EQUICORRELATED_SUM, K_eff = min(K, 1 / rho)) merged ``data / use`` at a time keep declared x use / data
    independent ones, at least min(1, use), and duplicated ones add none; a fixed declaration needs no anchor."""
    floor = mono_min([ONE, use])
    if declared == ONE:
        return floor
    return mono_max([floor, mono_min([declared, declared + use - data()])])


def bind(graph) -> None:
    """Record each parameter use's count relative to the loss's (``loss_ratio``: the executed mean loss's per-use
    factor) and its transported P_eff relative to its declared one (``position_ratio``); declarations stay intact."""
    known = {}
    losses = {count(graph, tensor, known) for tensor in graph.loss_inputs}
    if len(losses) > 1:
        raise ValueError(f"parameter gradients need one loss position count; loss inputs have counts {losses}")
    loss = next(iter(losses), graph.seq)
    for op in graph.ops:
        if op.param is None:
            continue
        use = parameter_count(graph, op, known)
        declared = declared_positions(op, graph.positions)
        op.attrs["loss_ratio"] = use - loss
        op.attrs["position_ratio"] = transported(declared, use,
                                                 lambda: anchor(graph, op.inputs, declared, known)) - declared


def declared_positions(op, default: Mono) -> Mono:
    """The P_eff declared for a use: its own ``positions``, else ``default`` (the graph's)."""
    return op.attrs.get("positions", default)


def effective_positions(op, default: Mono) -> Mono:
    """The use's declared P_eff transported to its positions (`bind`)."""
    return declared_positions(op, default) + op.attrs.get("position_ratio", ONE)
