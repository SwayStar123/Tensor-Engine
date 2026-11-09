"""Per-sample position counts from the executed layouts and primitive position maps."""
from __future__ import annotations

from .exponents import ONE, Mono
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
    """Positions of one sample, excluding feature coordinates and the batch; ``known`` memoises (the graph's ops are
    in build order, so each op's inputs are counted before it)."""
    known = {} if known is None else known
    for op in graph.ops:
        if tensor in known:
            break
        if op.output not in known:
            known[op.output] = _count(graph, op.output, [_input(graph, x, known) for x in op.inputs])
    return known[tensor] if tensor in known else _input(graph, tensor, known)


def _input(graph, tensor, known) -> Mono:
    if tensor not in known:
        known[tensor] = _count(graph, tensor, [])
    return known[tensor]


def _count(graph, tensor, inputs: list[Mono]) -> Mono:
    from .primitives import of

    op = tensor.producer
    if tensor.physical_layout is None and op is not None:     # the frontend records selectors after building
        tensor.layout = of(op).output_layout(op)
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


def bind(graph) -> None:
    """Record each parameter use's count relative to the loss's (``loss_ratio``: the executed mean loss's per-use
    factor) and to the inputs' (``position_ratio``: transports the declared P_eff, a statement about the data's
    positions); declarations stay intact."""
    known = {}
    losses = {count(graph, tensor, known) for tensor in graph.loss_inputs}
    if len(losses) > 1:
        raise ValueError(f"parameter gradients need one loss position count; loss inputs have counts {losses}")
    loss = next(iter(losses), graph.seq)
    uses = {op: parameter_count(graph, op, known) for op in graph.ops if op.param is not None}
    inputs = {count(graph, t, known) for t in graph.tensors.values() if t.producer is None}
    data = leading(inputs)
    if data is None:            # the declaration can then only name the one count every use and the loss share
        if set(uses.values()) - {loss}:
            raise ValueError(f"transporting the declared P_eff needs a leading graph-input position count; inputs "
                             f"have {sorted(map(str, inputs))}")
        data = loss
    for op, use in uses.items():
        op.attrs["loss_ratio"] = use - loss
        op.attrs["position_ratio"] = use - data


def effective_positions(op, declared: Mono) -> Mono:
    """The use's declared P_eff (``declared`` where it has none) transported to its positions (`bind`)."""
    return op.attrs.get("positions", declared) + op.attrs.get("position_ratio", ONE)
