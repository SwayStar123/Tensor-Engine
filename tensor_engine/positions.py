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
    if kind == "add":
        leading = [s for s in scales if all(t.le(s) for t in scales)]
        if leading:
            return leading[0]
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
    """Positions of one sample, excluding feature coordinates and the batch."""
    from .primitives import of

    known = {} if known is None else known
    if tensor in known:
        return known[tensor]
    layout = tensor.physical_layout
    if layout is None and tensor.producer is not None:
        layout = of(tensor.producer).output_layout(tensor.producer)
        tensor.layout = layout
    if layout is not None and "infer" not in layout:
        result = sum((extent_scale(graph, e) for e in layout), ONE) - tensor.size
    elif tensor.producer is None:
        result = graph.seq
    else:
        op = tensor.producer
        inputs = [count(graph, x, known) for x in op.inputs]
        layout = tensor.physical_layout
        if layout is None:
            layout = of(op).output_layout(op)
            tensor.layout = layout
        result = (sum((extent_scale(graph, e) for e in layout), ONE) - tensor.size
                  if layout is not None and "infer" not in layout else of(op).position_count(op, inputs))
    known[tensor] = result
    return result


def parameter_count(graph, op, known=None) -> Mono:
    """The positions over which a primitive averages one use's parameter gradient."""
    from .primitives import of
    known = {} if known is None else known
    return of(op).position_count(op, [count(graph, t, known) for t in op.inputs],
                                 parameter=count(graph, op.output, known))


def bind(graph) -> None:
    """Bind loss-relative counts after the graph's losses and layouts are known; declarations stay intact."""
    known = {}
    losses = {count(graph, tensor, known) for tensor in graph.loss_inputs}
    if len(losses) > 1:
        raise ValueError(f"parameter gradients need one loss position count; loss inputs have counts {losses}")
    loss = next(iter(losses), graph.seq)
    for op in graph.ops:
        if op.param is not None:
            op.attrs["position_ratio"] = parameter_count(graph, op, known) - loss


def effective_positions(op) -> Mono:
    """Transport the declared loss-level independence to this parameter use."""
    return op.attrs.get("positions", ONE) + op.attrs.get("position_ratio", ONE)
