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
    if kind == "mod" and (isinstance(args[1], int) or isinstance(args[1], Dim) and args[1].size == ONE):
        return ONE          # at most its fixed divisor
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
    """Positions of one sample, excluding features and the batch; ``known`` memoises one pass (graphs mutate)."""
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
    recorded = None if layout is None or "infer" in layout else \
        sum((extent_scale(graph, e) for e in layout), ONE) - tensor.size
    if op is None:
        return graph.seq if recorded is None else recorded
    return of(op).position_count(op, inputs, recorded=recorded)


def parameter_count(graph, op, known=None) -> Mono:
    """The positions over which a primitive averages one use's parameter gradient."""
    from .primitives import of
    known = {} if known is None else known
    return of(op).position_count(op, [count(graph, t, known) for t in op.inputs],
                                 parameter=count(graph, op.output, known))


def leading(counts) -> Mono | None:
    """The count every other one is at most, if any."""
    return next((c for c in counts if all(other.le(c) for other in counts)), None)


def upstream_counts(graph, tensors, known=None) -> set[Mono]:
    """The position counts of the graph inputs ``tensors`` are computed from."""
    from .graph import Graph
    sources = [x for x in tensors if x.producer is None]
    sources += [x for op in Graph.upstream_ops(tuple(tensors)) for x in op.inputs if x.producer is None]
    return {count(graph, x, known) for x in sources}


def anchor(graph, tensors, declared: Mono, known=None) -> Mono:
    """The graph-input count a growing P_eff declaration about ``tensors``' data is stated at, from their own upstream
    inputs: the one count there if only one (no other to relate it to, so fixed-count data may declare a longer one's
    P_eff and P_eff(use) may exceed P_use), else the one that can hold ``declared`` (P_eff <= count), refusing when
    none or several can."""
    counts = upstream_counts(graph, tensors, known)
    if len(counts) == 1:
        return next(iter(counts))
    holding = {c for c in counts if declared.le(c)}
    names = sorted(x.name for x in tensors)
    if not holding:
        raise ValueError(f"the declared {declared} is not <= any graph-input position count upstream of {names} "
                         f"({sorted(map(str, counts))}); declare this use's own count")
    if len(holding) > 1:
        raise ValueError(f"transporting the declared {declared} needs one graph-input position count to state it at; "
                         f"the inputs upstream of {names} have {sorted(map(str, counts))}")
    return next(iter(holding))


def transported(declared: Mono, use: Mono, data) -> Mono:
    """A declared P_eff at the inputs' ``data()`` positions read at a use's: equicorrelated positions
    (claims.EQUICORRELATED_SUM, K_eff = min(K, 1 / rho)) merged ``data / use`` at a time keep declared x use / data
    independent ones, at least min(1, use), and over data of several input counts at most ``use`` (there
    ``declared <= data``, `anchor`). Added positions may be copies (no new independent ones) or independent coordinates
    (proportionally more): no primitive records which, so growth refuses; a fixed declaration needs no anchor."""
    floor = mono_min([ONE, use])
    if declared == ONE:
        return floor
    data = data()
    if not use.le(data):
        raise ValueError(f"the declared P_eff {declared} at {data} positions is read at a use's {use}: whether the "
                         "added positions are copies or independent is not recorded (docs/todo.md)")
    return mono_max([floor, declared + use - data])


def hard_uses(graph, x, declared: Mono, span: Mono = ONE, known=None) -> Mono:
    """Declared hard uses at ``x``'s upstream input count moved to ``x``'s over the ``span`` one use reads, uncapped:
    every position, copy or not, is one more term of the sum; at least one. Hard uses count external axes (batch,
    steps) too, so they may exceed the positions: of several upstream counts the one that holds them, else refused."""
    counts = upstream_counts(graph, (x,), known)
    if len(counts) > 1:
        counts = {c for c in counts if declared.le(c)}
    if len(counts) != 1:
        raise ValueError(f"moving the declared hard uses {declared} to {x.name}'s positions needs one upstream "
                         f"graph-input count to state them at; it has {sorted(map(str, upstream_counts(graph, (x,))))}")
    return mono_max([ONE, declared + count(graph, x, known) - span - next(iter(counts))])


def bind(graph) -> None:
    """Record each parameter use's count relative to its loss's (``loss_ratio``, `loss_fraction`: the executed mean loss's
    per-use factor; none for a use passing no loss gradient) and its transported P_eff relative to its declared one
    (``position_ratio``); a use's count is the positions its gradient reaches (`gradient_reach`). Declarations stay
    intact."""
    from .primitives import of
    known = {}
    reach = gradient_reach(graph, known)
    for op in graph.ops:
        if op.param is None:
            continue
        passes = not op.attrs.get("parameter_detached") and \
            of(op).backward_zero(op, [False] * len(op.inputs), False)[1] is False
        losses = reach.get(op.output, {}) if passes else {}
        use = parameter_count(graph, op, known) + loss_fraction(op, losses)
        declared = declared_positions(op, graph.positions)
        if losses:
            op.attrs["loss_ratio"] = use - next(iter(losses))
        else:
            op.attrs.pop("loss_ratio", None)
        op.attrs["position_ratio"] = transported(declared, use,
                                                 lambda: anchor(graph, op.inputs, declared, known)) - declared


def gradient_reach(graph, known) -> dict:
    """Per tensor, per loss count: the share of its positions that loss's gradient reaches (support / count; ONE:
    every one), back from each loss input through the inputs each primitive sends a gradient to (`backward_zero`), by
    its `gradient_share`; several consumers' reach is their union, refused without a leading share."""
    from .primitives import of
    reach = {}
    for tensor in graph.loss_inputs:
        reach.setdefault(tensor, {})[count(graph, tensor, known)] = ONE
    for op in reversed(graph.ops):
        losses = reach.get(op.output)
        if not losses:
            continue
        stopped = of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)[0]
        inputs = [count(graph, x, known) for x in op.inputs]
        output = count(graph, op.output, known)
        for index, x in enumerate(op.inputs):
            if stopped[index]:
                continue
            into = reach.setdefault(x, {})
            for loss, share in losses.items():
                passed = of(op).gradient_share(op, index, share, inputs, output)
                union = passed if loss not in into else leading([into[loss], passed])
                if union is None:
                    raise ValueError(f"{x.name}: its consumers pass gradients to shares {into[loss]} and {passed} of "
                                     "its positions, with no leading one")
                into[loss] = union
    return reach


def loss_fraction(op, losses: dict) -> Mono:
    """The share of the use's positions its one loss's gradient reaches (ONE: none reached). Each loss is the mean over
    its own positions, so its part of the gradient carries P_use / P_loss; the per-use gradient is the max over the
    losses, which cannot carry several such ratios: refused."""
    if len(losses) > 1:
        raise ValueError(f"{op.output.name}: its gradient reads several losses' means and its loss inputs have counts "
                         f"{sorted(map(str, losses))}; one per-use gradient cannot carry each one's P_use / P_loss")
    return next(iter(losses.values()), ONE)


def declared_positions(op, default: Mono) -> Mono:
    """The P_eff declared for a use: its own ``positions``, else ``default`` (the graph's)."""
    return op.attrs.get("positions", default)


def effective_positions(op, default: Mono) -> Mono:
    """The use's declared P_eff transported to its positions (`bind`)."""
    return declared_positions(op, default) + op.attrs.get("position_ratio", ONE)
