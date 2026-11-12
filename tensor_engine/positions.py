"""Per-sample position counts from the executed layouts and primitive position maps."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .exponents import ONE, Mono, mono_max, mono_min
from .graph import Dim


@dataclass(frozen=True)
class Reach:
    """The share of a tensor's positions a loss's gradient reaches (support / count); on a pairwise tensor also the
    shares of its queries and of its keys that support covers (None: not derived). ``base_full`` independently
    certifies that no positions were dropped at the base. ``rank_uses`` separately permits counting those positions
    for automatic rank; support alone does not establish separate cotangent directions."""
    share: Mono
    queries: Mono | None = None
    keys: Mono | None = None
    support: frozenset = field(default_factory=frozenset, repr=False)  # mask identities, not their counts
    base_full: bool = field(default=False, compare=False, repr=False)
    rank_uses: bool = field(default=False, compare=False, repr=False)

    @classmethod
    def of(cls, share: Mono, *, base_full: bool = True) -> "Reach":
        """Support coverage only, with no automatic-rank permission; axis coverage is derived only for every position."""
        return replace(FULL, base_full=base_full, rank_uses=False) if share == ONE else cls(share)

    def within(self, support: "Reach", where: str) -> "Reach":
        """Intersect with a full support or the very same established masks; counts alone cannot prove overlap."""
        if self == FULL and self.base_full:
            return replace(support, base_full=self.base_full and support.base_full,
                           rank_uses=self.rank_uses and support.rank_uses)
        if support == FULL and support.base_full:
            return replace(self, base_full=self.base_full and support.base_full,
                           rank_uses=self.rank_uses and support.rank_uses)
        if self.support and self.support == support.support and self == support:
            return replace(support, base_full=self.base_full and support.base_full,
                           rank_uses=self.rank_uses and support.rank_uses)
        raise ValueError(f"{where}: a gradient reaching {self} of its positions meets a support of {support}; their "
                         "overlap is not derived")


FULL = Reach(ONE, ONE, ONE, base_full=True, rank_uses=True)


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


def position_axes(tensor) -> tuple[Mono, ...] | None:
    """The scaling of each position axis of ``tensor``'s recorded layout (between the batch and its features), None
    where it is unrecorded or an extent is not a plain size."""
    prefix = position_layout(tensor)
    axes = None if prefix is None else prefix[1:]
    if axes is None or not all(isinstance(a, (Mono, Dim, int)) for a in axes):
        return None
    return tuple(extent_scale(None, a) for a in axes)


def position_layout(tensor) -> tuple | None:
    """Verified batch/token axes, excluding features and a primitive's internal source axes."""
    if tensor.producer is not None:
        from .primitives import of
        prefix = of(tensor.producer).output_position_layout(tensor.producer)
        if prefix is not None:
            return prefix
    layout = tensor.physical_layout
    if layout is not None:
        return layout[:len(layout) - len(tensor.dims)]
    return None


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


def _forward(tensor, known: dict, value):
    """``value(tensor, its inputs' values)`` memoised in ``known``, inputs first, without recursion."""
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
        known[current] = value(current, [] if op is None else [known[x] for x in op.inputs])
    return known[tensor]


def count(graph, tensor, known=None) -> Mono:
    """Positions of one sample, excluding features and the batch; ``known`` memoises one pass (graphs mutate)."""
    return _forward(tensor, {} if known is None else known, lambda t, inputs: _count(graph, t, inputs))


def lineages(graph, tensor, known: dict, memo: dict) -> frozenset:
    """``tensor``'s (graph-input count, kept) pairs, one per lineage: how much of the drop from that count kept positions
    whole (a subset, or entries moved into features) rather than averaging them, by each primitive's `kept_whole`;
    ``memo`` memoises them, ``known`` the counts."""
    from .primitives import of

    def value(t, inputs):
        if t.producer is None:
            return frozenset({(count(graph, t, known), ONE)})
        op = t.producer
        return of(op).kept_whole(op, inputs, [count(graph, x, known) for x in op.inputs], count(graph, t, known))
    return _forward(tensor, memo, value)


def _count(graph, tensor, inputs: list[Mono]) -> Mono:
    from .primitives import of

    op = tensor.producer
    layout = tensor.physical_layout
    prefix = None if op is None else of(op).output_position_layout(op)
    if prefix is not None:
        recorded = sum((extent_scale(graph, e) for e in prefix), ONE)
    else:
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


def transported(declared: Mono, use: Mono, data, whole) -> Mono:
    """A declared P_eff at the inputs' ``data()`` positions read at a use's, along each lineage from that count
    (``whole()``, `lineages`) that kept ``kept`` of the drop whole: under the stated uniform position-covariance
    transport premise (not implied by an average off-diagonal correlation), equicorrelated positions
    (claims.EQUICORRELATED_SUM, K_eff = min(K, 1 / rho)) merged m at a time are min(1, m rho)-correlated, a subset keeps
    rho, so P_eff(use) = min(use, declared x use x kept / data), at least min(1, use); a subset needs ``declared <=
    data`` (with one input count, `anchor`, a declaration beyond it moves uncapped where nothing is kept). Added
    positions (use > data / kept) may be copies (no new independent ones) or independent coordinates (proportionally
    more): no primitive records which, so growth refuses, as do lineages disagreeing; a fixed declaration needs no
    anchor."""
    floor = mono_min([ONE, use])
    if declared == ONE:
        return floor
    data = data()
    read = set()
    for kept in (kept for source, kept in whole() if source == data):
        if not use.le(data - kept):
            raise ValueError(f"the declared P_eff {declared} at {data} positions is read at a use's {use}: whether the "
                             "added positions are copies or independent is not recorded (docs/todo.md)")
        moved = declared + use - data + kept
        if kept != ONE:
            if not declared.le(data):
                raise ValueError(f"the declared P_eff {declared} exceeds its data's {data} positions: a subset's "
                                 "correlation 1 / P_eff needs P_eff within them")
            moved = mono_min([use, moved])
        read.add(mono_max([floor, moved]))
    if len(read) != 1:
        raise ValueError(f"the declared P_eff {declared} at {data} positions reads {sorted(map(str, read))} at a use's "
                         f"{use} along its lineages: which dominates their sum is not derived")
    return read.pop()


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
    """Record each parameter use's reached share of its positions (``reached``, `loss_fraction`), its count relative to
    its loss's (``loss_ratio``: the executed mean loss's per-use factor; none for a use passing no loss gradient) and
    its transported P_eff relative to its declared one (``position_ratio``; a broadcast feature dim's coordinates,
    ``broadcast_positions``, are independent and not transported); a use's count is the positions its gradient reaches
    (`gradient_reach`). Declarations stay intact."""
    from .primitives import of
    known, memo = {}, {}
    reach = gradient_reach(graph, known)
    for op in graph.ops:
        if op.param is None:
            continue
        passes = not op.attrs.get("parameter_detached") and \
            of(op).backward_zero(op, [False] * len(op.inputs), False)[1] is False
        losses = reach.get(op.output, {}) if passes else {}
        reached = op.attrs["reached"] = loss_fraction(op, losses)
        op.attrs["reached_base_full"] = next(iter(losses.values()), FULL).base_full
        use = parameter_count(graph, op, known) + reached
        # the declaration about the data, apart from the independent coordinates of broadcast feature dims
        declared = declared_positions(op, graph.positions) - op.attrs.get("broadcast_positions", ONE)
        if losses:
            op.attrs["loss_ratio"] = use - next(iter(losses))
        else:
            op.attrs.pop("loss_ratio", None)
        # the reached positions are a subset of the use's: kept whole
        data = None if declared == ONE else anchor(graph, op.inputs, declared, known)
        whole = set() if declared == ONE else {
            (source, kept - reached) for source, kept in lineages(graph, op.output, known, memo)}
        if any(source == data and (source != use or kept != ONE) for source, kept in whole):
            op.attrs["position_transport"] = True
        else:
            op.attrs.pop("position_transport", None)
        op.attrs["position_ratio"] = transported(
            declared, use, lambda: data, lambda: whole) - declared


def query_rows(graph, tensor) -> bool:
    """Whether the loss over ``tensor`` is declared a cross-entropy over each query's keys averaged over its queries
    (`Graph.loss`), rather than over its features at each of its positions."""
    return graph.pairwise.get(tensor.name, False)


def loss_count(graph, tensor, known=None) -> Mono:
    """The count the executed mean over loss input ``tensor`` divides by (`validate._loss_positions`): where its rows are
    (`query_rows`) its contraction's queries, else the position axes its layout lays out before its last (key) axis
    (none: one row per sample, e.g. in-batch keys; refused unlaid out), else its positions."""
    from .primitives.base import contracted_pairs
    if not query_rows(graph, tensor):
        return count(graph, tensor, known)
    pairs = contracted_pairs(tensor)
    if pairs is not None:
        return pairs.queries
    layout = tensor.physical_layout
    axes = () if layout is None else layout[1:len(layout) - len(tensor.dims)]
    if not axes or "infer" in axes[:-1]:
        raise ValueError(f"the pairwise loss over {tensor.name} reaches no contraction and its layout {layout} lays "
                         "out no query axes before its keys to count its queries")
    return sum((extent_scale(graph, a) for a in axes[:-1]), ONE)


def gradient_reach(graph, known) -> dict:
    """Per tensor, per loss count (`loss_count`): the `Reach` of that loss's gradient, back from each loss input through
    the inputs each primitive sends a gradient to (`backward_zero`), by its `gradient_share`; several consumers' reach
    is their union, refused without a leading share."""
    from .primitives import of
    reach = {}
    for tensor in graph.loss_inputs:
        reach.setdefault(tensor, {})[loss_count(graph, tensor, known)] = FULL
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
                passed = replace(passed, base_full=passed.base_full and share.base_full,
                                 rank_uses=passed.rank_uses and share.rank_uses
                                 and of(op).gradient_span_preserving)
                into[loss] = passed if loss not in into else union(into[loss], passed, x.name)
    return reach


def union(a: Reach, b: Reach, name: str) -> Reach:
    """Two consumers' reaches together: the leading share, query and key coverage (underived where either is)."""
    share = leading([a.share, b.share])
    if share is None:
        raise ValueError(f"{name}: its consumers pass gradients to shares {a.share} and {b.share} of its positions, "
                         "with no leading one")
    axes = [None if None in pair else leading(pair) for pair in ((a.queries, b.queries), (a.keys, b.keys))]
    support = a.support if a.support == b.support and a.share == b.share else frozenset()
    return Reach(share, *axes, support, base_full=a.base_full or b.base_full,
                 rank_uses=a.rank_uses and b.rank_uses)


def loss_fraction(op, losses: dict) -> Mono:
    """The share of the use's positions its one loss's gradient reaches (ONE: none reached). Each loss is the mean over
    its own positions, so its part of the gradient carries P_use / P_loss; the per-use gradient is the max over the
    losses, which cannot carry several such ratios: refused."""
    if len(losses) > 1:
        raise ValueError(f"{op.output.name}: its gradient reads several losses' means and its loss inputs have counts "
                         f"{sorted(map(str, losses))}; one per-use gradient cannot carry each one's P_use / P_loss")
    return next(iter(losses.values()), FULL).share


def declared_positions(op, default: Mono) -> Mono:
    """The P_eff declared for a use: its own ``positions``, else ``default`` (the graph's)."""
    return op.attrs.get("positions", default)


def effective_positions(op, default: Mono) -> Mono:
    """The use's declared P_eff transported to its positions (`bind`)."""
    return declared_positions(op, default) + op.attrs.get("position_ratio", ONE)
