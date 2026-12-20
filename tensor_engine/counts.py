"""Per-example counts: the scale of a recorded count expression (`graph.CountExpr`), as an upper bound or as an
attained count, for `solve._use_sum_stated`; and each tensor's position count (`position_counts`)."""
from __future__ import annotations

from typing import NamedTuple

from .exponents import ONE, Mono, is_mono
from .graph import CountContext, Dim, Graph
from .lipschitz import layout_of
from .physical_layout import holds_features


class CountAnalysis:
    """Share upper-bound and attainment work for one graph snapshot, without hashing nested expressions."""

    def __init__(self, counts: CountContext):
        self.counts = counts
        self.memo = {}
        self.roots = []
        self.bindings = {}
        self.representatives = None

    def raw(self, count) -> tuple[Mono, ...] | None:
        return self._read(count, False)

    def positive(self, count) -> tuple[Mono, ...] | None:
        return self._read(count, True)

    def _read(self, count, positive: bool) -> tuple[Mono, ...] | None:
        # Bind child expressions before applying the existing count rules.
        # Shared prefixes need neither recursion depth nor a structural hash.
        pending = [count]
        while pending:
            item = pending.pop()
            key = (positive, id(item))
            if key in self.memo:
                continue
            if isinstance(item, tuple) and item[0] != "input":
                kind, *args = item
                if positive and kind not in ("add", "mul"):
                    args = args[:1] if kind in ("conv", "slice") else ()
                elif kind == "slice":
                    args = args[::3]     # only source and stride are recursed into
                missing = [v for v in args if isinstance(v, tuple) and (positive, id(v)) not in self.memo]
                if missing:
                    pending.extend([item, *missing])
                    continue
            scale = (positive_count_scale(self.counts, item, self) if positive
                     else raw_scale(self.counts, item, self))
            self.memo[key] = (item, scale)    # retain temporary expressions so their ids cannot be reused
        return self.memo[positive, id(count)][1]


def count_scale(counts: CountContext, count, analysis: CountAnalysis | None = None) -> tuple[Mono, ...] | None:
    """`raw_scale` with each term's negative powers dropped (a count read as growing or not)."""
    scale = (analysis or CountAnalysis(counts)).raw(count)
    return None if scale is None else tuple(dict.fromkeys(
        Mono.from_dict({axis: power for axis, power in term.powers if power > 0}) for term in scale))


MAX_COUNT_TERMS = 128    # beyond this bound, keep USE_SUM_NONCANCELLATION rather than expand the count


def _count_product(scales: list[tuple[Mono, ...]]) -> tuple[Mono, ...] | None:
    """Combine and deduplicate one factor at a time; an oversized bound stays unresolved."""
    terms = (ONE,)
    for scale in scales:
        combined = {}
        for left in terms:
            for right in scale:
                combined[left + right] = None
                if len(combined) > MAX_COUNT_TERMS:
                    return None
        terms = tuple(combined)
    return terms


def raw_scale(counts: CountContext, count, analysis: CountAnalysis | None = None) -> tuple[Mono, ...] | None:
    """An upper bound on a per-example count's scale, the max of these terms, negative powers kept (a floor quotient
    may vanish only for a nonnegative numerator, and a divisor needs its exact scale; lengths have an O(1) rounding
    term): of a layout entry or `count_value` expression ("batch" grows with the batch size; the example axis is removed
    by `layout_lead`); None where it is not known (an inferred axis, a traced extent of no recorded scale, a remainder,
    a slice of a growing count from a start or to a stop it does not bound, an uncertified divisor or one with no
    largest term, a convolution whose window grows, a product exceeding `MAX_COUNT_TERMS`). Dimension and input
    extents include their executor's minimum-one clamp before any count arithmetic; bare monomials stay algebraic."""
    if analysis is None:
        return CountAnalysis(counts).raw(count)
    if count is None:
        count = counts.seq
    if isinstance(count, Dim):
        return tuple(dict.fromkeys((ONE, count.size)))
    if is_mono(count):
        return (count,)
    if count == "infer":
        return None
    if count == "batch":
        return (Mono.of(batch=1),)
    if _is_int(count):
        return (ONE,)
    if not isinstance(count, tuple):
        raise ValueError(f"unknown count {count!r}")
    if count[0] == "input":
        scale = counts.position_extents.get(count[1:], (None, None))[1]
        return None if scale is None else tuple(dict.fromkeys((ONE, scale)))
    kind, *args = count
    if kind == "pool":
        *args, ceil_mode = args                     # a flag: rounding up adds at most one, the same scale
        if not isinstance(ceil_mode, bool):
            raise ValueError(f"pool count {count!r}: ceil_mode {ceil_mode!r} is not a flag")
    if kind == "slice":
        source, start, stop, step = args
        if _is_int(step) and step < 0:              # a reversed slice: its stop bounds as a forward start does
            start, stop, step = stop, start, -step
        scale = analysis.raw(source)
        step = ONE if step is None else step
        if scale_grows(scale) and analysis.positive(step) is None:
            return None                            # a stop bounds a growing slice only after its direction is known
        nonnegative = [_is_int(bound) and bound >= 0 for bound in (start, stop)]
        if not scale_grows(scale) or nonnegative[1] or (_is_int(start) and start < 0 and stop is None):
            return (ONE,)                                   # a fixed count, or at most |start| or stop of it
        if not (start is None or nonnegative[0]) or not (stop is None or _is_int(stop)):
            return None
        args, kind = (source, step), "floordiv"
        scales = [scale, analysis.raw(step)]
    else:
        scales = [analysis.raw(arg) for arg in args]
    if None in scales:
        return None
    if kind == "add":
        return tuple(dict.fromkeys(term for scale in scales for term in scale))
    if kind == "mul":
        return _count_product(scales)
    if kind in ("conv", "pool") and not any(scale_grows(scale) for scale in scales[1:2] + scales[3:]):
        scales = [scales[0], scales[2]]             # (source + O(1)) // stride + 1
    elif kind != "floordiv":
        return None
    source = scales[0]
    divisor = analysis.positive(args[2] if kind in ("conv", "pool") else args[1])
    if divisor is None:
        return None
    divisor = [term for term in divisor if not any(_dominates(other, term) for other in divisor if other != term)]
    if len(divisor) != 1:
        return None
    quotient = tuple(dict.fromkeys(term - divisor[0] for term in source))
    if count[0] == "floordiv" and analysis.positive(args[0]) is not None:
        return quotient
    return tuple(dict.fromkeys(quotient + (ONE,)))   # signed floors can round away from zero: -1 // T = -1


def positive_count_scale(counts: CountContext, count, analysis: CountAnalysis | None = None) -> tuple[Mono, ...] | None:
    """Certify positivity and an attained count scale, rather than divide by an upper bound. Positive leaves, sums,
    products, forward slices from the start and convolutions padded to cover their window preserve attainment; signed
    arithmetic, zero factors and other lengths/quotients do not certify it. None keeps `USE_SUM_NONCANCELLATION` where
    the resulting position count is unresolved."""
    if analysis is None:
        return CountAnalysis(counts).positive(count)
    if isinstance(count, Dim):
        return None if count.base_size is not None and count.base_size <= 0 else analysis.raw(count)
    if _is_int(count):
        return (ONE,) if count > 0 else None
    if not isinstance(count, tuple) or count[0] == "input":
        return analysis.raw(count)
    kind, *args = count
    if kind in ("add", "mul"):
        scales = []
        for arg in args:
            scale = analysis.positive(arg)
            if scale is None:
                return None
            scales.append(scale)
        if kind == "add" and not scales:
            return None
        return (tuple(dict.fromkeys(term for scale in scales for term in scale)) if kind == "add"
                else _count_product(scales))
    if kind == "conv":          # padding covering the dilated window: at least one output per positive source
        source, kernel, stride, padding, dilation = args
        if (all(_is_int(v) for v in (kernel, stride, padding, dilation)) and stride > 0
                and 2 * padding >= dilation * (kernel - 1) and analysis.positive(source) is not None):
            return analysis.raw(count)
    if kind == "slice":         # from the start to the end or a positive literal stop: at least one position
        source, start, stop, step = args
        if (start in (None, 0) and (stop is None or _is_int(stop) and stop > 0)
                and analysis.positive(source) is not None
                and analysis.positive(ONE if step is None else step) is not None):
            return analysis.raw(count)
    return None


def _dominates(a: Mono, b: Mono) -> bool:
    """Whether ``a`` is at least ``b`` at every size (no axis power of ``b`` above ``a``'s)."""
    return all(power >= 0 for _, power in (a - b).powers)


def largest_scale(scale: tuple[Mono, ...] | None) -> Mono | None:
    """The count's single largest power on every ray, if there is one."""
    if scale is None:
        return None
    return next((term for term in scale if all(_dominates(term, other) for other in scale)), None)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def scale_grows(scale: tuple[Mono, ...] | None) -> bool:
    """Whether a count scale may grow (None: not known, so it may)."""
    return scale is None or any(power > 0 for term in scale for _, power in term.powers)


def layout_lead(t) -> tuple | None:
    """The per-example position entries of ``t``'s physical layout (`lipschitz.layout_of`: its own, or an entrywise
    producer's input's): remove its example axis (leading, or wherever its layout places it, TBF) and each feature dim
    (`lipschitz.feature_axes` places the dims; `validate._lead` also needs them trailing, as the executor reads them);
    None where it does not place every feature dim. Batch leaves inside position arithmetic remain counts."""
    layout = layout_of(t)
    if layout is None:
        return None
    lead = list(layout)
    if (example := next((k for k, entry in enumerate(lead) if _example_axis(entry)), None)) is not None:
        del lead[example]
    for dim in t.dims:
        if dim not in lead:
            return None
        lead.remove(dim)
    return ("mul", *lead)


def position_axes(layout) -> tuple[int, ...]:
    """The axes of a physical layout holding positions, read row-major as one: those neither an example axis nor a
    feature (`physical_layout.holds_features`)."""
    return tuple(a for a, entry in enumerate(layout) if not _example_axis(entry) and not holds_features(entry))


def _example_axis(entry) -> bool:
    """Whether a layout entry is the example axis: "batch", or examples joined along it (a batch concat's sum)."""
    from .defn.memo import table
    known, pending = table(_example_axis), [entry]
    while pending:
        x = pending.pop()
        if id(x) in known:
            continue
        if isinstance(x, tuple) and x[0] == "add":
            missing = [v for v in x[1:] if id(v) not in known]
            if missing:
                pending.extend([x, *missing])
                continue
            result = all(known[id(v)][1] for v in x[1:])
        else:
            result = x == "batch"
        known[id(x)] = x, result
    return known[id(entry)][1]


class Positions(NamedTuple):
    """A tensor's position count per example: ``scale`` times ``source``'s count. ``source`` is None for an absolute
    count, else the graph input whose count is unresolved (its lead entries, or its name without a layout)."""
    source: object
    scale: Mono


POSITION_FREE = Positions("free", ONE)      # no position axis: broadcast over the others' positions


def absolute(count: Positions | None) -> Positions | None:
    """A position-free count as the absolute one it is (one position)."""
    return Positions(None, ONE) if count == POSITION_FREE else count


def broadcast(counts) -> Positions | None:
    """The count of an op's output keeping its inputs' positions: theirs, position-free ones broadcast over the
    others'; None where one is not derived or two differ."""
    if None in counts:
        return None
    kept = set(counts) - {POSITION_FREE}
    return kept.pop() if len(kept) == 1 else POSITION_FREE if not kept else None


def largest_count(counts) -> Positions | None:
    """The scale of a sum of counts of one source: the largest; None where one is not derived or none dominates."""
    if None in counts or len({c.source for c in counts}) != 1:
        return None
    top = [c for c in counts if all(_dominates(c.scale, other.scale) for other in counts)]
    return top[0] if top else None


def position_counts(graph: Graph) -> dict[str, Positions | None]:
    """Each tensor's position count per example (`index_maps.extents`: a graph input's from its layout, an op's output
    from its inputs' through its index map, checked against its recorded layout's where both are absolute, else from
    that layout, not a pairwise tensor's: its count is its queries'); None where not derived."""
    from .index_maps import extents
    return {t.name: e.count for t, e in extents(graph).items()}


def on_sequence(graph: Graph, t) -> bool:
    """Whether ``t`` (read by name) has exactly the positions of a graph input on the sequence (no layout, or a (batch,
    `Graph.counts.seq`) lead), through ops keeping every positioned input's positions or one input's
    (`index_maps.extents`)."""
    from .index_maps import extents
    return extents(graph)[graph.tensors[t.name]].sequence


def positions_at(graph: Graph, t, building: bool = False) -> tuple[Mono, bool]:
    """P_eff over ``t``'s positions, and whether it is derived: the graph's (`Graph.positions`) on the sequence's own
    positions (`on_sequence`); the count where it is fixed (P_eff at most it) or the graph declares its growing
    sequence's positions independent. Else not derived (`assumptions.USE_EFFECTIVE_POSITIONS`): the smaller of the
    graph's and the count where comparable, else the graph's. ``building``: on a graph being built, its counts so far.
    ``t`` is read by name: a derivation's graph is a copy of the one its ops may come from."""
    from .index_maps import extents
    found = extents(graph, building)[graph.tensors[t.name]]
    if found.sequence:
        return graph.positions, True
    count = absolute(found.count)
    if count is None or count.source is not None:
        return graph.positions, False
    if count.scale == ONE or graph.positions == graph.counts.seq != ONE:      # a fixed count, or independent positions
        return count.scale, True
    return (count.scale if _dominates(graph.positions, count.scale) else graph.positions), False


def layout_positions(t, analysis: CountAnalysis) -> Positions | None:
    """The attained position count of ``t``'s recorded layout (`layout_lead`, `positive_count_scale`), its largest
    term; None where it has none or none is certified (an input's own then: a symbol, so inputs of one unresolved count
    compare equal)."""
    lead = layout_lead(t)
    if lead == ("mul",):
        return POSITION_FREE
    top = None if lead is None else largest_scale(analysis.positive(lead))
    return Positions(None, top) if top is not None else None
