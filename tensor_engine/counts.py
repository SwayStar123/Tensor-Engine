"""Per-example counts: the scale of a recorded count expression (`graph.CountExpr`), as an upper bound or as an
attained count, for `solve._use_sum_stated`; and each tensor's position count (`position_counts`)."""
from __future__ import annotations

from itertools import takewhile
from typing import NamedTuple

from .exponents import ONE, Mono, is_mono
from .graph import Dim, Graph
from .lipschitz import layout_of


class CountAnalysis:
    """Share upper-bound and attainment work for one graph snapshot, without hashing nested expressions."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self.memo = {}

    def raw(self, count) -> tuple[Mono, ...] | None:
        return self._read(count, False)

    def positive(self, count) -> tuple[Mono, ...] | None:
        return self._read(count, True)

    def _read(self, count, positive: bool) -> tuple[Mono, ...] | None:
        key = (positive, id(count))
        if key not in self.memo:
            scale = (positive_count_scale(self.graph, count, self) if positive
                     else raw_scale(self.graph, count, self))
            self.memo[key] = (count, scale)    # retain temporary expressions so their ids cannot be reused
        return self.memo[key][1]


def count_scale(graph: Graph, count, analysis: CountAnalysis | None = None) -> tuple[Mono, ...] | None:
    """`raw_scale` with each term's negative powers dropped (a count read as growing or not)."""
    scale = (analysis or CountAnalysis(graph)).raw(count)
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


def raw_scale(graph: Graph, count, analysis: CountAnalysis | None = None) -> tuple[Mono, ...] | None:
    """An upper bound on a per-example count's scale, the max of these terms, negative powers kept (a floor quotient
    may vanish only for a nonnegative numerator, and a divisor needs its exact scale; lengths have an O(1) rounding
    term): of a layout entry or `count_value` expression ("batch" grows with the batch size; the example axis is removed
    by `layout_lead`); None where it is not known (an inferred axis, a traced extent of no recorded scale, a remainder,
    a slice of a growing count from a start or to a stop it does not bound, an uncertified divisor or one with no
    largest term, a convolution whose window grows, a product exceeding `MAX_COUNT_TERMS`). Dimension and input
    extents include their executor's minimum-one clamp before any count arithmetic; bare monomials stay algebraic."""
    if analysis is None:
        return CountAnalysis(graph).raw(count)
    if count is None:
        count = graph.seq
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
        scale = graph.position_extents.get(count[1:], (None, None))[1]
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


def positive_count_scale(graph: Graph, count, analysis: CountAnalysis | None = None) -> tuple[Mono, ...] | None:
    """Certify positivity and an attained count scale, rather than divide by an upper bound. Positive leaves, sums,
    products and full forward slices preserve attainment; signed arithmetic, zero factors and other lengths/quotients
    do not certify it. None keeps `USE_SUM_NONCANCELLATION` where the resulting position count is unresolved."""
    if analysis is None:
        return CountAnalysis(graph).positive(count)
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
    if kind == "slice":
        source, start, stop, step = args
        if (start is None and stop is None
                and analysis.positive(source) is not None
                and analysis.positive(ONE if step is None else step) is not None):
            return analysis.raw(count)
    return None


def _dominates(a: Mono, b: Mono) -> bool:
    """Whether ``a`` is at least ``b`` at every size (no axis power of ``b`` above ``a``'s)."""
    return all(power >= 0 for _, power in (a - b).powers)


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


def executed_layout(t, keyed: dict) -> tuple | None:
    """``t``'s executed axes: its layout (`lipschitz.layout_of`), the default (batch, positions, *dims) where it
    records none. None where they are not known: a layout that does not place every feature dim (`layout_lead`: an
    input's, handed on by a producer that changes them), or a default one that has or may have a key axis
    (`base.key_axis`, its memo ``keyed``): a contraction's operands lay its scores out."""
    from .primitives.base import key_axis
    layout = layout_of(t)
    if layout is not None:
        return None if layout_lead(t) is None else tuple(layout)
    return ("batch", None, *t.dims) if key_axis(t, keyed) is False else None


def proved_axes(t, keyed: dict) -> tuple[tuple, bool] | None:
    """The trailing axes of ``t``'s `executed_layout` that are its own, and whether they are all of its axes: every
    axis of the default layout, a recorded one, or one handed on only by producers keeping their inputs' positions
    (`index_maps.position_map`); of any other handed-on layout, whose position axes are its input's (a selection
    shortens or removes one), the trailing feature dims. None where no layout is known."""
    from .index_maps import position_map
    layout = executed_layout(t, keyed)
    if layout is None or layout_of(t) is None:
        return None if layout is None else (layout, True)
    at = t
    while at.physical_layout is None:
        if not position_map(at.producer).keeps:
            return tuple(takewhile(t.dims.__contains__, reversed(layout)))[::-1], False
        at = at.producer.inputs[0]
    return layout, True


def arrangement(t, keyed: dict) -> tuple | None:
    """``t``'s `executed_layout`, for telling whether tensors lie along the same axes: the example axis, an only
    position axis (the same axis at any count) and each run of feature dims (a kernel's own to read) as
    placeholders. None where it is not known."""
    layout = executed_layout(t, keyed)
    if layout is None:
        return None
    axes, positions, features = [], [], list(t.dims)
    for entry in layout:
        if _example_axis(entry):
            axes.append("batch")
        elif entry not in features:
            positions.append(len(axes))
            axes.append(entry)
        else:
            features.remove(entry)      # each dim once, as `layout_lead`
            if axes[-1:] != ["features"]:
                axes.append("features")
    if len(positions) == 1:
        axes[positions[0]] = None
    return tuple(axes)


def _example_axis(entry) -> bool:
    """Whether a layout entry is the example axis: "batch", or examples joined along it (a batch concat's sum)."""
    return entry == "batch" or isinstance(entry, tuple) and entry[0] == "add" and all(map(_example_axis, entry[1:]))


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
    `Graph.seq`) lead), through ops keeping every positioned input's positions or one input's (`index_maps.extents`)."""
    from .index_maps import extents
    return extents(graph)[graph.tensors[t.name]].sequence


def _source_inputs(t) -> frozenset[str]:
    """The graph inputs ``t`` is computed from."""
    found, pending, seen = set(), [t], set()
    while pending:
        x = pending.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if x.producer is None:
            found.add(x.name)
        else:
            pending.extend(x.producer.inputs)
    return frozenset(found)


def _exact_positions(t) -> bool:
    """Whether ``t``'s derived position count is exact, not a bound: a graph input's or its own recorded layout's, or
    that of the inputs its producer keeps the positions of (one, or all). A selection of positions (a slice, a pick)
    recording no layout carries its input's count, a bound."""
    from .primitives import of
    pending, seen = [t], set()
    while pending:
        x = pending.pop()
        if id(x) in seen or x.producer is None or x.physical_layout is not None:
            continue
        seen.add(id(x))
        maps = of(x.producer).index_map(x.producer).inputs
        kept = [source for source, m in zip(x.producer.inputs, maps) if m.keeps]
        if not kept or len(kept) not in (1, len(maps)):
            return False
        pending.extend(kept)
    return True


def axis_scale(graph: Graph, t, building: bool = False) -> Mono | None:
    """The scale of the exact extent of ``t``'s first position axis, the one a pairwise kernel contracts
    (`index_maps.extents`: the sequence's for a tensor on it; one position's for a tensor with no position axis or
    with an extent a fixed count bounds); None where not derived."""
    from .index_maps import FREE, extents
    found = extents(graph, building)[graph.tensors[t.name]]
    if found.sequence:
        return graph.seq
    if found.axis is FREE:
        return ONE
    if found.axis is None:
        return None
    analysis = CountAnalysis(graph)
    return ONE if analysis.raw(found.axis) == (ONE,) else attained_scale(found.axis, analysis)


def exact_scale(graph: Graph, t, building: bool = False) -> Mono | None:
    """The scale of ``t``'s exact per-example position count, as `index_maps.extents` derives it from the layouts of
    the inputs it is computed from and the ops between (never from a count declared for it). None where not derived
    or where the derived count is a bound (`_exact_positions`)."""
    from .index_maps import extents
    found = extents(graph, building)[graph.tensors[t.name]]
    if found.sequence:
        return graph.seq
    count = absolute(found.count) if _exact_positions(graph.tensors[t.name]) else None
    return None if count is None or count.source is not None else count.scale


def position_scale(graph: Graph, t, building: bool = False) -> Mono | None:
    """`exact_scale` where ``t``'s first position axis holds all its positions (`axis_scale`). None else: the positions
    lie along a later axis too, or a recorded extent of the inputs ``t`` is computed from (`Graph.position_extents`,
    which a default layout does not read) has another scale."""
    scale = exact_scale(graph, t, building)
    if scale != axis_scale(graph, t, building):
        return None
    sources = _source_inputs(graph.tensors[t.name])
    recorded = (key for key in graph.position_extents if key[0] in sources)
    return scale if all(graph.position_extents[key][1] == scale for key in recorded) else None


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
    if count.scale == ONE or graph.positions == graph.seq != ONE:      # a fixed count, or independent positions
        return count.scale, True
    return (count.scale if _dominates(graph.positions, count.scale) else graph.positions), False


def layout_positions(t, analysis: CountAnalysis) -> Positions | None:
    """The attained position count of ``t``'s recorded layout (`layout_lead`, `positive_count_scale`), its largest
    term; None where it has none or none is certified (an input's own then: a symbol, so inputs of one unresolved count
    compare equal)."""
    lead = layout_lead(t)
    if lead == ("mul",):
        return POSITION_FREE
    scale = None if lead is None else attained_scale(lead, analysis)
    return None if scale is None else Positions(None, scale)


def attained_scale(count, analysis: CountAnalysis) -> Mono | None:
    """The largest term of count expression ``count``'s attained scale (`positive_count_scale`); None where none is
    certified or none dominates."""
    scale = analysis.positive(count)
    top = [] if scale is None else [term for term in scale if all(_dominates(term, other) for other in scale)]
    return top[0] if top else None
