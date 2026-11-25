"""Per-example counts: the scale of a recorded count expression (`graph.CountExpr`), as an upper bound or as an
attained count, for `solve._use_sum_stated`; and each tensor's position count (`position_counts`)."""
from __future__ import annotations

import weakref
from typing import NamedTuple

from .exponents import ONE, Mono, is_mono
from .graph import Dim, Graph, count_value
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
    if "batch" in lead:
        lead.remove("batch")
    for dim in t.dims:
        if dim not in lead:
            return None
        lead.remove(dim)
    return ("mul", *lead)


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


class _Counted:
    """A graph's position counts (`position_counts`) and its tensors `on_sequence`, extended over the ops appended
    since (a graph only grows by appending)."""

    def __init__(self):
        self.counts: dict[str, Positions | None] = {}
        self.sequence: set[str] = set()
        self.ops = 0

    def extend(self, graph: Graph, building: bool = False) -> "_Counted":
        """Count the new tensors; a rule disagreeing with a recorded layout is an engine bug, or (``building``) a
        layout not yet final there, as an input not yet counted is one not yet produced: not derived."""
        from .primitives import of
        from .primitives.base import pairwise_contractions
        analysis, counts = CountAnalysis(graph), self.counts
        for t in graph.tensors.values():
            if t.producer is None and t.name not in counts:
                counts[t.name] = _layout_positions(t, analysis) or Positions(layout_lead(t) or t.name, ONE)
                layout = t.physical_layout
                if layout is None or tuple(layout[:2]) == ("batch", graph.seq) and len(layout) == 2 + len(t.dims):
                    self.sequence.add(t.name)
        for op in graph.ops[self.ops:]:
            derived = of(op).position_count(op, [counts[x.name] if not building else counts.get(x.name)
                                                 for x in op.inputs])
            recorded = None if pairwise_contractions(op.output) else _layout_positions(op.output, analysis)
            rule, layout = absolute(derived), absolute(recorded)
            disagree = rule is not None and layout is not None and rule.source is None and rule != layout
            if disagree and not building:
                raise ValueError(f"{op.output.name}: its {op.kind} rule's position count {rule.scale} is not its "
                                 f"recorded layout's {layout.scale} (an engine bug)")
            counts[op.output.name] = None if disagree else derived or recorded
            positions = of(op).position_map(op)
            positioned = [x.name for x in op.inputs if counts.get(x.name) != POSITION_FREE]
            if (positions.of is not None and op.inputs[positions.of].name in self.sequence
                    or positions.of is None and positions.keeps and positioned and set(positioned) <= self.sequence):
                self.sequence.add(op.output.name)
        self.ops = len(graph.ops)
        return self


_BUILDING: "weakref.WeakKeyDictionary[Graph, _Counted]" = weakref.WeakKeyDictionary()


def position_counts(graph: Graph) -> dict[str, Positions | None]:
    """Each tensor's position count per example: a graph input's from its layout, an op's output from its inputs'
    (`Primitive.position_count`; checked against its recorded layout's, where both are absolute), else from that layout
    (not a pairwise tensor's: its count is its queries'); None where not derived."""
    return _Counted().extend(graph).counts


def _memo(graph: Graph) -> _Counted:
    from .rule_memo import once
    return once(("position counts", graph), graph, lambda: _Counted().extend(graph))


def memo_position_counts(graph: Graph) -> dict[str, Positions | None]:
    """`position_counts`, once per derivation (`rule_memo.once`)."""
    return _memo(graph).counts


def on_sequence(graph: Graph, t) -> bool:
    """Whether ``t`` has exactly the positions of a graph input on the sequence (no layout, or a (batch, `Graph.seq`)
    lead), through ops keeping every positioned input's positions or one input's (`PositionMap.keeps`, `.of`)."""
    return t.name in _memo(graph).sequence


def positions_at(graph: Graph, t, building: bool = False) -> tuple[Mono, bool]:
    """P_eff over ``t``'s positions, and whether it is derived: the graph's (`Graph.positions`) on the sequence's own
    positions (`on_sequence`); the count where it is fixed (P_eff at most it) or the graph declares its growing
    sequence's positions independent. Else not derived (`assumptions.USE_EFFECTIVE_POSITIONS`): the smaller of the
    graph's and the count where comparable, else the graph's. ``building``: on a graph being built, its counts so far."""
    counted = _BUILDING.setdefault(graph, _Counted()).extend(graph, building=True) if building else _memo(graph)
    if t.name in counted.sequence:
        return graph.positions, True
    count = absolute(counted.counts.get(t.name))
    if count is None or count.source is not None:
        return graph.positions, False
    if count.scale == ONE or graph.positions == graph.seq != ONE:      # a fixed count, or independent positions
        return count.scale, True
    return (count.scale if _dominates(graph.positions, count.scale) else graph.positions), False


def _layout_positions(t, analysis: CountAnalysis) -> Positions | None:
    """The attained position count of ``t``'s recorded layout (`layout_lead`, `positive_count_scale`), its largest
    term; None where it has none or none is certified (an input's own then: a symbol, so inputs of one unresolved count
    compare equal)."""
    lead = layout_lead(t)
    if lead == ("mul",):
        return POSITION_FREE
    scale = None if lead is None else analysis.positive(lead)
    top = [] if scale is None else [term for term in scale if all(_dominates(term, other) for other in scale)]
    return Positions(None, top[0]) if top else None
