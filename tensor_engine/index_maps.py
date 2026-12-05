"""The index-map domain (`dataflow`): each op's index structure (`Primitive.index_map`: per input how an output entry
reads its positions and features); from it each tensor's positions forward (`extents`: the position axis's exact
extent, the per-example count, whether they are a sequence input's own), what the loss reads of each tensor backward
(`reads`), and the position structure consumers read (`position_map`).

A read set has a distinct top: ``TOP`` (possibly none) is not ``ALL`` (every position), so an unknown read never counts
as a proven one (`solve.unproven_edges`). Positions are anchored indices (k >= 0 from the start, k < 0 from the end),
one past the extent reading nothing; a feature dim's read parts are intervals of its fraction [0, 1)."""
from __future__ import annotations

import itertools
import math
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple

from . import dataflow
from .graph import Dim, Graph, Op, Tensor, count_value, exact_count, least_count, selected_positions

MAX_LISTED = 64     # positions a read set lists at most (beyond: which not determined)
VALUES_SEARCHED = 4096      # leaf assignments `_values` tries at most (beyond: which values not determined)
EVENTUAL = 2 ** 40          # the floor standing for every length large enough (`certified_from`)
_FLOOR = ContextVar("count floor", default=1)    # the least value of a free count leaf (`_along`)


@dataclass(frozen=True)
class Reads:
    """What the loss reads of a tensor, sound at every shape: ``may`` holds every position possibly read (None: any);
    ``must`` only positions proven read wherever they exist (None: every existing one but the ``missing``, each
    nonnegative); ``some``: at every shape an existing position is proven read. Per feature dim the parts of it read
    (absent: all of it), as ((dim, ((lo, hi), ...)), ...). What is not proven is left out of ``must`` and ``some``."""
    must: frozenset | None
    may: frozenset | None
    some: bool
    features: tuple = ()
    missing: frozenset = frozenset()

    @property
    def unread(self) -> bool:
        """Proven unread: no position, or no part of a feature dim."""
        return self.may == frozenset() or any(not parts for _, parts in self.features)

    @property
    def exact(self) -> bool:
        return self.must == self.may and not self.missing

    @property
    def unknown(self) -> bool:
        """Possibly read at no position (`TOP`'s): its reads are not proven."""
        return not self.some and not self.unread


NONE = Reads(frozenset(), frozenset(), False)
ALL = Reads(None, None, True)
TOP = Reads(frozenset(), None, False)
SOME = Reads(frozenset(), None, True)       # some position, which not determined


def exactly(index: frozenset | None) -> Reads:
    return ALL if index is None else Reads(index, index, bool(index)) if index else NONE


def _union(a, b):
    return None if a is None or b is None else a | b


def _merged(parts) -> tuple:
    out = []
    for lo, hi in sorted(parts):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        elif hi > lo:
            out.append((lo, hi))
    return tuple(out)


def join(a: Reads, b: Reads) -> Reads:
    """Two readers' reads of one tensor: a feature dim's parts are joined where both read parts of it, else all."""
    if a.unread or b.unread:
        return b if a.unread else a
    ours, theirs = dict(a.features), dict(b.features)
    features = tuple((d, _merged(ours[d] + theirs[d])) for d in ours if d in theirs)
    if a.must is not None and b.must is not None:
        return Reads(a.must | b.must, _union(a.may, b.may), a.some or b.some, features)
    if a.must is None and b.must is None:
        missing = a.missing & b.missing
    else:                       # every position but those missing from it the other does not read
        every, other = (a, b) if a.must is None else (b, a)
        missing = every.missing - other.must
    return Reads(None, _union(a.may, b.may), a.some or b.some, features, missing)


# ----- the relations an op's `index_map` states -----------------------------------------------------------------------
# Output position p reads (on a pairwise tensor, its query's): "identity" p; "prefix" p and those before it;
# "across", "all" every one; "permute", "gather", "regroup" one (a bijection; untracked; an axis order); ("pick", k);
# ("slice", s); ("part", i) a positions concat's part; ("reduce", n) every one, n kept; ("table", supports) the
# positions its row's support holds (a fixed table's nonzero entries per output position); ("window", covers) some, every
# input position in some window where covers; ("block", dim) a pool's blocks; "top" not known. KEEPS keep its positions.
KEEPS = frozenset({"identity", "prefix", "across", "permute"})
FUNCTIONAL = frozenset({"identity", "permute", "gather", "regroup", "pick", "slice", "part"})     # one input position
# the other lead axes (keys, a second position axis): the same, "part" joined, "reduce" read whole and dropped, "all"
# every key a query's row has, "prefix" those at or before the query (causal; read sets track the queries' axis only,
# so the two differ in the oracle's check, `soundness._key_reads`, not in a read)
KEY_KEEPS = frozenset({"identity", "all", "prefix", "permute"})
KEY_FUNCTIONAL = frozenset({"identity", "permute", "gather", "part"})


@dataclass(frozen=True)
class Map:
    """How an output entry reads one input: its positions (``positions``, a relation above) and other lead axes
    (``keys``), and its features: ``features`` (kind, output dim, input dim, lo, hi): "place" puts the input dim at [lo,
    hi) of the output's (a feature concat), "take" reads the output dim from [lo, hi) of the input's (a feature select),
    "prefix" reads each output fraction's input prefix (a scan along the dim), "rotate" each fraction and, where a read
    position may be past the first (a rotation is the identity there), its partner half a dim away (RoPE's pairs);
    ``passes``: each entry reads its own coordinate of a dim both share (an elementwise op), else a shared dim is read
    whole. A dim named on two axes of either tensor (an (n, n) mixing's) is no one axis: it is read whole.
    ``detached``: its value flows, no gradient reads it (a stop-gradient, a constant zero). ``lag``: none of its
    positions before it is read (a constant first row, a state's factor before the state exists). ``unsure``: no read
    through it is certain (a row may show no key)."""
    positions: object = "identity"
    keys: str = "identity"
    features: tuple = ()
    passes: bool = False
    detached: bool = False
    lag: int = 0
    unsure: bool = False
    through: bool = False       # read through other ops of the graph (a marker's: its `run` takes only their result)

    @property
    def kind(self) -> str:
        return self.positions if isinstance(self.positions, str) else self.positions[0]

    @property
    def keeps(self) -> bool:
        """The output has this input's positions."""
        return self.kind in KEEPS and self.keys in KEY_KEEPS


@dataclass(frozen=True)
class IndexMap:
    """`Primitive.index_map`: per input its `Map`; ``rows``: with every input read at its own position, the distinct
    rows of a fixed table it also reads by position (1: none; None: uncounted, or fresh randomness)."""
    inputs: tuple[Map, ...]
    rows: int | None = 1


def unknown(op: Op) -> IndexMap:
    """Nothing known (the top)."""
    return IndexMap((Map("top", "top"),) * len(op.inputs), None)


def position_wise(op: Op, rows: int | None = 1) -> IndexMap:
    """Every input read at the output's position, each entry its own coordinate where the op is elementwise."""
    from .primitives import of
    return IndexMap((Map(passes=of(op).elementwise),) * len(op.inputs), rows)


@dataclass(frozen=True)
class PositionMap:
    """How an op's output positions come from its inputs' (`position_map`, its `IndexMap` read). ``rows``: with the
    output at one position (one use) a deterministic function of the inputs at that same position, the parameter and
    that position's row of a fixed table, the table's distinct rows (1: no table); None: it reads another position, an
    uncounted table or fresh randomness. ``gathers``: the output at each position is a fixed map of one input's value
    at some position. ``keeps``: it has its inputs' positions, also where it reads other positions; ``of``: it has
    input ``of``'s positions (a query's, others reading keys)."""
    rows: int | None = None
    gathers: bool = False
    keeps: bool = False
    of: int | None = None


POSITION_WISE = PositionMap(rows=1, keeps=True)


def position_map(op: Op) -> PositionMap:
    from .primitives import of
    m = of(op).index_map(op)
    own = all(x.kind == "identity" and x.keys == "identity" for x in m.inputs)
    kept = [i for i, x in enumerate(m.inputs) if x.keeps]
    keeps = bool(kept) and len(kept) == len(m.inputs)
    return PositionMap(rows=m.rows if own else None,
                       gathers=not own and all(x.kind in FUNCTIONAL and x.keys in KEY_FUNCTIONAL for x in m.inputs),
                       keeps=keeps, of=kept[0] if len(kept) == 1 and not keeps else None)


# ----- each tensor's positions (forward) ------------------------------------------------------------------------------
class _Free:
    """No position axis (a position-free tensor broadcast over every position)."""

    def __repr__(self):
        return "FREE"


FREE = _Free()


class Extent(NamedTuple):
    """A tensor's positions: its position axis's exact extent (a count expression, `graph.count_value`'s; `FREE`: no
    position axis; None: not derived), its per-example position count (`counts.Positions`; None: not derived), and
    whether they are exactly a sequence input's (`counts.on_sequence`)."""
    axis: object
    count: object
    sequence: bool


NOT_DERIVED = Extent(None, None, False)
_BUILDING: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def extents(graph: Graph, building: bool = False) -> dict[Tensor, Extent]:
    """Per tensor, its `Extent`: a graph input's from its layout; an op's output from its inputs' through its
    `IndexMap` (`_related`), its axis and count else from its recorded layout (a count both give must agree: else an
    engine bug, or (``building``: a graph being built, its extents so far) a layout not yet final, not derived)."""
    from .counts import CountAnalysis
    analysis = CountAnalysis(graph)

    def source(t):
        return _source(graph, t, analysis)

    def transfer(op, ins):
        return _transfer(op, ins, analysis, building)
    if not building:
        return dataflow.forward(graph, "position extents", source, transfer)
    value, done = _BUILDING.get(graph, ({}, 0))
    dataflow.extend(graph, value, source, transfer, graph.ops[done:])
    _BUILDING[graph] = (value, len(graph.ops))
    return value


def _source(graph: Graph, t: Tensor, analysis) -> Extent:
    from .counts import POSITION_FREE, Positions, layout_positions, layout_lead
    from .exponents import ONE
    count = layout_positions(t, analysis) or Positions(layout_lead(t) or t.name, ONE)
    layout = t.physical_layout
    sequence = layout is None or tuple(layout[:2]) == ("batch", graph.seq) and len(layout) == 2 + len(t.dims)
    return Extent(FREE if count == POSITION_FREE else _shared(graph, _input_axis(t)), count, sequence)


def _input_axis(t: Tensor):
    """A graph input's position axis extent: its layout's after the batch's (a traced one its runtime extent, which a run
    may change); None where it has none there."""
    layout = t.physical_layout
    if layout is None or len(layout) < 2 or layout[0] != "batch" or any(layout[1] is d for d in t.dims):
        return None
    return layout[1]


def _transfer(op: Op, ins: list, analysis, building: bool) -> Extent:
    from .counts import POSITION_FREE, layout_positions, absolute
    from .primitives import of
    from .primitives.base import key_axis, pairwise_contractions
    m = of(op).index_map(op)
    axis, count, sequence = _related(m, [NOT_DERIVED if e is None else e for e in ins])
    dropped = len(m.inputs) == 1 and (m.inputs[0].kind == "pick" or m.inputs[0].positions == ("reduce", None))
    if axis is None and dropped and key_axis(op.output) is False:
        axis = FREE     # its position axis dropped, no key axis left
    recorded = None if pairwise_contractions(op.output) else layout_positions(op.output, analysis)
    rule, layout = absolute(count), absolute(recorded)
    if rule is not None and layout is not None and rule.source is None and rule != layout:
        if not building:
            raise ValueError(f"{op.output.name}: its {op.kind} rule's position count {rule.scale} is not its recorded "
                             f"layout's {layout.scale} (an engine bug)")
        return Extent(axis, None, sequence)        # its layout not final: not read
    if count is None:
        count = recorded
    recorded_axis = _shared(analysis.graph, _recorded_axis(op.output))
    return Extent(FREE if count == POSITION_FREE else recorded_axis if axis is None else axis, count, sequence)


def _shared(graph: Graph, expr):
    """``expr`` with each graph input axis named by the first recording its extent law (`Graph.position_extents`, a
    known scale: equal at every shape), as `frontend` names input layouts, so one extent has one name."""
    if not isinstance(expr, tuple):
        return expr
    if expr[0] == "input":
        recorded = graph.position_extents.get(expr[1:])
        if recorded is None or recorded[1] is None:
            return expr
        return ("input", *next(key for key, extent in graph.position_extents.items() if extent == recorded))
    return (expr[0], *(_shared(graph, arg) for arg in expr[1:]))


def _recorded_axis(t: Tensor):
    """The position axis extent ``t``'s recorded layout states as a count expression (`graph.count_value`'s; a bare
    number or scale there may be a size the trace saw, not an extent at every shape); None where it states none."""
    layout = t.physical_layout
    entry = layout[1] if layout is not None and len(layout) >= 2 and layout[0] == "batch" else None
    return entry if isinstance(entry, tuple) else None


def _related(m: IndexMap, ins: list[Extent]) -> tuple:
    """(axis, count, sequence) the relations give: a positions concat's parts' sum, a pool's blocks, a slice's kept
    positions, a reduction's kept ones, else the inputs' it keeps (broadcast where it keeps every input's; one's)."""
    from .counts import POSITION_FREE, broadcast, largest_count
    axes, counts = [e.axis for e in ins], [e.count for e in ins]
    kinds = [x.kind for x in m.inputs]
    if "part" in kinds or any(x.keys == "part" for x in m.inputs):
        joined = all(k == "part" for k in kinds) and all(a not in (None, FREE) for a in axes)
        return ("add", *axes) if joined else _broadcast(axes), largest_count(counts), False
    if "block" in kinds:
        blocks = [i for i, k in enumerate(kinds) if k == "block"]
        (dim,) = {m.inputs[i].positions[1] for i in blocks}
        kept, axis = broadcast([counts[i] for i in blocks]), _broadcast([axes[i] for i in blocks])
        return (None if axis in (None, FREE) else ("floordiv", axis, dim),
                None if kept is None else kept._replace(scale=kept.scale - dim.size), False)
    if kinds == ["reduce"]:
        return m.inputs[0].positions[1], None, False
    if kinds == ["table"]:
        return len(m.inputs[0].positions[1]), None, False
    if kinds == ["slice"]:
        index = m.inputs[0].positions[1]
        bounds = (index.start, index.stop, index.step)
        literal = all(b is None or isinstance(b, int) and not isinstance(b, bool) for b in bounds)
        return ("slice", axes[0], *bounds) if literal and axes[0] not in (None, FREE) else None, None, False
    kept = [i for i, x in enumerate(m.inputs) if x.keeps]
    if kept and len(kept) == len(ins):
        positioned = [e for e in ins if e.count != POSITION_FREE]
        return _broadcast(axes), broadcast(counts), bool(positioned) and all(e.sequence for e in positioned)
    if len(kept) == 1:
        return ins[kept[0]]
    return NOT_DERIVED


def _broadcast(axes: list):
    """The extent of positions kept from inputs of extents ``axes``: the one they share, one of exactly one position
    broadcast against the others'; one of at least two positions, which the others match or broadcast against; None
    where not derived."""
    placed = [a for a in axes if a is not FREE]
    if not placed:
        return FREE
    if wide := [a for a in placed if a is not None and _least(a) >= 2]:
        return wide[0]
    found = {a for a in placed if not _one(a)} or set(placed)
    return found.pop() if len(found) == 1 and None not in found else None


def _one(extent) -> bool:
    return extent is not FREE and extent is not None and exact_count(extent) == 1


def _least(extent) -> int:
    """A lower bound on ``extent`` at every shape: its value with each free leaf at its least where it grows with them
    (`_monotone`), else `graph.least_count`'s; none for a position-free or underived one."""
    if extent is FREE or extent is None:
        return 0
    return count_value(extent, _lowest) if _monotone(extent) else least_count(extent)


def _lowest(leaf) -> int:
    """A count leaf's least value: a fixed dim's extent; a graph input's axis, the sequence, the batch and a growing dim
    have at least one entry (`counts.raw_scale`: the executors clamp a traced axis to one at least), and within
    `_along` at least its floor."""
    return leaf.extent if isinstance(leaf, Dim) and leaf.extent is not None else _FLOOR.get()


@contextmanager
def _along(floor: int):
    """Count arithmetic with every count the graph leaves free at least ``floor``."""
    token = _FLOOR.set(floor)
    try:
        yield
    finally:
        _FLOOR.reset(token)


def _leaves(expr) -> list:
    """The free leaves of a count expression (none fixed at every shape), each once."""
    if isinstance(expr, (int, float, Fraction)) or isinstance(expr, Dim) and expr.extent is not None:
        return []
    if not isinstance(expr, tuple) or expr[0] == "input":
        return [expr]
    found = []
    for arg in expr[1:] if expr[0] != "slice" else (expr[1], *(b for b in expr[2:] if b is not None)):
        found += [leaf for leaf in _leaves(arg) if leaf not in found]
    return found


def _monotone(expr) -> bool:
    """Whether a count expression is nondecreasing in each free leaf: sums, products, a numerator, a source's slice of
    positive step not from the end to a fixed stop, a resize, a convolution's or pool's source (`graph.count_value`)."""
    if not isinstance(expr, tuple) or expr[0] == "input":
        return True
    kind, *args = expr
    fixed = all(not _leaves(arg) for arg in args[1:])      # a None operand is the sequence length
    if kind in ("add", "mul"):
        return all(_monotone(arg) for arg in args)
    if kind == "slice":
        start, stop, step = args[1:]
        bounds = all(b is None or not _leaves(b) for b in args[1:])     # here a None bound is absent
        from_end = start is not None and start < 0 and stop is not None and stop >= 0
        return bounds and (step is None or step > 0) and not from_end and _monotone(args[0])
    if kind in ("floordiv", "resize", "conv", "pool"):
        return fixed and _monotone(args[0])
    return not _leaves(expr)


def _values(expr, bound: int) -> frozenset | None:
    """The values at most ``bound`` a count expression takes at some shape, its free leaves independent; None where not
    determined (not `_monotone`, or more assignments than `VALUES_SEARCHED`). Nondecreasing in each leaf, it exceeds
    ``bound`` at every assignment past a leaf's first value that does with the others at their least."""
    leaves = _leaves(expr)
    if not _monotone(expr):
        return None

    def at(assigned: dict) -> int:
        return count_value(expr, lambda leaf: assigned[leaf] if leaf in assigned else _lowest(leaf))
    ranges = []
    for leaf in leaves:
        end = _lowest(leaf)
        while at({leaf: end}) <= bound:
            end += 1
            if end - _lowest(leaf) > VALUES_SEARCHED:
                return None
        ranges.append(range(_lowest(leaf), end))
    if math.prod(len(r) for r in ranges) > VALUES_SEARCHED:
        return None
    return frozenset(v for values in itertools.product(*ranges) if (v := at(dict(zip(leaves, values)))) <= bound)


# ----- what the loss reads (backward) ---------------------------------------------------------------------------------
def _positions(m: Map, out: Reads, extent, out_extent, parts, same: bool) -> Reads:
    """The input positions ``m`` reads for the output's ``out``, from the input's and the output's extents (None: not
    derived, `FREE`: no position axis; ``same``: its extent proven the output's, it the op's only positioned input or
    one of at least two positions, which cannot be the broadcast one) and a positions concat's part extents."""
    kind = m.kind
    if out.unread or m.detached:
        return NONE
    if kind == "top":
        return TOP
    if kind == "all":           # every position where the output's every one is read, else some (which: not known)
        return TOP if not out.some else replace(ALL, missing=out.missing) if out.must is None else SOME
    if kind in ("across", "reduce"):
        return replace(ALL, missing=out.missing) if out.some else TOP
    if extent is FREE or kind in ("identity", "prefix") and _one(extent) and not _one(out_extent):
        return ALL if out.some else TOP         # its entries read wherever the output is: all, if any is
    if kind in ("identity", "prefix"):
        if same or extent is not None and extent == out_extent:
            found = out
        else:
            # read whether it broadcasts (its one position: anchors 0 and -1 alike, read only where some output one
            # is) or matches
            one = frozenset() if out.may is None or out.may & {0, -1} else frozenset({0})
            may = _union(out.may, one)
            found = (Reads(None if out.must is None else out.must & {0, -1}, may, True, missing=out.missing)
                     if out.some else Reads(frozenset(), may, False))
        return found if kind == "identity" else _caused(found, _least(extent))
    if out.must is None and not out.missing and (kind in ("permute", "regroup") or kind == "window"
                                                 and m.positions[1]):
        return ALL
    if kind in ("permute", "regroup", "gather", "window", "block"):
        return SOME if out.some else TOP
    if kind == "table":
        return _tabled(m.positions[1], out)
    if kind == "pick":
        k = frozenset({m.positions[1]})     # exists wherever the op runs (an index past the extent raises)
        return exactly(k) if out.some else Reads(frozenset(), k, False)
    if kind == "slice":
        return _sliced(m.positions[1], out, extent)
    return _part(m.positions[1], out, parts)


def _caused(found: Reads, least: int) -> Reads:
    """A causal read of ``found``: each position at or before one read, certain where a certain one is at or after it
    at every extent (one of at least ``least`` positions holding it)."""
    if found.must is not None or not found.missing:
        return Reads(found.must, _before(found.may), found.some)
    missing = frozenset(q for q in found.missing if (end := max(q + 1, least)) - q <= len(found.missing)
                        and all(p in found.missing for p in range(q, end)))
    return Reads(None, _before(found.may), found.some, missing=missing)


def _tabled(supports: tuple, out: Reads) -> Reads:
    """The input positions a fixed table's output rows ``out`` read: the union of their rows' supports (an empty row
    reads none)."""
    n = len(supports)

    def columns(rows):
        return frozenset().union(*(supports[k % n] for k in rows if -n <= k < n))
    must = columns(set(range(n)) - out.missing) if out.must is None else columns(out.must)
    may = columns(range(n)) if out.may is None else columns(out.may)
    return Reads(must, may, out.some and bool(must)) if may else NONE


def _before(may):
    """The positions a causal read of ``may`` reaches: each at or before one of them."""
    if may is None or any(k < 0 for k in may) or may and max(may) >= MAX_LISTED:
        return None
    return frozenset(range(max(may) + 1)) if may else may


def _sliced(index: slice, out: Reads, extent) -> Reads:
    """The input positions a slice of the position axis reads for the output's ``out``. Through an open slice from k a
    listed read shifts at any extent (p >= 0 to p + k; one from the end stays); a whole read keeps its ``missing``
    shifted, the positions before k added (listed at an exact extent). Others are placed where the extent cannot shift
    them, else some or unknown."""
    if index in (slice(None), slice(0, None)):
        return out
    start, step = index.start, index.step
    if (type(start) is int and 0 < start <= MAX_LISTED and index.stop is None
            and (step is None or type(step) is int and step == 1)):
        if out.must is not None:    # one from the end is the input's only where the output is never empty
            def moved(ks):
                return None if ks is None else frozenset(k + start if k >= 0 else k for k in ks)
            kept = frozenset(k for k in out.must if k >= 0 or _least(extent) >= start - k)
            return Reads(moved(kept), moved(out.may), out.some, out.features)    # an output position's is the input's
        exact = None if extent is None else exact_count(extent)
        shifted = frozenset(k + start for k in out.missing)
        if exact is not None and exact <= start:
            return NONE
        if exact is not None and exact <= MAX_LISTED:   # each from start on, certain but where the output's missing
            kept = frozenset(range(start, exact))
            return Reads(kept - shifted, kept, out.some and bool(kept - shifted), out.features)
        return replace(out, missing=frozenset(range(start)) | shifted)
    picked = selected_positions(index)
    if not out.exact or picked is None:
        return SOME if out.some else TOP
    if out.must is None:        # every kept position: clamped to an exact extent, else each picked one that exists
        exact = None if extent is None else exact_count(extent)
        if exact is not None:   # the first `exact` from the start, or the last from the end (picked[-0:] keeps all)
            kept = picked[:exact] if picked.start >= 0 else picked[-exact:] if exact else range(0)
            return exactly(frozenset(p for p in kept if -exact <= p < exact))
        some = _exists(frozenset((picked[0], picked[-1])) if picked else frozenset(), extent)
        if len(picked) > MAX_LISTED:
            return SOME if some else TOP
        return Reads(frozenset(picked), frozenset(picked), some)
    if any(k < 0 for k in out.must) or (picked and picked[0] < 0):    # a clamp to the extent shifts these
        return SOME if out.some else TOP
    found = frozenset(picked[k] for k in out.must if k < len(picked))
    return Reads(found, found, out.some and bool(found))


def _lagged(read: Reads, lag: int, extent) -> Reads:
    """``read`` without its positions before ``lag``: one counted from the end kept certain only past lag within the
    least extent; every one, but those. Some is left where a kept one exists, or none possible is dropped."""
    if not lag or read.unread:
        return read
    if read.must is None:
        return replace(read, missing=read.missing | frozenset(range(lag)))
    least = _least(extent)
    must = frozenset(k for k in read.must if (k if k >= 0 else least + k) >= lag)
    may = None if read.may is None else frozenset(k for k in read.may if k < 0 or k >= lag)
    kept = read.some and read.may is not None and all(k >= lag for k in read.may)
    return NONE if may == frozenset() else Reads(must, may, kept or _exists(must, extent))


def _place(k: int, parts) -> tuple | None:
    """(the part, its index there, whether it certainly exists) a positions concat's anchored index ``k`` falls in:
    from its side, within a part's least extent or past its exact one, and in the last part from that side otherwise
    (past it, it reads nothing); None where an extent not exact leaves the part undecided."""
    side = list(range(len(parts))) if k >= 0 else list(reversed(range(len(parts))))
    local = k if k >= 0 else -k - 1         # its index counted from its side
    for j in side:
        if local < _least(parts[j]) or j == side[-1]:
            return j, local if k >= 0 else -local - 1, local < _least(parts[j])
        if (exact := exact_count(parts[j])) is None:
            return None
        local -= exact
    return None


def _part(i: int, out: Reads, parts) -> Reads:
    """Part ``i``'s positions of a positions concat read for the output's ``out``; one not placed: unknown."""
    if out.must is None:
        return _part_whole(i, out.missing, parts)
    if not out.exact:
        return TOP
    found, some = set(), False
    for k in out.must:
        placed = _place(k, parts)
        if placed is None:
            return TOP
        if placed[0] == i:
            found.add(placed[1])
            some |= placed[2]
    return Reads(frozenset(found), frozenset(found), some) if found else NONE


def _part_whole(i: int, missing: frozenset, parts) -> Reads:
    """Part ``i``'s positions of a concat read at every position but ``missing``: missing, each a missing one is at some
    offset the parts before it sum to (`_values`); unknown where those offsets are not determined."""
    if not missing:
        return ALL
    known = all(p is not None and p is not FREE for p in parts[:i])
    offsets = _values(("add", 0, *parts[:i]), max(missing)) if known else None
    if offsets is None:
        return TOP
    return Reads(None, None, True, missing=frozenset(k - o for k in missing for o in offsets if o <= k))


def _features(m: Map, out: Reads, x: Tensor, y: Tensor) -> tuple:
    """The input's feature parts ``m`` reads for the output's ``out``: placed or taken ones mapped, a shared dim's
    passed (a dim both name once: a repeated one, e.g. an (n, n) mixing's, is not one axis), each part of a dim the
    output does not read at all read whole (absent)."""
    found = []
    related = set()
    for kind, out_dim, in_dim, lo, hi in m.features:
        related.add(in_dim)
        parts = dict(out.features).get(out_dim, ((0, 1),))      # absent: the whole dim
        if x.dims.count(in_dim) != 1 or y.dims.count(out_dim) != 1:
            continue
        if kind == "place":     # its fraction x lands at lo + x (hi - lo) of the output's
            found.append((in_dim, _merged(((max(a, lo) - lo) / (hi - lo), (min(b, hi) - lo) / (hi - lo))
                                          for a, b in parts if min(b, hi) > max(a, lo))))
        elif kind == "prefix":
            found.append((in_dim, _merged((Fraction(0), b) for a, b in parts)))
        elif kind == "rotate":
            rotated = out.may is None or bool(out.may - {0})
            found.append((in_dim, _merged([*parts, *(p for part in parts if rotated for p in _partner(part))])))
        else:                   # the output's fraction y reads lo + y (hi - lo) of the input's
            found.append((in_dim, _merged((lo + a * (hi - lo), lo + b * (hi - lo)) for a, b in parts)))
    shared = [(d, parts) for d, parts in out.features
              if m.passes and x.dims.count(d) == 1 and y.dims.count(d) == 1 and d not in related]
    return tuple(found + shared)


def _partner(part: tuple) -> tuple:
    """The parts half a dim away from ``part`` (fractions of [0, 1)): [0, 1/2) and [1/2, 1) swapped."""
    half = Fraction(1, 2)
    a, b = part
    return tuple((lo + half, hi + half) if hi <= half else (lo - half, hi - half)
                 for lo, hi in ((a, min(b, half)), (max(a, half), b)) if hi > lo)


def pulled(graph: Graph, op: Op, out: Reads) -> list[Reads]:
    """Per input of ``op``, what its `Primitive.index_map` reads of it for the output's ``out``, at every length."""
    spans = _spans(graph)
    return _pulled(op, out, spans, _floors(graph, spans, 1))


def _spans(graph: Graph) -> dict:
    """Per tensor, its position axis extent (`extents`, derived at every length)."""
    return {t: e.axis for t, e in extents(graph).items()}


def _floors(graph: Graph, spans: dict, floor: int) -> dict:
    """Per tensor, its least position count with each free count at least ``floor`` (None: no positions). An
    underived input's is a free count; an op's underived axis has an input's where it keeps its positions, one where it
    regroups or covers with windows an input's that has one."""
    def least(op, ins):
        from .primitives import of
        if spans[op.output] is not None:
            return None if spans[op.output] is FREE else _least(spans[op.output])
        # a kept input's positions are the output's; a regroup or covering windows leave at least one
        return max((n if m.keeps else min(n, 1) for m, n in zip(of(op).index_map(op).inputs, ins)
                    if n is not None and (m.keeps or m.kind == "regroup" or m.positions == ("window", True))), default=0)
    with _along(floor):
        return dataflow.forward(graph, f"position floors from {floor}", lambda t: None if spans[t] is FREE else
                                floor if spans[t] is None else _least(spans[t]), least)


def _pulled(op: Op, out: Reads, spans: dict, floors: dict) -> list[Reads]:
    from .primitives import of
    found = []
    positioned = [x for x in op.inputs if spans[x] is not FREE]
    parts = [spans[x] for x in op.inputs]
    for x, m in zip(op.inputs, of(op).index_map(op).inputs):
        # its extent is the output's where it is the only positioned input, or it has at least two positions (not
        # the one-position side of a broadcast)
        same = len(positioned) == 1 or spans[x] not in (None, FREE) and _least(spans[x]) >= 2
        reads = _lagged(_positions(m, out, spans[x], spans[op.output], parts, same), m.lag, spans[x])
        if m.unsure and not reads.unread:
            reads = Reads(frozenset(), reads.may, False)
        if not reads.unread and any(kind == "rotate" for kind, *_ in m.features) and (out.may is None or out.may - {0}):
            reads = _identity_at_first(reads, spans[x])
        reads = _proven(reads, floors[x])
        found.append(reads if reads.unread else replace(reads, features=_features(m, out, x, op.output)))
    return found


def _proven(read: Reads, least: int | None) -> Reads:
    """``read`` claiming some position only where one is proven: under ``must`` None, one of the ``least`` the tensor
    has at every shape not missing (None: no position axis, its entries read)."""
    if read.must is not None or not read.some or least is None:
        return read
    return read if sum(1 for k in read.missing if k < least) < least else replace(read, some=False)


def _exists(must: frozenset, extent) -> bool:
    """Whether a listed position exists at every shape (within the extent's least, from its side)."""
    least = _least(extent)
    return any(k < least if k >= 0 else -k <= least for k in must)


def _identity_at_first(read: Reads, extent) -> Reads:
    """``read`` with its first position no longer certain (`_lagged` by one, still possible): a rotation is the
    identity there, so a partner half (read with every other feature) is not; the read sets hold no position per
    feature."""
    lagged = _lagged(read, 1, extent)
    return replace(read, must=lagged.must, some=lagged.some, missing=lagged.missing)


def reads(graph: Graph, cut=frozenset()) -> tuple[dict[Tensor, Reads], dict]:
    """(per tensor, what the loss reads of it; per edge (id(op), input index), what it reads), through no ``cut``
    edge: ``may`` and features at every length (floor 1), ``must``, ``missing`` and ``some`` at every length from
    `certified_from`'s on."""
    possible, certain = _reads_at(graph, cut, 1), _reads_at(graph, cut, certified_from(graph, cut))
    return tuple({key: replace(certain[i][key], may=read.may, features=read.features) for key, read in found.items()}
                 for i, found in enumerate(possible))


def certified_from(graph: Graph, cut=frozenset()) -> int:
    """L0: the least floor on every free count from which the certain reads (``must``, ``missing``, ``some``) are
    those at every larger one (`EVENTUAL`'s). Each transfer's arithmetic is nondecreasing in the counts' least values,
    so the certain reads only grow with the floor, and a doubling search and a bisection find it."""
    from .rule_memo import once

    def certain(floor: int) -> list:
        return [(r.must, r.missing, r.some) for found in _reads_at(graph, cut, floor) for r in found.values()]

    def search() -> int:
        target, low, high = certain(EVENTUAL), 0, 1
        while high < EVENTUAL and certain(high) != target:
            low, high = high, 2 * high
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (low, middle) if certain(middle) == target else (middle, high)
        return high
    return once(("certified from", graph, cut), graph, search)


def least_built(graph: Graph) -> int | None:
    """The least size over the traced builds (`Graph.least_built`) of a count the position extents read (None: none
    recorded)."""
    read = {leaf.name if isinstance(leaf, Dim) else leaf for extent in _spans(graph).values()
            if extent is not None and extent is not FREE for leaf in _leaves(extent)}
    return min((n for leaf, n in graph.least_built.items() if leaf in read), default=None)


def _reads_at(graph: Graph, cut, floor: int) -> tuple[dict, dict]:
    """`reads` with each free count at least ``floor``: sound at every such length."""
    spans = _spans(graph)
    floors = _floors(graph, spans, floor)
    seeds = {t: _proven(ALL, floors[t]) for t in graph.loss_inputs}
    with _along(floor):
        return dataflow.backward(graph, f"index reads from {floor}", seeds,
                                 lambda op, out: _pulled(op, out, spans, floors), join, NONE, cut)
