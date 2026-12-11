"""The index-map domain (`dataflow`): each op's index structure (`Primitive.index_map`: per input how an output entry
reads its positions and features); from it each tensor's positions forward (`extents`: the position axis's exact
extent, the per-example count, whether they are a sequence input's own), what the loss reads of each tensor backward
(`reads`), and the position structure consumers read (`position_map`).

A read set has a distinct top: ``TOP`` (possibly none) is not ``ALL`` (every position), so an unknown read never counts
as a proven one (`solve.unproven_edges`). Positions are anchored indices (k >= 0 from the start, k < 0 from the end),
one past the extent reading nothing; a feature dim's read parts are intervals of its fraction [0, 1).

Each op's transfer (what it reads of each input for its output's read), the join of two readers' reads and the count
arithmetic certainty rests on run in the verified core (`formal/TensorEngine/Core/Reads.lean`; soundness statements
in `Proofs/Core/Reads*.lean`); the graph walk, `extents` and the floors stay here. Without the core every read is `TOP`,
certain nowhere and possibly everywhere (`core.UNAVAILABLE` is stated)."""
from __future__ import annotations

import functools
import weakref
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

from . import core, dataflow
from .checks import Fired
from .errors import UnprovedJoinExtents, UnprovedJoinRoles, UnsupportedMeasurementError, UnsupportedSelector
from .graph import Dim, Graph, JoinLayout, Op, Tensor, exact_count
from .physical_layout import factors

EVENTUALLY = None           # the floor a transfer runs at for every length large enough (`certified_from`)


@dataclass(frozen=True)
class Reads:
    """What the loss reads of a tensor, sound at every shape: ``may`` holds every position possibly read (None: any);
    ``must`` only positions proven read wherever they exist (None: every existing one but the ``missing``, each
    nonnegative); ``some``: at every shape an existing position is proven read. Per feature dim the parts of it read
    (absent: all of it), as ((dim, ((lo, hi), ...)), ...). What is not proven is left out of ``must`` and ``some``.
    ``blocks``: where readers pair different positions with different features, the product reads whose union it is
    (`join`), pulled each on its own. Its own fields are then their projections, not a product: a position certain
    at some feature, a feature part read at some position."""
    must: frozenset | None
    may: frozenset | None
    some: bool
    features: tuple = ()
    missing: frozenset = frozenset()
    blocks: tuple = ()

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
    auxiliary: tuple[int, ...] = ()  # storage axes private to this read (e.g. entries of a depth stack)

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
    order: tuple[int, ...] | None = None  # unary storage permutation
    selection: tuple | None = None       # unary storage-axis pick/slice
    pairs_of: tuple[int, int] | None = None  # inputs providing the query and key axes
    reduction: tuple[tuple[int, ...], bool] | None = None  # input 0's reduced storage axes, keepdims
    query_join: tuple[int, ...] = ()  # these operands share physical query axis 1, but not their key relation
    layout_from: int | None = None   # this input's axes determine the output's storage
    write: bool = False              # operand 1 must fit stream 0; the primitive guards its direct runner


def unknown(op: Op) -> IndexMap:
    """Nothing known (the top)."""
    return IndexMap((Map("top", "top"),) * len(op.inputs), None)


def position_wise(op: Op, rows: int | None = 1, *, auxiliary: tuple[tuple[int, ...], ...] = ()) -> IndexMap:
    """Every input read at the output's position, each entry its own coordinate where the op is elementwise."""
    from .primitives import of
    return IndexMap(tuple(Map(passes=of(op).elementwise, auxiliary=axes)
                          for axes in auxiliary or ((),) * len(op.inputs)), rows)


class JoinAxis(NamedTuple):
    role: str
    extent: object


class JoinOperand(NamedTuple):
    index: int
    axes: tuple[JoinAxis, ...]
    auxiliary: tuple[int, ...]


class _Storage(NamedTuple):
    axes: tuple[JoinAxis, ...] | None
    pair_free: bool
    picked_key: bool = False


def normalize_selector(name, selection):
    """Use one supported representation for both storage transfer and executed indexing."""
    def integer(x):
        return isinstance(x, Integral) and not isinstance(x, bool)

    if isinstance(selection, (tuple, list)) and len(selection) == 2 and integer(selection[0]):
        axis, index = selection
        if integer(index):
            return int(axis), int(index)
        if isinstance(index, slice) and all(x is None or integer(x) for x in (index.start, index.stop, index.step)):
            if index.step is None or index.step > 0:
                return int(axis), slice(int(index.start or 0), None if index.stop is None else int(index.stop),
                                        int(index.step or 1))
        if isinstance(index, (list, tuple)):
            if all(isinstance(k, bool) for k in index):
                return int(axis), list(index)
            if all(integer(k) for k in index):
                return int(axis), [int(k) for k in index]
    raise UnsupportedSelector(f"{name}: unsupported position selector {selection!r}")


def _recorded_join_axes(t: Tensor):
    layout = t.physical_layout
    if layout is None:
        return None
    positions = [i for i, a in enumerate(layout)
                 if a != "batch" and not all(isinstance(d, Dim) for d in factors(a))]
    position_role = "position" if len(positions) == 1 else "unknown"
    return tuple(JoinAxis("batch" if a == "batch" else position_role if i in positions else "feature",
                          a if isinstance(a, (int, Dim, tuple, str)) else ("input", t.name, i))
                 for i, a in enumerate(layout))


def _join_positions(axes):
    return tuple(a for a in axes if a.role != "feature")


def _source_extent(storage):
    axes = storage.axes or ()
    return axes[1].extent if tuple(a.role for a in axes[:2]) == ("batch", "position") else None


def _selected_axes(source, selection):
    axis, index = selection
    if not -len(source) <= axis < len(source):
        return None
    axes = list(source)
    old = axes[axis]
    if isinstance(index, Integral):
        del axes[axis]
    elif isinstance(index, slice):
        start, stop, step = index.start or 0, index.stop, index.step or 1
        extent = old.extent if (start, stop, step) == (0, None, 1) else ("slice", old.extent, start, stop, step)
        axes[axis] = JoinAxis(old.role, extent)
    elif isinstance(index, (list, tuple)):
        count = sum(index) if all(isinstance(k, bool) for k in index) else len(index)
        axes[axis] = JoinAxis(old.role, count)
    else:
        return None
    return tuple(axes)


def _project_storage(source, m, features):
    if m.order is not None:
        rank = len(source)
        if any(not -rank <= i < rank for i in m.order) or sorted(i % rank for i in m.order) != list(range(rank)):
            return None
        return tuple(source[i] for i in m.order)
    if m.selection is not None:
        return _selected_axes(source, m.selection)
    reduced, keepdim = m.reduction
    reduced = {i % len(source) for i in reduced}
    return tuple(a if i not in reduced else JoinAxis(a.role, 1) for i, a in enumerate(source)
                 if (i not in reduced or keepdim) and (features is None or a.role != "feature"))


def _kept_storage(t, op, m, ins, features):
    kept = [(i, x.axes) for i, (relation, x) in enumerate(zip(m.inputs, ins)) if relation.keeps]
    if not kept or any(axes is None for _, axes in kept):
        return None
    positions = [_join_positions(axes) for _, axes in kept]
    if any(not _equal_axes(axes, positions[0]) for axes in positions[1:]):
        return None
    recorded = _recorded_join_axes(t)
    if recorded is None:
        recorded = next((axes for i, axes in kept if op.inputs[i].dims == t.dims), None)
    if recorded is None:
        return (*positions[0], *features)
    if len(positions[0]) != len(_join_positions(recorded)):
        return None
    carried = iter(positions[0])
    return tuple(a if a.role == "feature" else next(carried) for a in recorded)


def _storage_transfer(t, op, m, ins):
    """Only score maps create pair axes; opaque transforms never prove their removal."""
    pair_free = all(x.pair_free for x in ins)
    picked = any(x.picked_key for x in ins)
    features = tuple(JoinAxis("feature", d) for d in t.dims)
    if m.pairs_of is not None:
        q, k = (_source_extent(ins[i]) for i in m.pairs_of)
        return _Storage((JoinAxis("batch", "batch"), JoinAxis("position", q), JoinAxis("key", k), *features), False)
    if m.layout_from is not None:
        return ins[m.layout_from]
    if m.order is not None or m.selection is not None or m.reduction is not None:
        source = ins[0].axes
        if not source:
            return _Storage(None, pair_free)
        # A multi-input reduction such as attention takes its features from the value operand.
        new_features = features if m.reduction is not None and len(ins) > 1 else None
        axes = _project_storage(source, m, new_features)
        others_free = all(x.pair_free for x in ins[1:])
        if (axes is not None and others_free and any(a.role == "key" for a in source)
                and all(a.role != "key" for a in axes)):
            pair_free = True
            picked = picked or m.selection is not None
        return _Storage(None if axes is None else (*axes, *(new_features or ())), pair_free, picked)
    return _Storage(_kept_storage(t, op, m, ins, features), pair_free, picked)


def _join_storage(t, memo):
    """A raw graph input declares no pair axis only with at most one non-batch position axis."""
    from .primitives import of

    stack = [t]
    while stack:
        x = stack[-1]
        op = x.producer
        if x not in memo:
            if op is None:
                axes = _recorded_join_axes(x)
                memo[x] = _Storage(axes, axes is not None
                                   and sum(a.role != "batch" for a in _join_positions(axes)) <= 1)
            elif pending := [y for y in op.inputs if y not in memo]:
                stack.extend(pending)
                continue
            else:
                memo[x] = _storage_transfer(x, op, of(op).index_map(op), [memo[y] for y in op.inputs])
        stack.pop()
    return memo[t]


def _nonbatch(axes):
    return axes[1:] if axes and axes[0].role == "batch" else axes


def _equal_extent(a, b):
    """Structural equality of extent expressions, or equality of exact constants; never a sampled length."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    fixed = exact_count(a)
    return fixed is not None and fixed == exact_count(b)


def _same_roles(a, b):
    return len(a) == len(b) and all(x.role == y.role != "unknown" for x, y in zip(a, b))


def _equal_axes(a, b):
    return _same_roles(a, b) and all(_equal_extent(x.extent, y.extent) for x, y in zip(a, b))


def _alignment(m):
    if m.query_join:
        return [(i, m.inputs[i]) for i in m.query_join]
    return [(i, read) for i, read in enumerate(m.inputs)
            if read.kind == read.keys == "identity" and not read.through]


def _batch_optional(write, pair_free):
    """Only pair-free writes can omit batch: a pairwise residual must keep the entire stream layout."""
    return not write or pair_free


def _compared_axes(axes, entrywise, batch_optional, query_only):
    if query_only:
        # The top-k storage adapter indexes physical axis 1 as the query, independent of the key mapping.
        return axes[:2] if tuple(a.role for a in axes[:2]) == ("batch", "position") else None
    axes = _nonbatch(axes) if batch_optional else axes
    return axes if entrywise else _join_positions(axes)


def _join_operands(op, found, entrywise, batch_optional, query_only):
    operands, layouts = [], []
    for i, read, facts in found:
        if facts.axes is None:
            break
        axes = _compared_axes(facts.axes, entrywise, batch_optional, query_only)
        if axes is None:
            break
        operands.append(JoinOperand(i, facts.axes, read.auxiliary))
        layouts.append(axes)
    where = f"{op.kind} {op.output.name}"
    if len(operands) != len(found) or any(not _same_roles(axes, layouts[0]) for axes in layouts):
        raise UnprovedJoinRoles(f"{where}: incompatible or unproved query/key roles")
    if any(not _equal_axes(axes, layouts[0]) for axes in layouts):
        raise UnprovedJoinExtents(f"{where}: incompatible declared axes or unproved extent equality")
    return tuple(operands)


def _declared_write_alignment(found):
    """Prove the two explicit write adapters: a surviving query, or a declared missing leading batch."""
    if any(f.axes is None for _, _, f in found):
        return False
    if all(any(a.role == "position" for a in f.axes) for _, _, f in found) and any(
            f.picked_key for _, _, f in found):
        return True
    batches = {bool(f.axes and f.axes[0].role == "batch") for _, _, f in found}
    return len(batches) > 1


def join_layout(op: Op, memo: dict) -> JoinLayout:
    """Pair-free ordinary joins need no certificate; potentially pair-bearing joins must prove their axes."""
    from .primitives import of

    if len(op.inputs) < 2:
        return JoinLayout()
    m = of(op).index_map(op)
    # A true write cannot enlarge its stream. Markers with a through read do not join operands.
    write = m.write
    aligned = _alignment(m)
    if len(aligned) < 2:
        return JoinLayout(write=write)
    found = [(i, read, _join_storage(op.inputs[i], memo)) for i, read in aligned]
    pair_free = all(f.pair_free for _, _, f in found)
    query_only = bool(m.query_join)
    if pair_free and not query_only and not (write and _declared_write_alignment(found)):
        return JoinLayout(write=write)
    entrywise = all(op.inputs[i].dims == op.output.dims for i, _, _ in found)
    batch_optional = _batch_optional(write, pair_free)
    operands = _join_operands(op, found, entrywise, batch_optional, query_only)
    return JoinLayout(operands, entrywise, batch_optional, write, query_only)


def _write_fits(xs):
    stream, branch = (tuple(x.shape) for x in xs)
    placed = (1,) * (len(stream) - len(branch)) + branch
    return len(placed) == len(stream) and all(b in (1, s) for b, s in zip(placed, stream))


def check_executed_key_layout(op: Op, xs) -> None:
    """Match concrete operand shapes against the build-time layout verdict."""
    layout = op.key_layout
    if layout.write and not _write_fits(xs):
        raise UnsupportedMeasurementError(f"{op.kind} {op.output.name}: branch {tuple(xs[1].shape)} "
                                          f"is not laid out as its stream {tuple(xs[0].shape)}")
    if not layout.operands:
        return

    def coordinates(operand):
        i, axes, auxiliary = operand
        shape = tuple(n for k, n in enumerate(xs[i].shape) if k not in auxiliary)
        roles = tuple(a.role for a in axes)
        if len(shape) == len(roles) + 1 and "batch" not in roles and layout.batch_optional:
            roles = ("batch", *roles)
        if len(shape) != len(roles):
            return None, None
        if layout.query_only:
            return shape[1:2], shape[0]
        slots = list(zip(shape, roles))
        batch = slots.pop(0)[0] if layout.batch_optional and slots and slots[0][1] == "batch" else None
        return tuple(n for n, role in slots if layout.entrywise or role != "feature"), batch

    shapes, batch = zip(*(coordinates(operand) for operand in layout.operands))
    batches = {n for n in batch if n is not None}
    if None in shapes or len(set(shapes)) != 1 or len(batches) > 1:
        shown = ", ".join(f"{op.inputs[i].name} {tuple(xs[i].shape)}" for i, _, _ in layout.operands)
        raise UnsupportedMeasurementError(f"{op.kind} {op.output.name}: incompatible key layouts for "
                                          f"{shown}; declare the expansion before combining them")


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
    return Extent(FREE if count == POSITION_FREE else _shared(graph, _input_axis(graph, t)), count, sequence)


def _input_axis(graph: Graph, t: Tensor):
    """A graph input's position axis extent: its layout's after the batch's (a traced one its runtime extent, which a run
    may change; one rewritten to its scale, a position reduction's, the recorded axis it is); None where it has none
    there."""
    from .exponents import is_mono
    layout = t.physical_layout
    if layout is None or len(layout) < 2 or layout[0] != "batch" or any(layout[1] is d for d in t.dims):
        return None
    return ("input", t.name, 1) if is_mono(layout[1]) and (t.name, 1) in graph.position_extents else layout[1]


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


def recorded_index(t: Tensor) -> int | None:
    """The index of the position axis ``t``'s recorded layout states as a count expression (`graph.count_value`'s; a
    bare number or scale there may be a size the trace saw, not an extent at every shape): the entry after the batch,
    else (a channels-first layout) its one entry besides the batch and its dims; None where it states none."""
    layout = t.physical_layout
    if layout is None or len(layout) < 2 or layout[0] != "batch":
        return None
    rest = [i for i in range(1, len(layout)) if not any(layout[i] is d for d in t.dims)]
    i = 1 if isinstance(layout[1], tuple) or len(rest) != 1 else rest[0]
    return i if isinstance(layout[i], tuple) else None


def _recorded_axis(t: Tensor):
    i = recorded_index(t)
    return None if i is None else t.physical_layout[i]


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
    if wide := [a for a in placed if a is not None and _at_least(a, 2)]:
        return wide[0]
    found = {a for a in placed if not _one(a)} or set(placed)
    return found.pop() if len(found) == 1 and None not in found else None


def _one(extent) -> bool:
    return extent is not FREE and extent is not None and exact_count(extent) == 1


# ----- the verified core's protocol (`Core/ReadsApi.lean`) ----------------------------------------------------------
@dataclass(frozen=True)
class _Count:
    """An underived input's position count: a free count (`_floors`)."""
    tensor: str


@dataclass(frozen=True)
class _Bound:
    """A span's lower bound at every shape (`Core.Reads.bound`: the span where the class certifies it, else 0)."""
    extent: object


_KINDS = {"add": "+", "mul": "*", "max": "M", "min": "m"}


def _bound_token(b) -> str:
    return "_" if b is None else f"i {b}" if type(b) is int else "?"


def _rat(q) -> str:
    q = Fraction(q)
    return f"{q.numerator} {q.denominator}"


def _token(exact) -> str:
    return "_" if exact is None else str(int(exact))     # a bool's value is an int's


class _Encoder:
    """One request's tokens: each leaf and dim named by its first appearance."""

    def __init__(self):
        self.ids: dict = {}
        self.named: list = []

    def id(self, obj) -> str:
        if obj not in self.ids:
            self.ids[obj] = str(len(self.named))
            self.named.append(obj)
        return self.ids[obj]

    def expr(self, e) -> str:
        if isinstance(e, _Bound):
            return f"B {self.expr(e.extent)}"
        if isinstance(e, (bool, float, Fraction)):      # no leaf, outside the class
            return f"o ={self.id(e)} {_token(exact_count(e))} 0"
        if isinstance(e, int):
            return f"c {e}"
        if isinstance(e, Dim) and e.extent is not None:
            return f"d {self.id(e)} {e.extent}"
        if not isinstance(e, tuple) or e[0] == "input":
            return f"l {self.id(e)}"
        kind, *args = e
        if kind in _KINDS:
            return " ".join([_KINDS[kind], str(len(args)), *map(self.expr, args)])
        if kind == "floordiv" and len(args) == 2:
            return f"/ {self.expr(args[0])} {self.expr(args[1])}"
        if kind == "conv" and all(type(v) is int for v in args[1:]):     # its `count_value`, in the core's arithmetic
            source, kernel, stride, padding, dilation = args
            shift = 2 * padding - dilation * (kernel - 1) - 1
            return self.expr(("add", ("floordiv", ("add", source, shift), stride), 1))
        if kind == "slice" and len(args) == 4 and all(b is None or type(b) is int for b in args[1:]):
            return " ".join(["s", self.expr(args[0]), *("_" if b is None else str(b) for b in args[1:])])
        if kind == "slice":     # its kind names the bounds present, so different slices stay apart
            kind = "slice" + "".join("0" if b is None else "1" for b in args[1:])
            args = [args[0], *(b for b in args[1:] if b is not None)]
        return " ".join(["o", kind, _token(exact_count(e)), str(len(args)), *map(self.expr, args)])

    def span(self, s) -> str:
        return "F" if s is FREE else "N" if s is None else f"E {self.expr(s)}"

    @staticmethod
    def positions(ks) -> str:
        return "_" if ks is None else " ".join([str(len(ks)), *map(str, sorted(ks))])

    def flat(self, r: Reads) -> str:
        if any(k < 0 for k in r.missing):
            raise ValueError(f"a read's missing positions are nonnegative, not {sorted(r.missing)}")
        features = [" ".join([self.id(d), str(len(parts)), *(f"{_rat(lo)} {_rat(hi)}" for lo, hi in parts)])
                    for d, parts in r.features]
        return " ".join([self.positions(r.must), self.positions(r.may), str(int(r.some)), str(len(r.features)),
                         *features, self.positions(r.missing)])

    def reads(self, r: Reads) -> str:
        return " ".join([self.flat(r), str(len(r.blocks)), *map(self.flat, r.blocks)])

    def rel(self, positions) -> str:
        kind = positions if isinstance(positions, str) else positions[0]
        if kind in ("identity", "across", "all", "permute", "gather", "regroup", "top", "reduce", "block"):
            return kind
        if kind == "prefix":
            return "pfx"
        arg = positions[1]
        if kind == "pick":
            return f"pick {int(arg)}"
        if kind == "slice":
            return " ".join(["slice", *(_bound_token(b) for b in (arg.start, arg.stop, arg.step))])
        if kind == "part":
            return f"part {arg}"
        if kind == "window":
            return f"window {int(bool(arg))}"
        if kind == "table":
            return " ".join(["table", str(len(arg)), *(self.positions(row) for row in arg)])
        raise ValueError(f"unknown position relation {positions!r}")

    def map(self, m: Map) -> str:
        features = [f"{kind} {self.id(out)} {self.id(inn)} {_rat(lo)} {_rat(hi)}" for kind, out, inn, lo, hi in
                    m.features]
        return " ".join([self.rel(m.positions), str(len(features)), *features,
                         *(str(int(b)) for b in (m.passes, m.detached)), str(m.lag), str(int(m.unsure))])


class _Decoder:
    def __init__(self, text: str, named: list):
        self.tokens = iter(text.split())
        self.named = named

    def int(self) -> int:
        return int(next(self.tokens))

    def positions(self) -> frozenset | None:
        first = next(self.tokens)
        return None if first == "_" else frozenset(self.int() for _ in range(int(first)))

    def rat(self) -> Fraction:
        return Fraction(self.int(), self.int())

    def flat(self) -> Reads:
        must, may, some = self.positions(), self.positions(), self.int() == 1
        features = tuple((self.named[self.int()], tuple((self.rat(), self.rat()) for _ in range(self.int())))
                         for _ in range(self.int()))
        return Reads(must, may, some, features, self.positions())

    def reads(self) -> Reads:
        r = self.flat()
        return Reads(r.must, r.may, r.some, r.features, r.missing, tuple(self.flat() for _ in range(self.int())))

    def thresholds(self) -> tuple:
        return tuple((tuple(self.named[self.int()] for _ in range(self.int())), self.int()) for _ in range(self.int()))


@functools.lru_cache(maxsize=1 << 16)
def _ask(text: str) -> str:
    """The core's answer to a read request; a refusal raises and is not cached."""
    return core.ask(text)


class Input(NamedTuple):
    """One input of an op as the transfer reads it: its map, position axis extent, floor (`_floors`) and dims."""
    map: Map
    span: object
    floor: object
    dims: tuple


def _anywhere(inputs: list[Input], out_span, out_dims: tuple, out: Reads, at) -> tuple[list[Reads], tuple]:
    """Without the core: every input certain nowhere, possibly everywhere."""
    return [TOP] * len(inputs), ()


@core.verified(_anywhere)
def transfer(inputs: list[Input], out_span, out_dims: tuple, out: Reads, at) -> tuple[list[Reads], tuple]:
    """(per input, what the op reads of it for the output's ``out``; the (free leaves, threshold) pairs recorded):
    `pullAt` at floor ``at``, `pullEventually` at `EVENTUALLY` (`Proofs/Core/ReadsPull.lean`)."""
    e = _Encoder()
    encoded = [" ".join([e.map(x.map), e.span(x.span), "_" if x.floor is None else e.expr(x.floor),
                         str(len(x.dims)), *map(e.id, x.dims)]) for x in inputs]
    rest = " ".join([str(len(encoded)), *encoded, e.span(out_span), str(len(out_dims)), *map(e.id, out_dims),
                     e.reads(out)])
    d = _Decoder(_ask(f"reads.pullev {rest}" if at is EVENTUALLY else f"reads.pull 0 {at} {rest}"), e.named)
    found = [d.reads() for _ in range(d.int())]
    return found, d.thresholds() if at is EVENTUALLY else ()


def _pull(op: Op, out: Reads, spans: dict, floors: dict, at) -> tuple[list[Reads], tuple]:
    from .primitives import of
    inputs = [Input(m, spans[x], floors[x][0], x.dims) for x, m in zip(op.inputs, of(op).index_map(op).inputs)]
    return transfer(inputs, spans[op.output], op.output.dims, out, at)


def _union_unproven(a: Reads, b: Reads) -> Reads:
    """Without the core: a read joined with an unread one is itself, else certain nowhere, possibly everywhere."""
    return b if a.unread else a if b.unread else TOP


@core.verified(_union_unproven)
def join(a: Reads, b: Reads) -> Reads:
    """Two readers' reads of one tensor: the union of their product blocks (`Core.Reads.join`, `join_sound`)."""
    e = _Encoder()
    text = _ask(f"reads.join {e.reads(a)} {e.reads(b)}")
    return _Decoder(text, e.named).reads()


def _seed_anywhere(least, at) -> tuple[Reads, tuple]:
    return TOP, ()


@core.verified(_seed_anywhere)
def _seed(least, at) -> tuple[Reads, tuple]:
    """A loss input's read, some position claimed only where proven (`seedAt_sound`), and the thresholds recorded."""
    e = _Encoder()
    floor = "_" if least is None else e.expr(least)
    d = _Decoder(_ask(f"reads.seedev {floor}" if at is EVENTUALLY else f"reads.seed {at} {floor}"), e.named)
    return d.flat(), d.thresholds() if at is EVENTUALLY else ()


def _never(extent, c: int) -> bool:
    return False


@core.verified(_never)
def _at_least(extent, c: int) -> bool:
    """Whether ``extent`` is at least ``c`` at every shape (`atLeastAt_sound`)."""
    return _ask(f"reads.atleast 1 {_Encoder().expr(extent)} {c}") == "true"


# ----- what the loss reads (backward) ---------------------------------------------------------------------------------
def pulled(graph: Graph, op: Op, out: Reads) -> list[Reads]:
    """Per input of ``op``, what its `Primitive.index_map` reads of it for the output's ``out``, at every length."""
    spans = _spans(graph)
    return _pull(op, out, spans, _floors(graph, spans), 1)[0]


def _spans(graph: Graph) -> dict:
    """Per tensor, its position axis extent (`extents`, derived at every length)."""
    return {t: e.axis for t, e in extents(graph).items()}


def fitted_blocks(graph: Graph) -> tuple[Tensor, ...]:
    """The block maps' outputs (a pool's T // r) the core's eventual seed certifies no position of: each has at least
    one under `assumptions.BLOCKS_FIT`."""
    from .primitives import of
    from .rule_memo import once
    if not core.available():
        return ()       # without the core every read is `TOP`: no floor is read, so none is assumed

    def compute():
        spans = _spans(graph)
        # an exact block's thresholds are the eventual runs' own; this seed only asks whether it has any
        return tuple(op.output for op in graph.ops if spans[op.output] not in (None, FREE)
                     and any(m.kind == "block" for m in of(op).index_map(op).inputs)
                     and not _seed(_Bound(spans[op.output]), EVENTUALLY)[0].some)
    return once(("fitted blocks", graph), graph, compute)


def rests_on_fitted(graph: Graph, cut) -> Fired:
    """Whether the loss's reads through no ``cut`` edge rest on `assumptions.BLOCKS_FIT`: a tensor read there has a
    floor resting on a `fitted_blocks` output's. A ``max`` rests on every input's, even where another dominates: it may
    over-state (the sound direction), never under-state."""
    floors = _floors(graph, _spans(graph))
    return any(not read.unread and floors[t][1] for t, read in reads(graph, cut)[0].items())


def _floors(graph: Graph, spans: dict) -> dict:
    """Per tensor, (a lower bound on its position count, as an expression in the free counts (None: no positions); the
    `fitted_blocks` outputs its expression contains). An underived input's is a free count; an op's underived axis has
    an input's where it keeps its positions, one where it regroups or covers with windows an input's that has one. A
    `fitted_blocks` output's is at least 1; an output of an input's extent takes that input's."""
    fitted = set(fitted_blocks(graph))

    def least(op, ins):
        from .primitives import of
        if (span := spans[op.output]) is not None:
            if span is FREE:
                return None, frozenset()
            if op.output in fitted:
                return ("max", _Bound(span), 1), frozenset({op.output})
            return next((b for x, b in zip(op.inputs, ins) if b[0] is not None and spans[x] == span),
                        (_Bound(span), frozenset()))
        # a kept input's positions are the output's; a regroup or covering windows leave at least one
        found = [(n if m.keeps else ("min", n, 1), basis) for m, (n, basis) in zip(of(op).index_map(op).inputs, ins)
                 if n is not None and (m.keeps or m.kind == "regroup" or m.positions == ("window", True))]
        floor = 0 if not found else found[0][0] if len(found) == 1 else ("max", *(n for n, _ in found))
        return floor, frozenset().union(*(basis for _, basis in found))
    return dataflow.forward(graph, "position floors", lambda t: (None if spans[t] is FREE else _Count(t.name)
                            if spans[t] is None else _Bound(spans[t]), frozenset()), least)


def reads(graph: Graph, cut=frozenset()) -> tuple[dict[Tensor, Reads], dict]:
    """(per tensor, what the loss reads of it; per edge (id(op), input index), what it reads), through no ``cut``
    edge: ``may``, features and blocks at every length (floor 1), ``must``, ``missing`` and ``some`` at every length
    from `certified_from`'s on."""
    possible, certain = _reads_at(graph, cut, 1), _eventually(graph, cut)[0]
    return tuple({key: _combined(read, certain[i][key]) for key, read in found.items()}
                 for i, found in enumerate(possible))


def _possible(p: Reads, c: Reads) -> Reads:
    return p


@core.verified(_possible)
def _combined(p: Reads, c: Reads) -> Reads:
    """``p``'s possible reads with ``c``'s certain ones where ``c``'s parts hold ``p``'s (`Core.Reads.combine`)."""
    e = _Encoder()
    return _Decoder(_ask(f"reads.combine {e.reads(p)} {e.reads(c)}"), e.named).reads()


def certified_from(graph: Graph, cut=frozenset()) -> int:
    """L0: the least floor on every free count from which the certain reads (``must``, ``missing``, ``some``) hold:
    the largest threshold the eventual transfers recorded."""
    return max((start for _, start in _eventually(graph, cut)[1]), default=1)


def uncertified_builds(graph: Graph, cut=frozenset()) -> tuple:
    """(count leaf, its least traced size or None where not recorded, threshold) for each free count a threshold of
    the certain reads reads (`certified_from`) that some traced build (`Graph.least_built`) may hold below it; none for
    a graph with no traced build."""
    found = {}
    if not graph.least_built:
        return ()
    for leaves, start in _eventually(graph, cut)[1]:
        for leaf in leaves:
            key = leaf.name if isinstance(leaf, Dim) else f"positions of {leaf.tensor}" if isinstance(leaf, _Count) \
                else leaf
            built = graph.least_built.get(key)
            if built is None or built < start:
                found[key] = (key, built, max(start, found.get(key, (None, None, 0))[2]))
    return tuple(found.values())


def _eventually(graph: Graph, cut) -> tuple[tuple[dict, dict], tuple]:
    """(`reads` at every large enough length, the (free leaves, threshold) pairs its transfers recorded): each
    transfer holds from its own threshold on, so all of them from the largest."""
    from .rule_memo import once, suspended

    def compute():
        spans, thresholds = _spans(graph), []
        with suspended():       # every transfer runs, none replayed from a memo
            found = _backward(graph, cut, spans, _floors(graph, spans), EVENTUALLY, thresholds)
        return found, tuple(dict.fromkeys(thresholds))
    return once(("eventual index reads", graph, cut), graph, compute)


def _reads_at(graph: Graph, cut, floor: int) -> tuple[dict, dict]:
    """`reads` with each free count at least ``floor``: sound at every such length (its blocks `reads` keeps)."""
    spans = _spans(graph)
    return _backward(graph, cut, spans, _floors(graph, spans), floor, [])


def _backward(graph: Graph, cut, spans: dict, floors: dict, at, thresholds: list) -> tuple[dict, dict]:
    def seed(t):
        found, recorded = _seed(floors[t][0], at)
        thresholds.extend(recorded)
        return found

    def pull(op, out):
        found, recorded = _pull(op, out, spans, floors, at)
        thresholds.extend(recorded)
        return found
    seeds = {t: seed(t) for t in graph.loss_inputs}
    return dataflow.backward(graph, f"index reads {'eventually' if at is EVENTUALLY else f'from {at}'}", seeds, pull,
                             join, NONE, cut)
