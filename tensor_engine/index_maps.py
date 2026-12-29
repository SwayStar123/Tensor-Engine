"""The index-map domain (`dataflow`): each op's index structure (`Primitive.index_map`: per input how an output entry
reads its positions and features); from it each tensor's positions forward (`extents`: the position axis's exact
extent, the per-example count, whether they are a sequence input's own), what the loss reads of each tensor backward
(`reads`), and the position structure consumers read (`position_map`).

A read set has a distinct top: ``TOP`` (possibly none) is not ``ALL`` (every position), so an unknown read never counts
as a proven one (`solve.unproven_edges`). Positions are anchored indices (k >= 0 from the start, k < 0 from the end),
one past the extent reading nothing; a feature dim's read parts are intervals of its fraction [0, 1).

An unmasked loss seed, unlike a projected ALL, covers every physical digit. Per-example radix
bijections transport this stronger fact. A fixed singleton broadcast instead needs an adjoint
sum: use it only in the conditional sweep, on private feeds with a common row frame across
all direct paths. Neither row separation nor a positive local tangent proves numerical
noncancellation of the total pull (stated at the edges in `solve._grid_sums`).

Each op's transfer (what it reads of each input for its output's read), the join of two readers' reads and the count
arithmetic certainty rests on run in the verified core (`formal/TensorEngine/Core/Reads.lean`; soundness statements
in `Proofs/Core/Reads*.lean`); the graph walk, `extents` and the floors stay here. Without the core every read is `TOP`,
certain nowhere and possibly everywhere (`core.UNAVAILABLE` is stated)."""
from __future__ import annotations

import functools
import weakref
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

from . import core, dataflow
from .checks import Fired
from .graph import Dim, Graph, Op, Tensor, conv_extent, exact_count
from .physical_layout import holds_features

if TYPE_CHECKING:
    from .assumptions import Stated

EVENTUALLY = None           # the floor a transfer runs at for every length large enough (`certified_from`)


@dataclass(frozen=True)
class Reads:
    """What the loss reads of a tensor, sound at every shape: ``may`` holds every position possibly read (None: any);
    ``must`` only positions proven read wherever they exist (None: every existing one but the ``missing``, each
    nonnegative); ``some``: at every shape an existing position is proven read. Per feature dim the parts of it read
    (absent: all of it), as ((dim, ((lo, hi), ...)), ...). What is not proven is left out of ``must`` and ``some``.
    ``blocks``: where readers pair different positions with different features, the product reads whose union it is
    (`join`), pulled each on its own. Its own fields are then their projections, not a product: a position certain
    at some feature, a feature part read at some position. ``every``: the strength of ``must`` and ``some``: every
    point of the box they span is read (the product claim); else each certain position is read at some point and
    ``some`` is some entry read, which no per-coordinate coverage rests on."""
    must: frozenset | None
    may: frozenset | None
    some: bool
    features: tuple = ()
    missing: frozenset = frozenset()
    blocks: tuple = ()
    every: bool = True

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
# input position in some window where covers ("same": also keeps the position count); ("block", dim) a pool's blocks.
# "top" not known. KEEPS keep their positions.
KEEPS = frozenset({"identity", "prefix", "across", "permute"})
FUNCTIONAL = frozenset({"identity", "permute", "gather", "regroup", "pick", "slice", "part"})     # one input position
# the other lead axes (keys, a second position axis): the same, "part" joined, "reduce" read whole and dropped, "all"
# every key a query's row has, "prefix" those at or before the query (causal; read sets track the queries' axis only,
# so the two differ in the oracle's check, `soundness._key_reads`, not in a read)
KEY_KEEPS = frozenset({"identity", "all", "prefix", "permute"})
KEY_FUNCTIONAL = frozenset({"identity", "permute", "gather", "part"})


class Regroup(NamedTuple):
    """A row-major regroup of adjacent feature dims: ``joint`` holds ``cells`` cells of ``major``, each the whole of
    ``minor``; ``split``: the input names ``joint`` and the output ``major`` and ``minor``, else the reverse (a merge).
    ``scaled``: ``major`` grows, ``cells`` the gcd of its extents over the traced builds."""
    joint: Dim
    major: Dim
    minor: Dim
    cells: int
    split: bool
    scaled: bool = False


@dataclass(frozen=True)
class Map:
    """How an output entry reads one input: its positions (``positions``, a relation above) and other lead axes
    (``keys``), and its features: ``features`` (kind, output dim, input dim, lo, hi): "place" puts the input dim at [lo,
    hi) of the output's (a feature concat), "take" reads the output dim from [lo, hi) of the input's (a feature select),
    "prefix" reads each output fraction's input prefix (a scan along the dim), "rotate" each fraction and, where a read
    position may be past the first (a rotation is the identity there), its partner half a dim away (RoPE's pairs);
    ``passes``: each entry reads its own coordinate of a dim both share (an elementwise op); ``whole``: the input dims
    each entry reads in full (a contraction's). An input dim neither related by a feature, passed nor whole is read at
    some coordinate, not known which; so is a dim named on two axes of either tensor (an (n, n) mixing's).
    ``regroups``: row-major merges and splits of adjacent feature dims, which keep a part of a dim and `every`.
    ``covers``: with ``moves``, every input point is read by some output point (a bijective fold).
    ``moves``: the position an entry reads depends on its other coordinates (a fold or unfold between positions and
    features): no position is certain. ``detached``: its value flows, no gradient reads it (a stop-gradient, a
    constant zero). ``lag``: none of its
    positions before it is read (a constant first row, a state's factor before the state exists). ``unsure``: no read
    through it is certain (a row may show no key)."""
    positions: object = "identity"
    keys: str = "identity"
    features: tuple = ()
    passes: bool = False
    whole: tuple[Dim, ...] = ()
    moves: bool = False
    covers: bool = False
    regroups: tuple[Regroup, ...] = ()
    detached: bool = False
    lag: int = 0
    unsure: bool = False
    row_use: str = ""          # whole, normalize, sink or partition: the positive whole-key read paths
    unlocated: bool = False    # a visible key, not which key
    through: bool = False       # read through other ops of the graph (a marker's: its `run` takes only their result)
    key_support: tuple[int, Stated] | None = None    # a MUST read conditional on this minimum visible key count
    assumes: tuple[Stated, ...] = ()    # premises a certain read through it rests on (`solve._conditional_read_edges`)

    @property
    def kind(self) -> str:
        return self.positions if isinstance(self.positions, str) else self.positions[0]

    @property
    def keeps(self) -> bool:
        """The output has this input's positions."""
        return (self.kind in KEEPS or self.positions == ("window", True, "same")) and self.keys in KEY_KEEPS


class RowSupport(NamedTuple):
    """First queries with at least one and two finite keys; None where not proved."""
    one: int | None = None
    two: int | None = None
    singleton: bool = False    # proved at most one everywhere


@dataclass(frozen=True)
class IndexMap:
    """`Primitive.index_map`: per input its `Map`; ``rows``: with every input read at its own position, the distinct
    rows of a fixed table it also reads by position (1: none; None: uncounted, or fresh randomness)."""
    inputs: tuple[Map, ...]
    rows: int | None = 1
    mask: RowSupport | None = None
    uniform: bool = False      # can pull an unlocated key through every position alike
    pairs: bool = False        # preserves unrestricted pairs without a key-dependent use
    origins: tuple[int, ...] = ()  # value operands whose live position sources the output retains
    indexed: bool = False      # parameter reached only at particular pairs
    centres: frozenset[int] | None = None    # axes of the first input along which a common shift cancels


def lead_axes(t: Tensor, layout) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The axes of ``t``'s physical ``layout`` holding its positions (`counts.position_axes`) and its keys: on a
    pairwise tensor (`primitives.base.laid_out_pairwise`) the first is its queries', the rest its keys'."""
    from .counts import position_axes
    from .primitives.base import laid_out_pairwise
    axes = position_axes(layout)
    return (axes[:1], axes[1:]) if laid_out_pairwise(t) else (axes, ())


def keys_of(op: Op) -> str:
    """The key relation of an op that moves positions and states none: "identity" where no input has a key axis, else
    "top" (unknown)."""
    from .primitives.base import laid_out_pairwise
    return "top" if any(laid_out_pairwise(t) for t in op.inputs) else "identity"


def unknown(op: Op) -> IndexMap:
    """Nothing known (the top)."""
    return IndexMap((Map("top", "top"),) * len(op.inputs), None)


def position_wise(op: Op, rows: int | None = 1, *, origins=None, pairs=False) -> IndexMap:
    """Every input read at the output's position, each entry its own coordinate where the op is elementwise."""
    from .primitives import of
    prim = of(op)
    if origins is None:
        point = rows == 1 and prim.elementwise(op) and not prim.sums_operands
        killed = op.param is not None and op.param.zero_init and prim.parameter_multiplied_inputs(op)
        origins = tuple(range(len(op.inputs))) if point and not killed else ()
    return IndexMap((Map(passes=prim.elementwise(op)),) * len(op.inputs), rows, uniform=rows == 1,
                    origins=origins, pairs=pairs)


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


def _gathers(op: Op, m: IndexMap) -> bool:
    """A functional read per input need not be a read from just one input at each position."""
    from .defn import term
    from .primitives import of
    from .primitives.base import term_for

    if not all(x.kind in FUNCTIONAL and x.keys in KEY_FUNCTIONAL for x in m.inputs):
        return False
    if len(m.inputs) != 1:
        # Only disjoint parts of the position axis choose one source for the entire output row.
        return all(x.kind == "part" for x in m.inputs)
    if m.inputs[0].kind != "regroup":
        return True
    # Permuting intact axes or selecting along a feature moves whole slots. Splitting a position radix can pack several
    # slots into a row.
    defn = term_for(of(op), op)
    if defn is None:
        return True
    if op.inputs[0].physical_layout is None:
        return False
    out = defn.out
    if not isinstance(out, term.Move):
        return False
    ix = out.ix
    return (isinstance(ix, term.Radix) and not ix.axes and not ix.outs
            or isinstance(ix, term.Gat) and ix.axis.sort == term.FEATURE)


def position_map(op: Op) -> PositionMap:
    from .primitives import of
    m = of(op).index_map(op)
    own = all(x.kind == "identity" and x.keys == "identity" for x in m.inputs)
    kept = [i for i, x in enumerate(m.inputs) if x.keeps]
    keeps = bool(kept) and len(kept) == len(m.inputs)
    return PositionMap(rows=m.rows if own else None, gathers=not own and _gathers(op, m),
                       keeps=keeps, of=kept[0] if len(kept) == 1 and not keeps else None)


# ----- each tensor's positions (forward) ------------------------------------------------------------------------------
class _Free:
    """No position axis (a position-free tensor broadcast over every position)."""

    def __deepcopy__(self, memo):
        return self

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
    analysis = CountAnalysis(graph.counts)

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
    sequence = layout is None or tuple(layout[:2]) == ("batch", graph.counts.seq) and len(layout) == 2 + len(t.dims)
    return Extent(FREE if count == POSITION_FREE else _shared(graph.counts, _input_axis(graph, t)), count, sequence)


def _input_axis(graph: Graph, t: Tensor):
    """A graph input's position axis extent: its layout's after the batch's (a traced one its runtime extent, which a run
    may change; one rewritten to its scale, a position reduction's, the recorded axis it is); None where it has none
    there."""
    from .exponents import is_mono
    layout = t.physical_layout
    if layout is None or len(layout) < 2 or layout[0] != "batch" or any(layout[1] is d for d in t.dims):
        return None
    return ("input", t.name, 1) if is_mono(layout[1]) and (t.name, 1) in graph.counts.position_extents else layout[1]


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
    recorded_axis = _shared(analysis.counts, _recorded_axis(op.output))
    return Extent(FREE if count == POSITION_FREE else recorded_axis if axis is None else axis, count, sequence)


def _shared(counts, expr):
    """``expr`` with each graph input axis named by the first recording its extent law
    (`Graph.counts.position_extents`, a known scale: equal at every shape), as `frontend` names input layouts, so one
    extent has one name."""
    if not isinstance(expr, tuple):
        return expr
    if expr[0] == "input":
        recorded = counts.position_extents.get(expr[1:])
        if recorded is None or recorded[1] is None:
            return expr
        return ("input", *next(key for key, extent in counts.position_extents.items() if extent == recorded))
    return (expr[0], *(_shared(counts, arg) for arg in expr[1:]))


def recorded_index(t: Tensor) -> int | None:
    """The index of the position axis ``t``'s recorded layout states as a count expression (`graph.count_value`'s; a
    bare number or scale there may be a size the trace saw, not an extent at every shape): the entry after the batch,
    else (a channels-first layout) its one entry besides the batch and its features (`physical_layout.holds_features`);
    None where it states none."""
    from .counts import _example_axis
    layout = t.physical_layout
    if layout is None or len(layout) < 2 or not _example_axis(layout[0]):
        return None
    rest = [i for i in range(1, len(layout)) if not holds_features(layout[i])]
    if len(rest) != 1 and rest[:1] != [1]:
        return None
    return rest[0] if isinstance(layout[rest[0]], tuple) else None


def _recorded_axis(t: Tensor):
    i = recorded_index(t)
    return None if i is None else t.physical_layout[i]


def _related(m: IndexMap, ins: list[Extent]) -> tuple:
    """(axis, count, sequence) the relations give: a positions concat's parts' sum, a pool's blocks, a slice's kept
    positions, a reduction's kept ones, else the inputs' it keeps (broadcast where it keeps every input's; one's)."""
    from .counts import broadcast, largest_count
    axes, counts = [e.axis for e in ins], [e.count for e in ins]
    kinds = [x.kind for x in m.inputs]
    if "part" in kinds:
        joined = all(k == "part" for k in kinds) and all(a not in (None, FREE) for a in axes)
        return ("add", *axes) if joined else None, largest_count(counts), False
    if any(x.keys == "part" for x in m.inputs):
        return _broadcast(axes), largest_count(counts), False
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
        return broadcast_extent(ins)
    if len(kept) == 1:
        return ins[kept[0]]
    return NOT_DERIVED


def broadcast_extent(ins: list[Extent]) -> Extent:
    """A broadcast's query extent: exact singletons do not set its count against other inputs."""
    from .counts import POSITION_FREE, broadcast
    positioned = [e for e in ins if e.count != POSITION_FREE]
    kept = [e for e in positioned if not _one(e.axis)] or positioned
    return Extent(_broadcast([e.axis for e in ins]), broadcast([e.count for e in kept]),
                  bool(kept) and all(e.sequence for e in kept))


def _broadcast(axes: list):
    """The extent of positions kept from inputs of extents ``axes``: the one they share, one of exactly one position
    broadcast against the others'; one of at least two positions, which the others match or broadcast against; None
    where not derived."""
    placed = [a for a in axes if a is not FREE]
    if not placed:
        return FREE
    if wide := [a for a in placed if a is not None and at_least(a, 2)]:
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
            return self.expr(conv_extent(*args))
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
        return " ".join([self.positions(r.must), self.positions(r.may), str(int(r.some)), str(int(r.every)),
                         str(len(r.features)), *features, self.positions(r.missing)])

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
        made = [d for g in m.regroups for d in ((g.major, g.minor) if g.split else (g.joint,))]
        taken = [out for _, out, *_ in m.features]
        if len(set(made)) != len(made) or set(made) & set(taken):
            raise ValueError(f"a regroup's output dims {[d.name for d in made]} are another relation's")
        if m.covers and (m.unsure or m.keys in ("part", "top")):
            raise ValueError("a map that covers its input has no unsure read and no part or unknown key relation")
        for g in m.regroups:
            if g.scaled != (g.major.extent is None) or g.major.extent not in (None, g.cells) or (
                    g.scaled and (g.major.base_size or 0) % g.cells):
                raise ValueError(f"a regroup of {g.major.name} in {g.cells} cells is not its extent or a divisor of "
                                 "its builds'")
        features = [f"{kind} {self.id(out)} {self.id(inn)} {_rat(lo)} {_rat(hi)}" for kind, out, inn, lo, hi in
                    m.features]
        return " ".join([self.rel(m.positions), str(len(features)), *features, str(len(m.whole)),
                         *map(self.id, m.whole), *(str(int(b)) for b in (m.passes, m.detached)), str(m.lag),
                         str(int(m.unsure)), str(int(m.moves)), str(int(m.covers)), str(len(m.regroups)),
                         *(" ".join((self.id(g.joint), self.id(g.major), self.id(g.minor), str(g.cells), str(int(g.split)),
                                     str(int(g.scaled))))
                           for g in m.regroups)])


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
        must, may, some, every = self.positions(), self.positions(), self.int() == 1, self.int() == 1
        features = tuple((self.named[self.int()], tuple((self.rat(), self.rat()) for _ in range(self.int())))
                         for _ in range(self.int()))
        return Reads(must, may, some, features, self.positions(), every=every)

    def reads(self) -> Reads:
        r = self.flat()
        return replace(r, blocks=tuple(self.flat() for _ in range(self.int())))

    def thresholds(self) -> tuple:
        return tuple((tuple(self.named[self.int()] for _ in range(self.int())), self.int()) for _ in range(self.int()))


@functools.lru_cache(maxsize=1 << 16)
def ask(text: str) -> str:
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
    d = _Decoder(ask(f"reads.pullev {rest}" if at is EVENTUALLY else f"reads.pull 0 {at} {rest}"), e.named)
    found = [d.reads() for _ in range(d.int())]
    return found, d.thresholds() if at is EVENTUALLY else ()


def keyed(m: Map, demanded: bool = False) -> Map:
    """``m`` with no read through it certain where its key relation is a part or unknown: an entry shows some key, not
    which one. ``demanded``: a part joined for a row-wide use (``row_use``) has its certainty from `_demand`'s row
    analysis."""
    if m.keys in ("part", "top") and not (demanded and m.row_use):
        m = replace(m, unsure=True)
    return replace(m, covers=False) if m.unsure else m       # an unsure read covers nothing


def lagged(m: Map) -> Map:
    """``m``, its lag only on an identity or prefix map (`Extents.lagged`: a lag elsewhere has no position to start
    from)."""
    if m.lag and m.kind not in ("identity", "pfx", "prefix"):
        raise ValueError(f"a lag of {m.lag} on a {m.kind} map")
    return m


def _key_floors(op: Op, spans: dict, floors: dict, at):
    """The position floors that witness a retained or contracted key. A pair's own span counts queries only."""
    from .defn import term
    from .defn.reads import _inputs
    from .primitives import of
    from .primitives.base import pairwise_contractions, term_for

    def least(x):
        count, fitted = floors[x]
        if fitted and at is not EVENTUALLY:
            count = _Bound(spans[x]) if spans[x] not in (None, FREE) else 0
        # A disjoint union contains each part, even if the whole expression has no known lower bound.
        step = x.producer
        if step is not None and step.inputs and all(m.kind == "part" for m in of(step).index_map(step).inputs):
            return ("max", count, *(_Bound(spans[t]) for t in step.inputs if spans[t] not in (None, FREE)))
        return count

    def sources(step):
        defn = term_for(of(step), step)
        return [] if defn is None else [(step.inputs[i], lab, any(l.sort == term.POSITION for l in a.labels))
                                        for i, a in _inputs(defn).items() for lab in a.labels if lab.sort == term.KEY]
    axes = sources(op)
    direct = {lab for _, lab, pair in axes if not pair}
    for x, lab, pair in axes:
        if not pair:
            yield least(x)
        elif lab not in direct:
            for origin in pairwise_contractions(x):
                for key, _, has_queries in sources(origin):
                    if not has_queries:
                        yield least(key)
        if lab.extent not in (None, "infer") and not isinstance(lab.extent, term.Label):
            yield _Bound(lab.extent)


def _grid_floor(t: Tensor):
    """For a physical witness, every spatial axis must have an entry, not only the first."""
    layout = t.physical_layout
    if layout is None:
        return 0
    return ("min", 1, *(0 if e in (None, "infer") else _Bound(e) for e in layout
                         if e != "batch" and not holds_features(e)))


def _grid_reads(op, definition, maps, at=1, thresholds=None):
    """A positive tangent reaches the entire singleton grid. The ordinary term wire
    does not distinguish an executed singleton check (Drop) from selecting index zero."""
    from .defn import term
    from .defn.pointwise import checked_drops
    from .defn.reads import movement_wire
    from .exponents import ONE
    if not core.available() or definition is None:
        return maps

    # A witness proves participation, not the scale of a sum over growing copies
    # (defn.pointwise.summed). Keep the unplaced reading unless the grid is fixed.
    def fixed(axis):
        return axis.count == ONE if axis.count is not None else isinstance(axis.extent, int)

    if any(not fixed(l) for l in definition.out.labels if l.sort == term.POSITION):
        return maps
    nodes = term.walk(definition.out)
    for t in nodes:
        if isinstance(t, term.Move) and isinstance(t.ix, term.Bc):
            extent = t.ix.extent
            if not (isinstance(extent, int) or isinstance(extent, term.Label) and fixed(extent)):
                return maps
    checks = checked_drops(definition.out)
    if not checks or (wire := movement_wire(op, definition, "reads.grid")) is None:
        return maps
    mask = int(ask(" ".join([wire, *(str(int(t in checks)) for t in nodes)])))
    if not mask:
        return maps
    # The shipped kernel broadcasts the actual shapes, even when a putative unit
    # slice is empty. Require a witness at the operands as well as the result.
    for t in (*op.inputs, op.output):
        present, recorded = _seed(_grid_floor(t), at)
        if not present.some:
            return maps
        if thresholds is not None:
            thresholds.extend(recorded)
    return [replace(m, positions="all", keys="identity") if (mask >> i) & 1 and m.positions == "top"
            and not m.lag and not m.detached and not m.unsure else m for i, m in enumerate(maps)]


def _pull(op: Op, out: Reads, spans: dict, floors: dict, at, maps, demanded=(),
          witnessed=()) -> tuple[list[Reads], tuple]:
    thresholds = ()
    # No key means no weight entry and no query gradient. This guard applies to every operand not ``witnessed``.
    for least in dict.fromkeys(_key_floors(op, spans, floors, at)) if not out.unread else ():
        witness, recorded = _seed(least, at)
        if not witness.some:
            maps = tuple(m if i in witnessed else replace(
                m, unsure=True, positions="top" if m.kind in ("all", "window") else m.positions)
                for i, m in enumerate(maps))
            break
        thresholds += recorded
    inputs = [Input(keyed(lagged(m), i in demanded), spans[x], floors[x][0], x.dims)
              for i, (x, m) in enumerate(zip(op.inputs, maps))]
    found, recorded = transfer(inputs, spans[op.output], op.output.dims, out, at)
    return found, thresholds + recorded


def _union_unproven(a: Reads, b: Reads) -> Reads:
    """Without the core: a read joined with an unread one is itself, else certain nowhere, possibly everywhere."""
    return b if a.unread else a if b.unread else TOP


@core.verified(_union_unproven)
def join(a: Reads, b: Reads) -> Reads:
    """Two readers' reads of one tensor: the union of their product blocks (`Core.Reads.join`, `join_holds`)."""
    e = _Encoder()
    text = ask(f"reads.join {e.reads(a)} {e.reads(b)}")
    return _Decoder(text, e.named).reads()


def _seed_anywhere(least, at) -> tuple[Reads, tuple]:
    return TOP, ()


@core.verified(_seed_anywhere)
def _seed(least, at) -> tuple[Reads, tuple]:
    """A loss input's read, some position claimed only where proven (`seedAt_holds`), and the thresholds recorded."""
    e = _Encoder()
    floor = "_" if least is None else e.expr(least)
    d = _Decoder(ask(f"reads.seedev {floor}" if at is EVENTUALLY else f"reads.seed {at} {floor}"), e.named)
    return d.flat(), d.thresholds() if at is EVENTUALLY else ()


def _never(extent, c: int) -> bool:
    return False


@core.verified(_never)
def at_least(extent, c: int) -> bool:
    """Whether ``extent`` is at least ``c`` at every shape (`atLeastAt_sound`)."""
    return ask(f"reads.atleast 1 {_Encoder().expr(extent)} {c}") == "true"


@core.verified(lambda queries, keys, count, width, ratio, group, need: (None, False))
def mask_lag(queries, keys, count, width, ratio, group, need) -> tuple[int | None, bool]:
    """First row with `need` visible members, and whether no row can have that many (`maskLag_sound`)."""
    e = _Encoder()
    axes = f"{e.span(queries)} {e.expr(keys)} {e.expr(count)} {e.expr(width)}"
    lag, short = ask(f"reads.mask {axes} {_token(ratio)} {group} {need}").split()
    return (None if lag == "_" else int(lag)), short == "1"


class _Rows(NamedTuple):
    zone: str = "clear"
    life: str = "unknown"
    one: str = "_"
    two: str = "_"
    short: str = "0"

    def text(self):
        return " ".join(self)


def _list(items):
    return " ".join([str(len(items)), *items])


def entry(op, decl):
    """The primitive's entrywise key-axis and hidden-value contracts, separately for logits and weights."""
    from .primitives import of
    from .primitives.base import KEPT, MASKED, NARROWED, ZERO
    if len(decl.inputs) != 1 or decl.inputs[0].kind != "identity" or decl.inputs[0].keys != "identity":
        return False, False
    prim = of(op)
    zeros = prim.hidden_after(op, ZERO)
    weights = zeros == KEPT or zeros == NARROWED and prim.noise_channel(op) is not None
    return prim.hidden_after(op, MASKED) == KEPT, weights


def _unopposed(op):
    """Exclude sums with opposite copies of one affine source (including x + (-x))."""
    from .affine_lineage import terms
    a, b = (terms(t, lambda _: False) for t in op.inputs)
    return not any(t.source is not None and c * b.get(t, 0) < 0 for t, c in a.items())


def _form(op, decl, spans):
    from .primitives import of
    if decl.mask is not None:
        return "mask", decl.mask
    if decl.rows == 1 and of(op).sums_operands and _unopposed(op):
        return "sum", RowSupport()
    if of(op).contracts_pairs(op):
        keys = spans[op.inputs[1]]
        known = keys not in (None, FREE)
        return "scores", RowSupport(0 if known and at_least(keys, 1) else None,
                                   0 if known and at_least(keys, 2) else None)
    if decl.inputs:
        kind = {"partition": "join", "whole": "consume", "sink": "normalize", "normalize": "normalize"}
        if form := kind.get(decl.inputs[0].row_use):
            return form, RowSupport()
    logits, weights = entry(op, decl)
    if logits or weights or decl.pairs and len(op.inputs) == 1:
        return f"entry {int(logits)} {int(weights)}", RowSupport()
    return "other", RowSupport()


def _flows(graph, declarations, spans, varied):
    from .copies import exact_axes
    from .graph import DENSE, ONE_HOT, POSITION_INDEX
    copies = exact_axes(graph) if any(d.centres is not None for d in declarations.values()) else {}
    rows, uses = {}, {}
    for t in graph.tensors.values():
        if t.producer is None:
            tokens = "distinct" if varied and any(d.extent != 1 for d in t.dims) else "live"
            life = {DENSE: "distinct", POSITION_INDEX: "distinct", ONE_HOT: tokens}.get(t.encoding, "unknown")
            rows[t] = _Rows(life=life)
    for op in graph.ops:
        decl = declarations[op.output]
        form, caps = _form(op, decl, spans)
        inputs = [rows[t].text() for t in op.inputs]
        origins = [rows[op.inputs[i]].life for i in decl.origins]
        if decl.centres is not None and decl.centres <= copies.get(op.inputs[0].name, frozenset()):
            origins = []       # centring exact copies gives zero
        limits = _Rows(one=_token(caps.one), two=_token(caps.two), short=str(int(caps.singleton)))
        result = ask(f"reads.flow {form} {_list(inputs)} {_list(origins)} {limits.text()}")
        rows[op.output] = _Rows(*result.split())
        uses[op] = "pass" if form.startswith("entry") else "mask" if decl.mask is not None else "stop"
    return rows, uses


def _value_lives(t, declarations, rows):
    """A join of live values is live everywhere, not necessarily different across its parts."""
    while t in declarations:
        decl = declarations[t]
        if decl.inputs and all(m.kind == "part" for m in decl.inputs):
            return [rows[x].life for x in t.producer.inputs]
        if decl.origins != (0,) or not decl.uniform or decl.centres is not None:
            break
        t = t.producer.inputs[0]
    return [rows[t].life]


def _score_sources(t, declarations):
    """A mask can change support, not the underlying score. Tied projections name the same source."""
    from .primitives.base import pairwise_contractions
    sources = set()
    for dot in pairwise_contractions(t):
        for x in dot.inputs:
            while (op := x.producer) is not None:
                decl = declarations[x]
                if len(decl.origins) != 1:
                    return None
                if op.param is not None and op.param.is_matrix:
                    sources.add(op.param.name)
                    break
                i, = decl.origins
                if decl.inputs[i].kind == "block":
                    block = decl.inputs[i].positions[1]
                    if block.extent is not None and block.extent > 1:
                        sources.add(block.extent)
                x = op.inputs[i]
            else:
                sources.add(x)
    return frozenset(sources) or None


def _siblings(op, i, declarations, rows):
    sources = [_score_sources(t, declarations) for t in op.inputs]
    for j, t in enumerate(op.inputs):
        if j != i:
            apart = sources[i] is not None and sources[j] is not None and sources[i] != sources[j]
            yield f"{rows[t].one} {int(apart and rows[t].life != 'unknown')}"


def _demand(m, use, x, y, needs, others=(), inherited=False, full=False, uniform=True):
    flags = " ".join(str(int(b)) for b in (m.unlocated, inherited, full, uniform))
    req = f"{use} {x.text()} {y.text()} {_list(needs)} {_list(others)} {flags}"
    need, key, lag = ask(f"reads.demand {req}").split()
    if lag == "_":
        m = replace(m, unsure=True)
    elif use == "mask" or lag != "0":
        m = replace(m, unsure=False, lag=int(lag))
    return m, need, key == "1"


# ----- what the loss reads (backward) ---------------------------------------------------------------------------------
def pulled(graph: Graph, op: Op, out: Reads, *, whole_row: bool = False) -> list[Reads]:
    """One local pull at every length. A masked row needs an explicit whole-key cotangent."""
    from .defn.reads import with_siblings
    from .primitives import of
    spans = _spans(graph)
    decl = of(op).index_map(op)
    maps = list(with_siblings(op, spans, decl.inputs))
    witnessed = ()
    if decl.mask is not None and whole_row and core.available():
        # Local VJP with respect to the scores themselves, not either operand.
        maps[0] = replace(maps[0], lag=decl.mask.one or 0, unsure=decl.mask.one is None)
        # rows from the lag on have a visible key (`maskLag_sound`): the key-existence guard skips the scores
        witnessed = (0,) if decl.mask.one is not None else ()
    return _pull(op, out, spans, _floors(graph, spans), 1, maps, witnessed=witnessed)[0]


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


def rests_on_fitted(graph: Graph, cut, *, grid=False) -> Fired:
    """Whether the loss's reads through no ``cut`` edge rest on `assumptions.BLOCKS_FIT`: a tensor read there has a
    floor resting on a `fitted_blocks` output's. A ``max`` rests on every input's, even where another dominates: it may
    over-state (the sound direction), never under-state."""
    floors = _floors(graph, _spans(graph))
    return any(not read.unread and any(isinstance(b, Tensor) for b in floors[t][1])
               for t, read in reads(graph, cut, grid=grid)[0].items())


def rests_on_counts(graph: Graph, cut, *, grid=False) -> Fired:
    """Whether a read certain to reach some position, through no ``cut`` edge, has a floor resting on an input whose
    position count is not derived (`_Count`): it has at least one position (`assumptions.EXTENTS_AT_LEAST_ONE`)."""
    floors = _floors(graph, _spans(graph))
    return any(read.some and any(isinstance(b, _Count) for b in floors[t][1])
               for t, read in reads(graph, cut, grid=grid)[0].items())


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
    return dataflow.forward(graph, "position floors", lambda t: (None, frozenset()) if spans[t] is FREE else (
        (_Count(t.name), frozenset({_Count(t.name)})) if spans[t] is None else (_Bound(spans[t]), frozenset())), least)


def reads(graph: Graph, cut=frozenset(), *, grid=False) -> tuple[dict[Tensor, Reads], dict]:
    """(per tensor, what the loss reads of it; per edge (id(op), input index), what it reads), through no ``cut``
    edge: ``may``, features and blocks at every length (floor 1), ``must``, ``missing`` and ``some`` at every length
    from `certified_from`'s on. Only the gradient sweep may request ``grid``: its conditional
    reading requires the additional adjoint premise at every `grid_edges` site (`solve._grid_sums`)."""
    possible, certain = _reads_at(graph, cut, 1, grid), _eventually(graph, cut, grid)[0]
    return tuple({key: _combined(read, certain[i][key]) for key, read in found.items()}
                 for i, found in enumerate(possible))


def _possible(p: Reads, c: Reads) -> Reads:
    return p


@core.verified(_possible)
def _combined(p: Reads, c: Reads) -> Reads:
    """``p``'s possible reads with ``c``'s certain ones where ``c``'s parts hold ``p``'s (`Core.Reads.combine`)."""
    e = _Encoder()
    return _Decoder(ask(f"reads.combine {e.reads(p)} {e.reads(c)}"), e.named).reads()


def certified_from(graph: Graph, cut=frozenset(), *, grid=False) -> int:
    """L0: the least floor on every free count from which the certain reads (``must``, ``missing``, ``some``) hold:
    the largest threshold the eventual transfers recorded."""
    return max((start for _, start in _eventually(graph, cut, grid)[1]), default=1)


def uncertified_builds(graph: Graph, cut=frozenset(), *, grid=False) -> tuple:
    """(count leaf, its least traced size or None where not recorded, threshold) for each free count a threshold of
    the certain reads reads (`certified_from`) that some traced build (`Graph.least_built`) may hold below it; none for
    a graph with no traced build."""
    found = {}
    if not graph.least_built:
        return ()
    for leaves, start in _eventually(graph, cut, grid)[1]:
        for leaf in leaves:
            key = leaf.name if isinstance(leaf, Dim) else f"positions of {leaf.tensor}" if isinstance(leaf, _Count) \
                else leaf
            built = graph.least_built.get(key)
            if built is None or built < start:
                found[key] = (key, built, max(start, found.get(key, (None, None, 0))[2]))
    return tuple(found.values())


def grid_edges(graph: Graph, cut) -> frozenset:
    """Fixed-grid promotions in the actual eventual pull (before the final may/must combination)."""
    return _eventually(graph, cut, True)[2]


def _eventually(graph: Graph, cut, grid=False) -> tuple[tuple[dict, dict], tuple, frozenset]:
    """(`reads` at every large enough length, the threshold pairs and fixed-grid edges recorded): each
    transfer holds from its own threshold on, so all of them from the largest."""
    from .rule_memo import once, suspended

    def compute():
        spans, thresholds, promoted = _spans(graph), [], set()
        with suspended():       # every transfer runs, none replayed from a memo
            found = _backward(graph, cut, spans, _floors(graph, spans), EVENTUALLY, thresholds,
                              promoted=promoted if grid else None)
        return found, tuple(dict.fromkeys(thresholds)), frozenset(promoted)
    return once(("eventual index reads", graph, cut, grid), graph, compute)


def _reads_at(graph: Graph, cut, floor: int, grid=False) -> tuple[dict, dict]:
    """`reads` with each free count at least ``floor``: sound at every such length (its blocks `reads` keeps)."""
    spans = _spans(graph)
    return _backward(graph, cut, spans, _floors(graph, spans), floor, [], promoted=set() if grid else None)


def token_reads(graph: Graph, cut, edges: dict, *, grid=False) -> frozenset:
    """Edges whose placement is lost without the visible-token variation premise."""
    from .graph import ONE_HOT
    from .primitives import of
    if not core.available() or not any(t.encoding == ONE_HOT for t in graph.tensors.values()):
        return frozenset()
    if not any(of(op).index_map(op).mask is not None for op in graph.ops):
        return frozenset()
    spans = _spans(graph)
    _, without = _backward(graph, cut, spans, _floors(graph, spans), EVENTUALLY, [], varied=False,
                           promoted=set() if grid else None)
    return frozenset(k for k, r in edges.items() if r.some and not without[k].some)


def _pull_seed(op: Op, slot: int, dense: bool, cut: bool) -> bool:
    """Transport a physical seed, not an ALL record: the latter omits hidden coordinates."""
    from .defn.reads import movement_wire
    from .primitives import of
    from .primitives.base import term_for
    if not dense or len(op.inputs) != 1 or not core.available():
        return False
    wire = movement_wire(op, term_for(of(op), op), "reads.regroup")
    return wire is not None and ask(f"{wire} {slot} {int(dense)} {int(cut)}") == "1"


def _reader(op, declaration, m, target, frame):
    """Serialize a direct row edge and its cut, if any. An identity copies the
    frame; a row function established only by the coordinate action cannot."""
    from .defn.reads import feature_crop, movement_wire
    from .primitives import of
    from .primitives.base import term_for

    copy = not m.moves and not m.unsure and declaration.rows == 1 and m.positions == m.keys == "identity"
    interval = None
    if copy:
        if m.features and (crop := feature_crop(op)):
            (_, k, _), _, (lo, hi) = crop
            interval = k + 1, lo, hi
    elif frame:
        wire = movement_wire(op, term_for(of(op), op), "reads.rows") if len(op.inputs) == 1 else None
        if wire is None or ask(wire) != "1":
            frame = 0
    return f"{target} {frame} {int(copy)}", interval


def _feed_parents(op, declaration):
    """Retain every activation path not intercepted by a trainable contraction.
    At a port the finite term must be affine, its divisors guarded and its
    direct input pull zero at zero parameter (Scalar.Sample.jet_sound).
    This is not independence; live responses need the total-sum premise."""
    from .defn import scalar
    from .primitives import of
    from .primitives.base import term_for

    if op.param is None:
        return op.inputs
    parents = (*op.inputs, op.param)
    if not op.param.trainable or not any(m.whole for m in declaration.inputs):
        return parents
    prim = of(op)
    definition = term_for(prim, op)
    zeros = [False] * len(op.inputs)
    if definition is None or not prim.divisor_nonzero(op, zeros) or not scalar.affine(op, definition)[0]:
        return parents
    dead = scalar.jet(op, definition, zeros, True).dead
    return (op.param, *(x for x, m, gated in zip(op.inputs, declaration.inputs, dead) if not (m.whole and gated)))


def _private_feeds(graph, declarations):
    """Count all occurrences, including duplicate arguments and tied parameter sites."""
    from collections import Counter

    uses = Counter(graph.loss_inputs)
    parents = {t: () for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        uses.update(op.inputs)
        if op.param is not None:
            uses[op.param] += 1
            parents[op.param] = ()
        parents[op.output] = _feed_parents(op, declarations[op.output])
    def exclusive(boundary=()):
        # With a boundary, check only the previously unplaced portion of a
        # feed. This second check can avoid a refusal, never add evidence.
        vertices = {x: str(i) for i, x in enumerate(t for t in parents if t not in boundary)}
        records = ["reads.private", str(len(vertices))]
        for x in vertices:
            ids = [vertices[t] for t in parents[x] if t in vertices]
            records.extend((str(uses[x]), str(len(ids)), *ids))
        return {x for x, flag in zip(vertices, ask(" ".join(records)).split(), strict=True) if flag == "1"}
    return exclusive


def _row_frames(graph, cut, declarations):
    """All direct readers, not just a path witnessing placement. A shared
    suffix is evaluated once. Frame 0 is unsupported; 1 is a conflicting join."""
    # Tensor.source is the coordinate identity of structural copies (parts.split).
    # Join their actual readers at that source, not at an input of the projection:
    # disjoint row slices may both read every input feature.
    sources, pending, frames = {}, {}, {}
    for t in graph.loss_inputs:
        pending.setdefault(t.source, []).append((f"0 {2 if graph.objectives[t].law is None else 0} 0", None))
    for op in graph.ops:
        sources.setdefault(op.output.source, []).append(op)
    for n, (source, group) in enumerate(reversed(sources.items()), 1):
        readers = pending.pop(source, ())
        if not readers:
            continue
        # Propose an order; the core checks every interval. Bound the
        # certificate like the read domain's other lists (Reads.maxListed).
        if len(readers) > 64:
            frame = 0
        else:
            ordered = sorted((part or (0, 0, 0), edge) for edge, part in readers)
            rows = (f"{edge} {axis} {_rat(lo)} {_rat(hi)}" for (axis, lo, hi), edge in ordered)
            frame = int(ask(" ".join(["reads.frame", str(n), str(len(readers)), *rows])))
        # Structural copies repeat the same edge. Distinct slots, even of
        # the same input, remain distinct summands.
        edges = set()
        for op in group:
            y = op.output
            frames[y] = frame
            decl = declarations[y]
            for i, (x, m) in enumerate(zip(op.inputs, decl.inputs)):
                if not m.detached and (id(op), i) not in cut:
                    edges.add((x.source, i, _reader(op, decl, m, n, frame)))
        for parent, _, data in edges:
            pending.setdefault(parent, []).append(data)
    return frames


def _backward(graph: Graph, cut, spans: dict, floors: dict, at, thresholds: list, varied=True,
              promoted=None) -> tuple[dict, dict]:
    from .primitives import of
    from .primitives.base import term_for
    declarations = {op.output: of(op).index_map(op) for op in graph.ops}
    track = core.available() and any(d.mask is not None for d in declarations.values())
    frames = private = exclusive = unplaced = None
    if track:
        rows, uses = _flows(graph, declarations, spans, varied)
    # Need.compete for key cross-entropy, Need.unknown for an unspecified cotangent.
    demands = {t: {"3" if graph.objectives[t].law == "cross_entropy" else "0"} for t in graph.loss_inputs}
    unlocated = set()

    def seed(t):
        floor = floors[t][0]
        if track:
            m, _, _ = _demand(Map(), "seed", rows[t], _Rows(), demands[t])
            x = Input(m, spans[t], floor, t.dims)
            (found,), recorded = transfer([x], spans[t], t.dims, ALL, at)
        else:
            found, recorded = _seed(floor, at)
        thresholds.extend(recorded)
        return found

    def pull(op, out):
        nonlocal frames, private, exclusive, unplaced
        from .defn.reads import with_siblings
        y = op.output
        maps = list(with_siblings(op, spans, declarations[y].inputs))
        managed = set()      # the inputs whose row analysis (`_demand`) governs them: reading a mask's rows
        if track and not out.unread:
            full = out.some and out.must is None and not out.missing and not out.blocks
            for i, (x, m) in enumerate(zip(op.inputs, maps)):
                if m.detached or (id(op), i) in cut:
                    continue
                use = m.row_use or uses[op]
                others = tuple(_siblings(op, i, declarations, rows)) if use == "partition" else ()
                if use == "whole":
                    use += " " + _list(_value_lives(op.inputs[1], declarations, rows))
                uniform = x not in declarations or declarations[x].uniform
                maps[i], need, key = _demand(m, use, rows[x], rows[y], demands.get(y, ()),
                                              others, y in unlocated, full, uniform)
                demands.setdefault(x, set()).add(need)
                if rows[y].zone != "clear":
                    managed.add(i)
                if key:
                    unlocated.add(x)
        if y in dense:
            for i, x in enumerate(op.inputs):
                if _pull_seed(op, i, True, maps[i].detached or (id(op), i) in cut):
                    dense.add(x)
                    present, recorded = _seed(_grid_floor(x), at)
                    thresholds.extend(recorded)
                    if present.some:
                        return [seed(x)]
        if (promoted is not None and not track and core.available() and not out.unread
                and any(m.positions == "top" for m in maps)):
            extra = []
            placed = _grid_reads(op, term_for(of(op), op), maps, at, extra)
            changed = [i for i, (m, p) in enumerate(zip(maps, placed)) if m != p and (id(op), i) not in cut]
            if changed:
                if frames is None:
                    frames = _row_frames(graph, cut, declarations)
                    exclusive = _private_feeds(graph, declarations)
                    private = exclusive()
                if frames.get(y):
                    shared = {op.inputs[i] for i in changed} - private
                    if shared and unplaced is None:
                        # Keep a pre-existing, independent direct reading (e.g.
                        # a residual plus a broadcast of its own mean).
                        placed_before = {t for t, r in reads(graph, cut)[0].items() if r.some}
                        unplaced = placed_before | exclusive(placed_before)
                    if frames[y] == 1 or shared and not shared <= unplaced:
                        from .errors import DerivationError
                        raise DerivationError(f"{y.name}: competing paths: no joint witness for the fixed-grid adjoint")
                    if not shared:
                        thresholds.extend(extra)
                        for i in changed:
                            promoted.add((id(op), i))
                            maps[i] = placed[i]
        found, recorded = _pull(op, out, spans, floors, at, maps, managed)
        thresholds.extend(recorded)
        return found

    # A loss seed reads every physical entry (seedAt_holds), including hidden slots. An ALL
    # record alone does not say that. Only transport the seed itself, never through a mask.
    dense = set(graph.loss_inputs) if core.available() and not track else set()
    seeds = {t: seed(t) for t in graph.loss_inputs}
    name = "eventually" if at is EVENTUALLY else f"from {at}"
    key = f"index reads {name} varied={varied} grid={promoted is not None}"
    return dataflow.backward(graph, key, seeds, pull, join, NONE, cut)
