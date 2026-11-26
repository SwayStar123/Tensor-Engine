"""The index-map domain (`dataflow`): which positions and feature parts of each tensor the loss reads (`Reads`), pulled
back through each op's `Primitive.index_map`, and each tensor's position extent (forward) the pullback decides with.

A read set has a distinct top: ``TOP`` (possibly none) is not ``ALL`` (every position), so an unknown read never counts
as a proven one (`solve.unproven_edges`). Positions are anchored indices (k >= 0 from the start, k < 0 from the end);
a feature dim's read parts are intervals of its fraction [0, 1)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from . import dataflow
from .graph import Graph, Op, Tensor, exact_count, least_count, selected_positions


@dataclass(frozen=True)
class Reads:
    """Positions certainly read (``must``) and possibly read (``may``; None: every one, a ``must`` but the ``missing``
    ones from the start), whether some is certainly read, and per feature dim the parts of it read (absent: all of it),
    as ((dim, ((lo, hi), ...)), ...). Excluding positions from ``must`` only weakens it: every op may carry
    ``missing`` on."""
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


# ----- the relations an op's `index_map` states, per input ------------------------------------------------------------
@dataclass(frozen=True)
class Map:
    """How an output entry's position reads input positions (``positions``: "identity", broadcast-aware; "all"; "some",
    some position, which not known; "top"; "none"; "prefix", each position up to its own (a causal scan); ("pick", k);
    ("slice", slice); ("part", i), a positions concat's part i), none before ``lag`` (a constant first row, a state's factor before the state exists),
    and its features the input's:
    ``features`` (kind, output dim, input dim, lo, hi): "place" puts the input dim at [lo, hi) of the output's (a
    feature concat), "take" reads the output dim from [lo, hi) of the input's (a feature select); ``passes``: each
    entry reads its own coordinate of a dim both share (an elementwise op), else a shared dim is read whole. A dim
    named on two axes of either tensor (an (n, n) mixing's) is no one axis: it is read whole."""
    positions: object = "identity"
    features: tuple = ()
    passes: bool = False
    lag: int = 0
    through: bool = False       # read through other ops of the graph (a marker's: its `run` takes only their result)


def _positions(m: Map, out: Reads, extent, out_extent, parts, same: bool) -> Reads:
    """The input positions ``m`` reads for the output's ``out``, from the input's and the output's extents (None: not
    derived, `FREE`: no position axis; ``same``: its extent proven the output's, it the op's only positioned input or
    one of at least two positions, which cannot be the broadcast one) and a positions concat's part extents."""
    kind = m.positions if isinstance(m.positions, str) else m.positions[0]
    if out.unread or kind == "none":
        return NONE
    if kind == "top":
        return TOP
    if kind == "all":           # every position where the output's every one is read, else some (which: not known)
        return TOP if not out.some else replace(ALL, missing=out.missing) if out.must is None else SOME
    if kind == "some":
        return SOME if out.some else TOP
    if extent is FREE or kind == "identity" and _one(extent) and not _one(out_extent):
        return ALL if out.some else TOP         # its entries read wherever the output is: all, if any is
    if kind == "identity":
        if same or extent is not None and extent == out_extent:
            return out
        corner = frozenset({0, -1})             # read whether it broadcasts (one position) or matches
        return Reads(None if out.must is None else out.must & corner, _union(out.may, corner), out.some,
                     missing=out.missing)
    if kind == "prefix":        # each read position reads itself and, from the start, the ones before it
        before = out.may is None or any(k < 0 for k in out.may)
        return Reads(out.must, None if before else frozenset(range(max(out.may, default=-1) + 1)), out.some)
    if kind == "pick":
        k = frozenset({m.positions[1]})
        return exactly(k) if out.some else Reads(frozenset(), k, False)
    if kind == "slice":
        return _sliced(m.positions[1], out, extent)
    return _part(m.positions[1], out, parts)


def _lagged(read: Reads, lag: int, extent) -> Reads:
    """``read`` without its positions before ``lag``: one counted from the end kept certain only past lag within the
    least extent; every one, but those (some still read: an axis of no more than lag positions is a degenerate
    sequence, the read counts' scales do not describe it)."""
    if not lag or read.unread:
        return read
    if read.must is None:
        return replace(read, missing=read.missing | frozenset(range(lag)))
    least = 0 if extent in (None, FREE) else _least(extent)
    must = frozenset(k for k in read.must if (k if k >= 0 else least + k) >= lag)
    may = None if read.may is None else frozenset(k for k in read.may if k < 0 or k >= lag)
    return NONE if may == frozenset() else Reads(must, may, bool(must))


def _one(extent) -> bool:
    return extent is not FREE and extent is not None and exact_count(extent) == 1


def _least(extent) -> int:
    """A lower bound on ``extent``: a graph input's axis has at least one position (`counts.raw_scale`: the executors
    clamp a traced axis to one at least)."""
    if isinstance(extent, tuple) and extent[0] == "input":
        return max(1, least_count(extent))
    if isinstance(extent, tuple) and extent[0] in ("add", "mul"):
        bounds = [_least(arg) for arg in extent[1:]]
        return sum(bounds) if extent[0] == "add" else math.prod(bounds)
    return least_count(extent)


def _sliced(index: slice, out: Reads, extent) -> Reads:
    """The positions a slice of the position axis reads for the output's ``out``: placed where the extent cannot shift
    them (a clamp at an exact extent, a stride from the end over an extent below it), else some or unknown."""
    if index in (slice(None), slice(0, None)):
        return out
    picked = selected_positions(index)
    if not out.exact:
        return SOME if out.some else TOP
    if picked is None:
        return SOME
    if out.must is None:        # every kept position: clamped to an exact extent, else listed only within the least
        exact = None if extent is None else exact_count(extent)
        if exact is not None:   # the first `exact` from the start, or the last from the end (picked[-0:] keeps all)
            kept = picked[:exact] if picked.start >= 0 else picked[-exact:] if exact else range(0)
            return exactly(frozenset(p for p in kept if -exact <= p < exact))
        least = 0 if extent is None else least_count(extent)
        return exactly(frozenset(picked)) if not picked or -least <= picked[0] and picked[-1] < least else SOME
    if any(k < 0 for k in out.must) or (picked and picked[0] < 0):    # a clamp to the extent shifts these
        return SOME
    return exactly(frozenset(picked[k] for k in out.must if k < len(picked)))


def _part(i: int, out: Reads, parts) -> Reads:
    """Part ``i``'s positions of a positions concat read for the output's ``out``, each read position placed in its part
    from its side (within a part's least extent, else past its exact one); one not placed: unknown."""
    if out.must is None:
        return replace(ALL, missing=out.missing)
    if not out.exact or parts is None:
        return TOP
    found = set()
    for k in out.must:
        side = range(len(parts)) if k >= 0 else reversed(range(len(parts)))
        local = k if k >= 0 else -k - 1         # its index counted from its side
        for j in side:
            if local < least_count(parts[j]):
                if j == i:
                    found.add(local if k >= 0 else -local - 1)
                break
            if (exact := exact_count(parts[j])) is None:
                return TOP
            local -= exact
    return exactly(frozenset(found))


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
        else:                   # the output's fraction y reads lo + y (hi - lo) of the input's
            found.append((in_dim, _merged((lo + a * (hi - lo), lo + b * (hi - lo)) for a, b in parts)))
    shared = [(d, parts) for d, parts in out.features
              if m.passes and x.dims.count(d) == 1 and y.dims.count(d) == 1 and d not in related]
    return tuple(found + shared)


# ----- the domain over a graph ----------------------------------------------------------------------------------------
class _Free:
    """No position axis (a position-free tensor broadcast over every position)."""

    def __repr__(self):
        return "FREE"


FREE = _Free()


def extents(graph: Graph) -> dict[Tensor, object]:
    """Per tensor, its position count as a count expression (`FREE`; None: not derived): a graph input's own, a
    positions concat's recorded sum, a position-wise op's from its inputs' (one of exactly one position broadcast
    against the others)."""
    from .counts import POSITION_FREE, memo_position_counts
    from .primitives import of
    counts = memo_position_counts(graph)

    def source(t):
        return FREE if counts.get(t.name) == POSITION_FREE else ("input", t.name, 1)

    def transfer(op, ins):
        if counts.get(op.output.name) == POSITION_FREE:
            return FREE
        if op.attrs.get("physical_axis") == 1 and op.attrs.get("source_extent") is not None:
            return op.attrs["source_extent"]
        if of(op).position_map(op).rows is not None:
            placed = {e for e in ins if e is not FREE}
            wide = {e for e in placed if not _one(e)}
            found = wide if wide else placed
            if len(found) == 1 and None not in found:
                return found.pop()
        return None
    return dataflow.forward(graph, "position extents", source, transfer)


def _parts(op: Op):
    extent = op.attrs.get("source_extent")
    ok = op.attrs.get("physical_axis") == 1 and isinstance(extent, tuple) and extent[0] == "add" and len(extent) == len(op.inputs) + 1
    return extent[1:] if ok else None


def pulled(graph: Graph, op: Op, out: Reads) -> list[Reads]:
    """Per input of ``op``, what its `Primitive.index_map` reads of it for the output's ``out``."""
    return _pulled(op, out, extents(graph))


def _pulled(op: Op, out: Reads, spans: dict) -> list[Reads]:
    from .primitives import of
    found = []
    positioned = [x for x in op.inputs if spans[x] is not FREE]
    for x, m in zip(op.inputs, of(op).index_map(op)):
        # its extent is the output's where it is the only positioned input, or it has at least two positions (not
        # the one-position side of a broadcast)
        same = len(positioned) == 1 or spans[x] not in (None, FREE) and _least(spans[x]) >= 2
        reads = _lagged(_positions(m, out, spans[x], spans[op.output], _parts(op), same), m.lag, spans[x])
        found.append(reads if reads.unread else replace(reads, features=_features(m, out, x, op.output)))
    return found


def reads(graph: Graph, cut=frozenset()) -> tuple[dict[Tensor, Reads], dict]:
    """(per tensor, what the loss reads of it; per edge (id(op), input index), what it reads), through no ``cut``
    edge."""
    seeds, spans = {t: ALL for t in graph.loss_inputs}, extents(graph)
    return dataflow.backward(graph, "index reads", seeds, lambda op, out: _pulled(op, out, spans), join, NONE, cut)
