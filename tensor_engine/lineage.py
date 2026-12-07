"""Source lineage: which entries of which init sources each tensor reads, feature coordinate by coordinate.

The sources are `provenance`'s (graph inputs and random matrices, named by their parameter):
`provenance.init_provenance` tracks each tensor's lineage alongside its parity, every op handing its inputs' lineage on
by its primitive's rule (`Primitive.lineage`). This module is the coordinate algebra.

A tensor reads a source through pieces of its feature coordinates, read in a `Frame` of the source's entries: an own
piece maps each entry of a box to one source entry, axis by axis (a regrouping, a slice, a concatenation; the same
entry along an axis it copies, `Piece.axes`: one weight applied along an axis of its input; any row of a table read at
fixed rows, `Frame.gathered`); a spread piece lets every entry of its box read any entry of a box of the source (a
contraction, a broadcast). Positions are not tracked: entries of one source at different positions are never taken as
independent.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import IntEnum
from fractions import Fraction
from itertools import combinations

from .exponents import ONE


WHOLE = (Fraction(0), Fraction(1))      # an interval [start, stop) of an axis, in fractions of its extent


class Coupling(IntEnum):
    """`Piece.coupled`, weakest first: a statistic of a fixed-size group its entries passed."""
    NONE = 0
    SCALED = 1      # scaled by it (a fixed-head norm)
    NORMED = 2      # read only through it (`normed`)
    CENTRED = 3     # its mean subtracted: correlated at second order


@dataclass(frozen=True)
class Frame:
    """A contiguous block of a source's entries (row-major, in fractions of them all), laid out as ``dims``, or as
    rows of ``dims`` along its leading stored axes ``gathered``, read at untracked rows (a table read at fixed rows).
    ``layout``: the dims the source was first read in, where regrouped since (empty: ``dims``); blocks are one
    coordinate only between frames of one layout (a use with a prefix axis of uncorrelated inputs lays its own out)."""
    dims: tuple
    block: tuple = WHOLE
    gathered: tuple = ()
    layout: tuple = ()

    def regrouped(self, dims: tuple, block: tuple) -> "Frame":
        """This frame's ``block`` laid out as ``dims``."""
        layout = self.layout or self.dims
        return Frame(dims, block, self.gathered, () if layout == dims else layout)


@dataclass(frozen=True)
class Piece:
    frame: Frame            # the source entries its coordinates are read in
    region: tuple           # the tensor's coordinates it covers: an interval per feature axis
    image: tuple            # the source coordinates it reads: an interval per frame axis
    own: bool               # each entry reads the one entry the per-axis increasing affine map region -> image gives
    via: frozenset | None   # a matrix use's input parity (`provenance.distinct_uses`); None: its uses are one source
    coupled: Coupling = Coupling.NONE     # a statistic of a fixed-size group its entries passed (a norm over a head)
    axes: tuple | None = None   # an own piece's tensor axis per frame axis, None: frame axis k is tensor axis k; the
                                # tensor axes it names none of are copies (one entry read at all their coordinates)
    repeats: frozenset = frozenset()    # an own piece's tensor axes each entry of its frame axis is read at several
                                        # consecutive coordinates of (a repeat)
    diluted: Fraction = Fraction(0)     # its entries read only through a fixed number of sums, each over distinct
                                        # source entries of width^diluted terms (`diluted`)


def whole(dims) -> tuple:
    return (WHOLE,) * len(dims)


def source(name: str, dims, via: frozenset | None = None, along: tuple | None = None, block: tuple = WHOLE,
           gathered: tuple = ()) -> dict:
    """The lineage of a source's output: each entry reads itself. ``along``: the output axes the source's entries are
    laid out on (None: all), the others copies of them; ``block``, ``gathered``: the entries read (`Frame`)."""
    dims = tuple(dims)
    along = tuple(range(len(dims))) if along is None else tuple(along)
    frame = tuple(dims[k] for k in along)
    axes = None if along == tuple(range(len(dims))) else along
    return {name: frozenset({Piece(Frame(frame, tuple(block), tuple(gathered)), whole(dims), whole(frame), True, via,
                                   axes=axes)})}


def merged(lineages) -> dict:
    out = {}
    for lineage in lineages:
        for name, pieces in lineage.items():
            out[name] = out.get(name, frozenset()) | pieces
    return out


def spread(lineage: dict, dims) -> dict:
    """Every entry of a tensor of ``dims`` reads all that the entries of ``lineage``'s tensor read."""
    def spread_piece(p):
        coupled = p.coupled if p.coupled == Coupling.CENTRED else Coupling.NONE
        return replace(p, region=whole(dims), own=False, axes=None, repeats=frozenset(), image=read_entries(p),
                       coupled=coupled)
    return {name: frozenset(map(spread_piece, pieces)) for name, pieces in lineage.items()}


def normed(lineage: dict, dims) -> dict:
    """Every entry of a tensor of ``dims`` reads ``lineage``'s tensor only through its norm (a random map over a fixed
    side: uncorrelated entries, dependent through it)."""
    return coupled(spread(lineage, dims), Coupling.NORMED)


def unnormed(lineage: dict) -> dict:
    """``lineage`` without its reads through a fixed-size input's norm (`normed`)."""
    return _kept(lineage, lambda p: p.coupled != Coupling.NORMED)


def norms(lineage: dict) -> dict:
    """Only ``lineage``'s reads through a fixed-size input's norm (`normed`)."""
    return _kept(lineage, lambda p: p.coupled == Coupling.NORMED)


def diluted(lineage: dict, sources, extent: Fraction) -> dict:
    """``lineage`` with ``sources`` read only through a fixed number of sums over ``extent`` (a width exponent) terms,
    each reading distinct entries of them: one entry moves each sum, and any function of them, by
    O(width^(-extent/2)) relative (non-cancelling sums of non-saturating sizes). Not their reads through a fixed-size
    input's norm (`normed`): one entry of it moves every term."""
    def dilute(p):
        return p if p.coupled == Coupling.NORMED else replace(p, diluted=max(p.diluted, extent))
    return {name: frozenset(map(dilute, pieces)) if name in sources else pieces for name, pieces in lineage.items()}


def undiluted(lineage: dict, extent: Fraction) -> dict:
    """``lineage`` without its pieces diluted over at least ``extent`` (`diluted`)."""
    return _kept(lineage, lambda p: p.diluted < extent)


def _kept(lineage: dict, keep) -> dict:
    out = {name: frozenset(filter(keep, pieces)) for name, pieces in lineage.items()}
    return {name: pieces for name, pieces in out.items() if pieces}


def coupled(lineage: dict, how: Coupling) -> dict:
    """Every entry having passed a statistic over a fixed-size group of entries (``how``: `Piece.coupled`; a piece
    keeps the stronger of its coupling and ``how``)."""
    def couple(p):
        return replace(p, coupled=max(p.coupled, how))
    return {name: frozenset(map(couple, pieces)) for name, pieces in lineage.items()}


def onto(lineage: dict, dims, out_dims) -> dict:
    """A tensor of ``dims`` carried coordinate by coordinate into one of ``out_dims`` (spread where they differ)."""
    return lineage if tuple(dims) == tuple(out_dims) else spread(lineage, out_dims)


def regrouped(lineage: dict, before, after) -> dict:
    """The feature dims ``before`` regrouped row-major into ``after``. An own piece covering the tensor and reading a
    contiguous block of its frame (partial on the leading axis only, the others laid out as ``before``; whole in a
    gathered frame, whose rows are not contiguous) reads each entry at its own flat offset, so it is read alike in that
    block laid out as ``after``. A whole one with copy axes keeps them where the regrouping leaves them and the axes it
    reads after them alone (its frame's trailing axes regrouped alike); any other piece (a repeat's too) is spread."""
    kept = next((k for k, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    moved = tuple(range(kept, len(before)))

    def regroup(p):
        (i0, i1), (b0, b1) = p.image[0] if p.image else WHOLE, p.frame.block
        own = p.own and not p.repeats
        if (own and p.axes is None and p.region == whole(before) and p.image[1:] == whole(before[1:])
                and p.frame.dims[1:] == tuple(before[1:]) and (not p.frame.gathered or (i0, i1) == WHOLE)):
            block = (b0 + i0 * (b1 - b0), b0 + i1 * (b1 - b0))
            frame = p.frame.regrouped(tuple(after), block)
            return replace(p, frame=frame, region=whole(after), image=whole(after))
        if (own and p.axes is not None and moved and p.axes[-len(moved):] == moved and p.region == whole(before)
                and p.image == whole(p.frame.dims) and p.frame.dims[-len(moved):] == tuple(before[kept:])):
            frame = p.frame.dims[:-len(moved)] + tuple(after[kept:])
            return replace(p, frame=p.frame.regrouped(frame, p.frame.block), region=whole(after), image=whole(frame),
                           axes=p.axes[:-len(moved)] + tuple(range(kept, len(after))))
        return replace(p, region=whole(after), own=False, axes=None, repeats=frozenset(), image=read_entries(p))
    return {name: frozenset(map(regroup, pieces)) for name, pieces in lineage.items()}


def copied(lineage: dict, sources, repeats: frozenset = frozenset()) -> dict:
    """A tensor carried into one whose axis j is its axis ``sources[j]`` (repeated where j is in ``repeats``) or, None,
    a new axis of copies of it."""
    def carry(p):
        region = tuple(WHOLE if i is None else p.region[i] for i in sources)
        if not p.own:
            return replace(p, region=region)
        axes = tuple(sources.index(k) for k in _read(p))
        return replace(p, region=region, axes=None if axes == tuple(range(len(sources))) else axes,
                       repeats=frozenset(sources.index(k) for k in p.repeats) | repeats)
    return {name: frozenset(map(carry, pieces)) for name, pieces in lineage.items()}


def sliced(lineage: dict, kept: dict) -> dict:
    """The entries in the fraction ``kept[a]`` of each feature axis ``a``, in the slice's coordinates."""
    out = {}
    for name, pieces in lineage.items():
        cut = frozenset(c for c in (_cut(p, kept) for p in pieces) if c is not None)
        if cut:
            out[name] = cut
    return out


def _cut(p: Piece, kept: dict) -> Piece | None:
    region, image = list(p.region), list(p.image)
    for axis, (k0, k1) in kept.items():
        r0, r1 = region[axis]
        lo, hi = max(r0, k0), min(r1, k1)
        if lo >= hi:
            return None
        if p.own and (f := _frame_axis(p, axis)) is not None:
            i0, i1 = image[f]
            slope = (i1 - i0) / (r1 - r0)
            image[f] = (i0 + (lo - r0) * slope, i0 + (hi - r0) * slope)
        region[axis] = ((lo - k0) / (k1 - k0), (hi - k0) / (k1 - k0))
    return replace(p, region=tuple(region), image=tuple(image))


def placed(lineage: dict, axis: int, at: tuple) -> dict:
    """A part of a concatenation along feature ``axis``, placed at the fraction ``at`` of it."""
    a0, a1 = at

    def move(p):
        r0, r1 = p.region[axis]
        return replace(p, region=p.region[:axis] + ((a0 + r0 * (a1 - a0), a0 + r1 * (a1 - a0)),) + p.region[axis + 1:])
    return {name: frozenset(map(move, pieces)) for name, pieces in lineage.items()}


def paired(lineage: dict, axis: int) -> dict:
    """Each coordinate i of feature ``axis`` (of even extent d) also reading what i +- d/2 reads (a rotate-half pair):
    an own piece's halves placed onto each other, a spread piece's region widened along ``axis`` to its pair's."""
    half = Fraction(1, 2)
    halves = ((Fraction(0), half), (half, Fraction(1)))

    def pair(p):
        swapped = [q for h, other in zip(halves, reversed(halves))
                   for q in placed(sliced({"": {p}}, {axis: h}), axis, other).get("", ())]
        if p.own:
            return {p, *swapped}
        spans = [q.region[axis] for q in (p, *swapped)]
        hull = (min(lo for lo, _ in spans), max(hi for _, hi in spans))
        return {replace(p, region=p.region[:axis] + (hull,) + p.region[axis + 1:])}
    return {name: frozenset(q for p in pieces for q in pair(p)) for name, pieces in lineage.items()}


def overlaps(a: tuple, b: tuple) -> bool:
    """Whether intervals ``a`` and ``b`` share a point."""
    return max(a[0], b[0]) < min(a[1], b[1])


def read_entries(p: Piece) -> tuple:
    """The frame entries a piece reads: its image, widened along a repeat to the whole entries it lies in (a repeat's
    image is the tensor's coordinates mapped linearly into the frame, each entry's span read by all its copies;
    whole at the base size, which contains them at every multiple of it; unknown: the whole axis)."""
    def entries(f, interval):
        n = p.frame.dims[f].base_size
        if n is None:
            return WHOLE
        return Fraction(math.floor(interval[0] * n), n), Fraction(math.ceil(interval[1] * n), n)
    repeated = {_frame_axis(p, axis) for axis in p.repeats}
    return tuple(entries(f, i) if f in repeated else i for f, i in enumerate(p.image))


def read_span(p: Piece) -> tuple:
    """The entries of its frame's layout a piece may read, a row-major interval in fractions of them: its frame's
    block, narrowed along the frame's leading axis to the entries read there (a gathered frame's rows are untracked:
    the block)."""
    lo, hi = p.frame.block
    if p.frame.gathered or not p.image:
        return lo, hi
    first, last = read_entries(p)[0]
    return lo + first * (hi - lo), lo + last * (hi - lo)


def shares(p: Piece, q: Piece) -> bool:
    """Whether two pieces of one source may read a common entry, at any coordinates. Frames of different layouts
    (`Frame.layout`) are not compared, their blocks being no one coordinate; of one layout, overlapping `read_span`s
    that `read_overlap`."""
    if (p.frame.layout or p.frame.dims) != (q.frame.layout or q.frame.dims):
        return True
    return overlaps(read_span(p), read_span(q)) and read_overlap(p, q)


def read_overlap(p: Piece, q: Piece) -> bool:
    """Whether two pieces may read a common source entry: overlapping blocks, read in different frames (not compared)
    or at overlapping entries of one frame (`read_entries`)."""
    if not overlaps(p.frame.block, q.frame.block):
        return False
    return p.frame != q.frame or all(map(overlaps, read_entries(p), read_entries(q)))


def meet(p: Piece, q: Piece) -> bool:
    """Whether some entry both pieces cover reads one source entry through both (pieces read in different frames of
    overlapping blocks are not compared: taken to meet)."""
    common = [(max(a0, b0), min(a1, b1)) for (a0, a1), (b0, b1) in zip(p.region, q.region)]
    if any(lo >= hi for lo, hi in common) or not read_overlap(p, q):
        return False
    if p.frame != q.frame or not p.own and not q.own:
        return True
    if not p.own:
        p, q = q, p
    return all(_axis_meets(p, q, axis, lo, hi) for axis, (lo, hi) in enumerate(common))


def copied_along(lineage: dict, axis: int) -> frozenset:
    """The sources a tensor reads only as copies along feature ``axis``: every piece own, one entry at all its
    coordinates along it, or a repeat of a fixed-size frame axis (a fixed number of entries each read at a growing
    number of coordinates along a growing ``axis``)."""
    def copies(p):
        f = _frame_axis(p, axis)
        return p.own and (f is None or axis in p.repeats and p.frame.dims[f].size == ONE)
    return frozenset(name for name, pieces in lineage.items() if all(map(copies, pieces)))


def bounded_along(lineage: dict, axis: int) -> frozenset:
    """The sources a tensor reads only through own pieces that read their frame along feature ``axis`` and do not
    repeat it: each maps the axis one-to-one onto entries or fixed-size groups (scaled and centred coupling), so a term
    reads boundedly many of them and shares one with boundedly many other terms (rope's pairs; centred pieces too,
    which `repeated_along` counts as shared)."""
    return frozenset(name for name, pieces in lineage.items()
                     if all(p.own and _frame_axis(p, axis) is not None and axis not in p.repeats for p in pieces))


def repeated_along(lineage: dict, axis: int, extent: int | None, free: tuple[int, ...] = ()) -> list[str]:
    """The sources a tensor reads one entry of at two coordinates that differ along feature ``axis`` (of ``extent``
    entries; None: unknown), whatever they are along the axes ``free`` (a sum's other summed axes), correlating them:
    a spread piece (but one read through a norm, `normed`), a centred one or an own one copied or repeated along the
    axis spanning more than one of them, or two pieces whose regions meet off the axis and ``free`` reading
    overlapping entries (an own piece alone reads distinct entries along an axis it reads its frame along and does
    not repeat, and so do two of one frame and use that read it by one map; two spread pieces of one region and
    coupling read as one does)."""
    if extent == 1:                 # one coordinate: none differ along it
        return []

    def spans(p):
        r0, r1 = p.region[axis]
        return extent is None or (r1 - r0) * extent > 1

    def one_read(p, q):
        if not p.own and not q.own:
            return p.region == q.region and p.coupled == q.coupled
        f = _frame_axis(p, axis)
        return (p.own and q.own and (p.frame, p.via) == (q.frame, q.via) and f is not None
                and f == _frame_axis(q, axis) and axis not in p.repeats | q.repeats and _line(p, axis) == _line(q, axis))

    def overlap(p, q):
        off_axis = all(overlaps(a, b) for k, (a, b) in enumerate(zip(p.region, q.region))
                       if k != axis and k not in free)
        return off_axis and not one_read(p, q) and read_overlap(p, q)

    def shared(p):
        copy = p.own and (_frame_axis(p, axis) is None or axis in p.repeats)
        return (not p.own and p.coupled != Coupling.NORMED or p.coupled == Coupling.CENTRED or copy) and spans(p)
    return sorted(name for name, pieces in lineage.items()
                  if any(map(shared, pieces)) or any(overlap(p, q) for p, q in combinations(pieces, 2)))


def _axis_meets(p: Piece, q: Piece, axis: int, lo, hi) -> bool:
    """Along one axis, on [lo, hi) of the region: own ``p`` reads an entry ``q`` reads (q own: the same entry; own
    pieces of one frame on one tensor axis have one slope, the ratio of the axis's extent to the frame axis's). Taken
    to meet where p copies or repeats along it, or the two read it along different frame axes."""
    f = _frame_axis(p, axis)
    if f is None or axis in p.repeats:
        return True
    slope, offset = _line(p, axis)
    if not q.own:
        j0, j1 = q.image[f]
        return max(lo, (j0 - offset) / slope) < min(hi, (j1 - offset) / slope)
    return _frame_axis(q, axis) != f or axis in q.repeats or _line(q, axis) == (slope, offset)


def _read(p: Piece) -> tuple:
    """An own piece's tensor axis per frame axis (`Piece.axes`)."""
    return tuple(range(len(p.image))) if p.axes is None else p.axes


def _frame_axis(p: Piece, axis: int) -> int | None:
    """The frame axis an own piece reads along tensor ``axis`` (None: a copy axis)."""
    read = _read(p)
    return read.index(axis) if axis in read else None


def _line(piece: Piece, axis: int) -> tuple:
    """An own piece's map along tensor ``axis`` from the tensor's coordinate to its frame's: (slope, offset)."""
    (r0, r1), (i0, i1) = piece.region[axis], piece.image[_frame_axis(piece, axis)]
    slope = (i1 - i0) / (r1 - r0)
    return slope, i0 - r0 * slope
