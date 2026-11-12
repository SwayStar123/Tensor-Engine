"""Source lineage: which entries of which init sources each tensor reads, feature coordinate by coordinate.

The sources are `provenance`'s (graph inputs and random matrices, named by their parameter):
`provenance.init_provenance` tracks each tensor's lineage alongside its parity, every op handing its inputs' lineage on
by its primitive's rule (`Primitive.lineage`). This module is the coordinate algebra.

A tensor reads a source through pieces of its feature coordinates, read in a `Frame` of the source's entries: an own
piece maps each entry of a box to one source entry, axis by axis (a regrouping, a slice, a concatenation; the same
entry along an axis it copies, `Piece.axes`: one weight applied along an axis of its input); a spread
piece lets every entry of its box read any entry of a box of the source (a contraction, a broadcast). Positions are not
tracked: entries of one source at different positions are never taken as independent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations

WHOLE = (Fraction(0), Fraction(1))      # an interval [start, stop) of an axis, in fractions of its extent


@dataclass(frozen=True)
class Frame:
    """A contiguous block of a source's entries (row-major, in fractions of them all), laid out as ``dims``."""
    dims: tuple
    block: tuple = WHOLE


@dataclass(frozen=True)
class Piece:
    frame: Frame            # the source entries its coordinates are read in
    region: tuple           # the tensor's coordinates it covers: an interval per feature axis
    image: tuple            # the source coordinates it reads: an interval per frame axis
    own: bool               # each entry reads the one entry the per-axis increasing affine map region -> image gives
    via: frozenset | None   # a matrix use's input parity (`provenance.distinct_uses`); None: its uses are one source
    coupled: str | None = None  # its entries passed a statistic of a fixed-size group (a norm over a head, `normed`):
                                # "scaled" by it, or "centred" (its mean subtracted: correlated at second order)
    axes: tuple | None = None   # an own piece's tensor axis per frame axis, frame axis k is tensor axis k if absent
                                # an entry None: that frame axis pinned to its one-entry image
                                # a tensor axis named by no entry: a copy axis (one entry read at all its coordinates)


def whole(dims) -> tuple:
    return (WHOLE,) * len(dims)


def source(name: str, dims, via: frozenset | None = None, along: tuple | None = None) -> dict:
    """The lineage of a source's output: each entry reads itself. ``along``: the output axes the source's entries are
    laid out on (None: all), the others copies of them."""
    dims = tuple(dims)
    along = tuple(range(len(dims))) if along is None else tuple(along)
    frame = tuple(dims[k] for k in along)
    axes = None if len(along) == len(dims) else along
    return {name: frozenset({Piece(Frame(frame), whole(dims), whole(frame), True, via, axes=axes)})}


def merged(lineages) -> dict:
    out = {}
    for lineage in lineages:
        for name, pieces in lineage.items():
            out[name] = out.get(name, frozenset()) | pieces
    return out


def spread(lineage: dict, dims) -> dict:
    """Every entry of a tensor of ``dims`` reads all that the entries of ``lineage``'s tensor read."""
    return {name: frozenset(replace(p, region=whole(dims), own=False, axes=None, coupled=p.coupled
                                    if p.coupled == "centred" else None) for p in pieces)
            for name, pieces in lineage.items()}


def normed(lineage: dict, dims) -> dict:
    """Every entry of a tensor of ``dims`` reads ``lineage``'s tensor only through its norm (a random map over a fixed
    side: uncorrelated entries, dependent through it)."""
    return coupled(spread(lineage, dims), "scaled")


def unnormed(lineage: dict) -> dict:
    """``lineage`` without its reads through a fixed-size input's norm (`normed`)."""
    return _kept(lineage, lambda p: p.own or p.coupled != "scaled")


def norms(lineage: dict) -> dict:
    """Only ``lineage``'s reads through a fixed-size input's norm (`normed`)."""
    return _kept(lineage, lambda p: not p.own and p.coupled == "scaled")


def _kept(lineage: dict, keep) -> dict:
    out = {name: frozenset(filter(keep, pieces)) for name, pieces in lineage.items()}
    return {name: pieces for name, pieces in out.items() if pieces}


def coupled(lineage: dict, how: str) -> dict:
    """Every entry having passed a statistic over a fixed-size group of entries (``how``: `Piece.coupled`)."""
    def couple(p):
        return replace(p, coupled="centred" if "centred" in (p.coupled, how) else how)
    return {name: frozenset(map(couple, pieces)) for name, pieces in lineage.items()}


def onto(lineage: dict, dims, out_dims) -> dict:
    """A tensor of ``dims`` carried coordinate by coordinate into one of ``out_dims`` (spread where they differ)."""
    return lineage if tuple(dims) == tuple(out_dims) else spread(lineage, out_dims)


def regrouped(lineage: dict, before, after) -> dict:
    """The feature dims ``before`` regrouped row-major into ``after``. An own piece covering the tensor and reading a
    contiguous block of its frame (partial or pinned on the leading frame axis only, the others laid out as ``before``)
    reads each entry at its own flat offset, so it is read alike in that block laid out as ``after``. A whole one with
    copy axes keeps them where the regrouping leaves them and the axes it reads after them alone (its frame's trailing
    axes regrouped alike); any other piece is spread."""
    kept = next((k for k, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    moved = tuple(range(kept, len(before)))

    def regroup(p):
        (i0, i1), (b0, b1) = p.image[0] if p.image else WHOLE, p.frame.block
        read = _read(p)
        start = 0 if read[:1] == (None,) else 1             # the leading frame axis pinned, or tensor axis 0
        if (p.own and read[:1] in ((), (None,), (0,)) and read[1:] == tuple(range(start, len(before)))
                and p.region == whole(before) and p.image[1:] == whole(before[start:])
                and p.frame.dims[1:] == tuple(before[start:])):
            block = (b0 + i0 * (b1 - b0), b0 + i1 * (b1 - b0))
            return replace(p, frame=Frame(tuple(after), block), region=whole(after), image=whole(after), axes=None)
        if (p.own and p.axes is not None and moved and p.axes[-len(moved):] == moved and p.region == whole(before)
                and p.image == whole(p.frame.dims)):
            frame = p.frame.dims[:-len(moved)] + tuple(after[kept:])
            return replace(p, frame=Frame(frame, p.frame.block), region=whole(after), image=whole(frame),
                           axes=_axes(p.axes[:-len(moved)] + tuple(range(kept, len(after))), len(after)))
        return replace(p, region=whole(after), own=False, axes=None)    # moved entries: a read through a norm stays one
    return {name: frozenset(map(regroup, pieces)) for name, pieces in lineage.items()}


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


def copied(lineage: dict, sources: tuple) -> dict:
    """Copies along new axes: output axis j is input axis ``sources[j]``, or (None) a new axis each coordinate of which
    reads the input's entries (an own piece keeps its per-entry reading, the new axes its copy axes)."""
    def copy(p):
        region = tuple(WHOLE if i is None else p.region[i] for i in sources)
        if not p.own:
            return replace(p, region=region)
        return replace(p, region=region, axes=_axes(tuple(None if t is None else sources.index(t) for t in _read(p)),
                                                    len(region)))
    return {name: frozenset(map(copy, pieces)) for name, pieces in lineage.items()}


def dropped(lineage: dict, axes) -> dict:
    """The tensor's feature ``axes`` removed, each sliced to one entry (`sliced`): an own piece's frame axes read along
    them are pinned to that entry."""
    def renumber(t):
        return None if t is None or t in axes else t - sum(a < t for a in axes)

    def drop(p):
        region = tuple(r for k, r in enumerate(p.region) if k not in axes)
        if not p.own:
            return replace(p, region=region)
        return replace(p, region=region, axes=_axes(tuple(map(renumber, _read(p))), len(region)))
    return {name: frozenset(map(drop, pieces)) for name, pieces in lineage.items()}


def placed(lineage: dict, axis: int, at: tuple) -> dict:
    """A part of a concatenation along feature ``axis``, placed at the fraction ``at`` of it."""
    a0, a1 = at

    def move(p):
        r0, r1 = p.region[axis]
        return replace(p, region=p.region[:axis] + ((a0 + r0 * (a1 - a0), a0 + r1 * (a1 - a0)),) + p.region[axis + 1:])
    return {name: frozenset(map(move, pieces)) for name, pieces in lineage.items()}


def meet(p: Piece, q: Piece) -> bool:
    """Whether some entry both pieces cover reads one source entry through both (pieces read in different frames of
    overlapping blocks are not compared: taken to meet)."""
    common = [(max(a0, b0), min(a1, b1)) for (a0, a1), (b0, b1) in zip(p.region, q.region)]
    (a0, a1), (b0, b1) = p.frame.block, q.frame.block
    if any(lo >= hi for lo, hi in common) or max(a0, b0) >= min(a1, b1):
        return False
    if p.frame != q.frame:
        return True
    if not all(max(a0, b0) < min(a1, b1) for (a0, a1), (b0, b1) in zip(p.image, q.image)):
        return False
    if not p.own and not q.own:
        return True
    if not p.own:
        p, q = q, p
    return all(_axis_meets(p, q, axis, lo, hi) for axis, (lo, hi) in enumerate(common))


def repeated_along(lineage: dict, axis: int, extent: int | None, norms: bool = False) -> list[str]:
    """The sources a tensor reads one entry of at two coordinates that differ along feature ``axis`` (of ``extent``
    entries; None: unknown), correlating them: a spread piece (one read through a norm, `normed`, only with ``norms``),
    a centred one or an own one copied along the axis spanning more than one of them, or two pieces whose regions meet
    off the axis reading overlapping entries (an own piece alone reads distinct entries along an axis it reads its
    frame along, and so do own pieces of one frame on one line along it: they read one entry at one coordinate)."""
    def spans(p):
        r0, r1 = p.region[axis]
        return extent is None or (r1 - r0) * extent > 1

    def overlap(p, q):
        (a0, a1), (b0, b1) = p.frame.block, q.frame.block
        off_axis = all(max(c0, d0) < min(c1, d1) for k, ((c0, c1), (d0, d1)) in enumerate(zip(p.region, q.region))
                       if k != axis)
        aligned = (p.own and q.own and p.frame == q.frame and _frame_axis(p, axis) == _frame_axis(q, axis) is not None
                   and _line(p, axis) == _line(q, axis))
        return off_axis and not aligned and max(a0, b0) < min(a1, b1) and (
            p.frame != q.frame or all(max(c0, d0) < min(c1, d1) for (c0, c1), (d0, d1) in zip(p.image, q.image)))

    def shared(p):
        copy = p.own and _frame_axis(p, axis) is None
        return (not p.own and (norms or p.coupled != "scaled") or p.coupled == "centred" or copy) and spans(p)
    return sorted(name for name, pieces in lineage.items()
                  if any(map(shared, pieces)) or any(overlap(p, q) for p, q in combinations(pieces, 2)))


def _axis_meets(p: Piece, q: Piece, axis: int, lo, hi) -> bool:
    """Along one axis, on [lo, hi) of the region: own ``p`` reads an entry ``q`` reads (q own: the same entry; own
    pieces of one frame on one tensor axis have one slope, the ratio of the axis's extent to the frame axis's). Taken
    to meet where p copies along it or the two read it along different frame axes."""
    f = _frame_axis(p, axis)
    if f is None:
        return True
    slope, offset = _line(p, axis)
    if not q.own:
        j0, j1 = q.image[f]
        return max(lo, (j0 - offset) / slope) < min(hi, (j1 - offset) / slope)
    return _frame_axis(q, axis) != f or _line(q, axis) == (slope, offset)


def _axes(read: tuple, rank: int) -> tuple | None:
    """`Piece.axes` for an own piece reading frame axis k along tensor axis ``read[k]`` of ``rank``: None if identity."""
    return None if read == tuple(range(rank)) else read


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
