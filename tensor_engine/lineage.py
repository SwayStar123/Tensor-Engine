"""Source lineage: which entries of which init sources each tensor reads, feature coordinate by coordinate.

The sources are `provenance`'s (graph inputs and random matrices, named by their parameter):
`provenance.init_provenance` tracks each tensor's lineage alongside its parity, every op handing its inputs' lineage on
by its primitive's rule (`Primitive.lineage`). This module is the coordinate algebra.

A tensor reads a source through pieces of its feature coordinates, read in a `Frame` of the source's entries: an own
piece maps each entry of a box to one source entry, axis by axis (a regrouping, a slice, a concatenation; the same
entry along an axis it copies, `Piece.axes`: a broadcast, one weight applied along an axis of its input), or reads its
whole image along a gathered axis (a table row at a fixed index); a spread piece lets every entry of its box read any
entry of a box of the source (a contraction). Positions are not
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
    axes: tuple[int | None, ...] | None = None  # own: tensor axis per frame axis (None: gathered); the tensor axes it
                                                # names none of are copies (one entry read at all their coordinates);
                                                # None: frame axis k is tensor axis k


def whole(dims) -> tuple:
    return (WHOLE,) * len(dims)


def source(name: str, dims, via: frozenset | None = None, along: tuple | None = None) -> dict:
    """The lineage of a source's output: each entry reads itself. ``along``: the output axes the source's entries are
    laid out on (None: all), the others copies of them."""
    dims = tuple(dims)
    along = tuple(range(len(dims))) if along is None else tuple(along)
    frame = tuple(dims[k] for k in along)
    axes = None if along == tuple(range(len(dims))) else along
    return {name: frozenset({Piece(Frame(frame), whole(dims), whole(frame), True, via, axes=axes)})}


def merged(lineages) -> dict:
    out = {}
    for lineage in lineages:
        for name, pieces in lineage.items():
            out[name] = out.get(name, frozenset()) | pieces
    return out


def spread(lineage: dict, dims) -> dict:
    """Every entry of a tensor of ``dims`` reads all that the entries of ``lineage``'s tensor read."""
    return {name: frozenset(replace(p, region=whole(dims), own=False, coupled=p.coupled if p.coupled == "centred"
                                    else None, axes=None) for p in pieces) for name, pieces in lineage.items()}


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


def _axes(p: Piece) -> tuple[int | None, ...]:
    return tuple(range(len(p.image))) if p.axes is None else p.axes


def moved(lineage: dict, to: tuple[int | None, ...], rank: int) -> dict:
    """Each old feature axis ``a`` carried to new axis ``to[a]`` of a tensor of ``rank`` axes (a permutation, a
    broadcast over the new axes no old one reaches), or gathered (None: every entry may read any entry of its image
    along it, e.g. a table row read at a fixed index)."""
    targets = [t for t in to if t is not None]
    if len(set(targets)) != len(targets) or any(not 0 <= t < rank for t in targets):
        raise ValueError(f"lineage move requires distinct axes below {rank}: {to}")

    def move(p):
        region = [WHOLE] * rank
        for a, t in enumerate(to):
            if t is not None:
                region[t] = p.region[a]
        axes = tuple(None if a is None else to[a] for a in _axes(p)) if p.own else None
        return replace(p, region=tuple(region), axes=None if axes == tuple(range(rank)) else axes)
    return {name: frozenset(map(move, pieces)) for name, pieces in lineage.items()}


def permuted(lineage: dict, order: tuple[int, ...]) -> dict:
    """Permute feature axes: output axis q reads input axis ``order[q]``."""
    if sorted(order) != list(range(len(order))):
        raise ValueError(f"lineage permutation requires a bijection: {order}")
    inverse = {p: q for q, p in enumerate(order)}
    return moved(lineage, tuple(inverse[a] for a in range(len(order))), len(order))


def regrouped(lineage: dict, before, after) -> dict:
    """The feature dims ``before`` regrouped row-major into ``after``. An own piece covering the tensor and reading a
    contiguous block of its frame (partial on the leading axis only, the others laid out as ``before``) reads each
    entry at its own flat offset, so it is read alike in that block laid out as ``after``. A whole one with copy axes
    keeps them where the regrouping leaves them and the axes it reads after them alone (its frame's trailing axes
    regrouped alike) unless it gathers a frame axis; any other piece is spread."""
    kept = next((k for k, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    regrouping = tuple(range(kept, len(before)))

    def regroup(p):
        (i0, i1), (b0, b1) = p.image[0] if p.image else WHOLE, p.frame.block
        if (p.own and _axes(p) == tuple(range(len(before)))
                and p.region == whole(before) and p.image[1:] == whole(before[1:])
                and p.frame.dims[1:] == tuple(before[1:])):
            block = (b0 + i0 * (b1 - b0), b0 + i1 * (b1 - b0))
            return replace(p, frame=Frame(tuple(after), block), region=whole(after), image=whole(after), axes=None)
        if (p.own and p.axes is not None and None not in p.axes and regrouping
                and p.axes[-len(regrouping):] == regrouping
                and p.region == whole(before) and p.image == whole(p.frame.dims)):
            frame = p.frame.dims[:-len(regrouping)] + tuple(after[kept:])
            return replace(p, frame=Frame(frame, p.frame.block), region=whole(after), image=whole(frame),
                           axes=p.axes[:-len(regrouping)] + tuple(range(kept, len(after))))
        return replace(p, region=whole(after), own=False, axes=None)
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
        if p.own and axis in _axes(p):
            source_axis = _axes(p).index(axis)
            i0, i1 = image[source_axis]
            slope = (i1 - i0) / (r1 - r0)
            image[source_axis] = (i0 + (lo - r0) * slope, i0 + (hi - r0) * slope)
        region[axis] = ((lo - k0) / (k1 - k0), (hi - k0) / (k1 - k0))
    return replace(p, region=tuple(region), image=tuple(image))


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
    if not p.own and not q.own:
        return all(max(a0, b0) < min(a1, b1) for (a0, a1), (b0, b1) in zip(p.image, q.image))
    if not p.own:
        p, q = q, p
    return all(_axis_meets(p, q, axis, common) for axis in range(len(p.image)))


def repeated_along(lineage: dict, axis: int, extent: int | None) -> list[str]:
    """The sources a tensor reads one entry of at two coordinates that differ along feature ``axis`` (of ``extent``
    fixed entries; None: varying or unknown), correlating them: a spread piece (but one read through a norm,
    `normed`), a centred one or an own one copied along the axis spanning more than one of them, or two pieces whose
    regions meet off the axis reading overlapping entries (an own piece alone reads distinct entries along an axis it
    reads its frame along)."""
    def spans(p):
        r0, r1 = p.region[axis]
        return extent is None or (r1 - r0) * extent > 1

    def overlap(p, q):
        (a0, a1), (b0, b1) = p.frame.block, q.frame.block
        off_axis = all(max(c0, d0) < min(c1, d1) for k, ((c0, c1), (d0, d1)) in enumerate(zip(p.region, q.region))
                       if k != axis)
        return off_axis and max(a0, b0) < min(a1, b1) and (
            p.frame != q.frame or all(max(c0, d0) < min(c1, d1) for (c0, c1), (d0, d1) in zip(p.image, q.image)))
    return sorted(name for name, pieces in lineage.items()
                  if any((not p.own and p.coupled != "scaled" or p.own and axis not in _axes(p)
                          or p.coupled == "centred") and spans(p) for p in pieces)
                  or any(overlap(p, q) for p, q in combinations(pieces, 2)))


def _axis_meets(p: Piece, q: Piece, axis: int, common: list) -> bool:
    """Whether the pieces can read a common entry along one source axis within their common tensor region."""
    def line(piece):
        tensor_axis = _axes(piece)[axis]
        if tensor_axis is None:             # gathered: its whole image interval at every entry
            return None, None, None
        (r0, r1), (i0, i1) = piece.region[tensor_axis], piece.image[axis]
        slope = (i1 - i0) / (r1 - r0)
        return tensor_axis, slope, i0 - r0 * slope

    def span(piece):
        if not piece.own:
            return piece.image[axis]
        tensor_axis, slope, offset = line(piece)
        if tensor_axis is None:
            return piece.image[axis]
        lo, hi = common[tensor_axis]
        return lo * slope + offset, hi * slope + offset

    pa, slope, offset = line(p)
    if q.own and pa is not None:
        qa, q_slope, q_offset = line(q)
        if qa == pa:
            lo, hi = common[pa]
            if slope == q_slope:
                return offset == q_offset
            return lo <= (q_offset - offset) / (slope - q_slope) < hi
    (a0, a1), (b0, b1) = span(p), span(q)
    return max(a0, b0) < min(a1, b1)
