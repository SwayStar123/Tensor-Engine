"""Source lineage: which entries of which sources each tensor reads at init, to reject correlated operands.

A source is a graph input or a use of a randomly initialised matrix. Given its input, a random matrix's output is
independent of everything not read through that matrix (claims.MUL_FORWARD's conditional independence), so each use
starts a source named by its parameter (tied uses share it); two uses are one source only when their inputs read a
common source (their Gram entry E[x y] can be nonzero), else independent in the width limit. A zero-initialised matrix
reads nothing at init; a frozen or pretrained one counts by its random init. Every other op hands its inputs' lineage
on by its primitive's rule (`Primitive.lineage`).

A tensor reads a source through pieces of its feature coordinates, read in a `Frame` of the source's entries: an own
piece maps each entry of a box to one source entry, axis by axis (a regrouping, a slice, a concatenation); a spread
piece lets every entry of its box read any entry of a box of the source (a contraction, a broadcast). Positions are not
tracked: entries of one source at different positions are never taken as independent.

`correlated_operands` rejects an op whose rules read two inputs as independent (`Primitive.independent_inputs`) when
some output coordinate reads one source entry through both. Operands that read one source only at distinct coordinates,
or distinct graph inputs, rest on `DISTINCT_COORDINATES`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product

from .assumptions import Stated

WHOLE = (Fraction(0), Fraction(1))      # an interval [start, stop) of an axis, in fractions of its extent

DISTINCT_COORDINATES = Stated(
    "independent distinct coordinates",
    "operands an op reads as independent read one source only at distinct coordinates (other rows of one random "
    "matrix, e.g. a packed projection's slices; other coordinates of one tensor, e.g. table-written rotary "
    "embeddings), one random matrix's rows applied to inputs that read no common source, or distinct graph inputs, "
    "and are taken as independent: exact for distinct rows of a random matrix given its input, in the width limit for "
    "inputs without a common source (their Gram entry vanishes), and the iid-coordinate and independent-input reading "
    "of the data otherwise; a normalisation statistic shared by the coordinates (an RMS over a head) is taken not to "
    "couple them")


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
    via: frozenset          # a random matrix's: the sources its input reads


def whole(dims) -> tuple:
    return (WHOLE,) * len(dims)


def source(name: str, dims, via: frozenset = frozenset()) -> dict:
    """The lineage of a source's output: each entry reads itself."""
    return {name: frozenset({Piece(Frame(tuple(dims)), whole(dims), whole(dims), True, via)})}


def merged(lineages) -> dict:
    out = {}
    for lineage in lineages:
        for name, pieces in lineage.items():
            out[name] = out.get(name, frozenset()) | pieces
    return out


def spread(lineage: dict, dims) -> dict:
    """Every entry of a tensor of ``dims`` reads all that the entries of ``lineage``'s tensor read."""
    return {name: frozenset(replace(p, region=whole(dims), own=False) for p in pieces)
            for name, pieces in lineage.items()}


def regrouped(lineage: dict, before, after) -> dict:
    """The feature dims ``before`` regrouped row-major into ``after``. An own piece covering the tensor and reading a
    contiguous block of its frame (partial on the leading axis only, the others laid out as ``before``) reads each
    entry at its own flat offset, so it is read alike in that block laid out as ``after``; any other piece is spread."""
    def regroup(p):
        (i0, i1), (b0, b1) = p.image[0] if p.image else WHOLE, p.frame.block
        if (p.own and p.region == whole(before) and p.image[1:] == whole(before[1:])
                and p.frame.dims[1:] == tuple(before[1:])):
            block = (b0 + i0 * (b1 - b0), b0 + i1 * (b1 - b0))
            return replace(p, frame=Frame(tuple(after), block), region=whole(after), image=whole(after))
        return replace(p, region=whole(after), own=False)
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
        if p.own:
            i0, i1 = image[axis]
            slope = (i1 - i0) / (r1 - r0)
            image[axis] = (i0 + (lo - r0) * slope, i0 + (hi - r0) * slope)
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
    if (any(lo >= hi for lo, hi in common) or (p.via != q.via and p.via.isdisjoint(q.via))
            or max(a0, b0) >= min(a1, b1)):
        return False
    if p.frame != q.frame:
        return True
    if not p.own and not q.own:
        return all(max(a0, b0) < min(a1, b1) for (a0, a1), (b0, b1) in zip(p.image, q.image))
    if not p.own:
        p, q = q, p
    return all(_axis_meets(p, q, axis, lo, hi) for axis, (lo, hi) in enumerate(common))


def _axis_meets(p: Piece, q: Piece, axis: int, lo, hi) -> bool:
    """Along one axis, on [lo, hi) of the region: own ``p`` reads an entry ``q`` reads (q own: the same entry)."""
    def line(piece):
        (r0, r1), (i0, i1) = piece.region[axis], piece.image[axis]
        slope = (i1 - i0) / (r1 - r0)
        return slope, i0 - r0 * slope
    slope, offset = line(p)
    if not q.own:
        j0, j1 = q.image[axis]
        return max(lo, (j0 - offset) / slope) < min(hi, (j1 - offset) / slope)
    other, other_offset = line(q)
    if slope == other:
        return offset == other_offset
    return lo <= (other_offset - offset) / (slope - other) < hi


def correlated_operands(graph) -> tuple[list[str], tuple[Stated, ...]]:
    """The ops reading two inputs as independent that read one source entry at the same output coordinate (a message
    each), and the assumptions the other such pairs rest on."""
    from .primitives import of
    inputs = {t.name for t in graph.tensors.values() if t.producer is None}
    lineages = {name: source(name, graph.tensors[name].dims) for name in inputs}
    found, stated = [], ()
    for op in graph.ops:
        primitive, ins = of(op), [lineages[t.name] for t in op.inputs]
        for i, j in primitive.independent_inputs(op):
            a, b = op.inputs[i], op.inputs[j]
            la, lb = (ins[i], ins[j]) if a.dims == b.dims else (spread(ins[i], ()), spread(ins[j], ()))
            common = sorted(la.keys() & lb.keys())
            met = [name for name in common if any(meet(p, q) for p, q in product(la[name], lb[name]))]
            if met:
                found.append(f"{op.output.name}: {op.kind} reads {a.name} and {b.name} as independent at init, but both "
                             f"read {', '.join(map(repr, met))} at the same coordinates (correlated operands have no "
                             "rule)")
            elif common or (inputs & la.keys() and inputs & lb.keys()):
                stated = (DISTINCT_COORDINATES,)
        lineages[op.output.name] = primitive.lineage(op, ins)
    return found, stated
