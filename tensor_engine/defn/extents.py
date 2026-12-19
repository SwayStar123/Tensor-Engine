"""Concrete shape equations of index instructions."""
import math
from fractions import Fraction

from ..graph import Dim
from ..param_geometry import slice_bounds
from . import term
from .memo import fact


def check_repeat(where: str, source: Dim, out: Dim, have: int | None, want: int | None) -> None:
    if not source.size.le(out.size):
        raise ValueError(f"{where}: {out} ({out.size}) grows slower than its source {source} ({source.size})")
    if None not in (have, want) and want % have:
        raise ValueError(f"{where}: {out} ({want}) is not a multiple of its source {source}'s size ({have})")


def crop_bounds(op, part, stored_size, expected_size):
    owner = f"{op.kind} {op.output.name}: parameter {op.param.name!r} "
    lo, hi = slice_bounds(part, stored_size, owner)
    if hi - lo != expected_size:
        raise ValueError(f"{owner}slice {part[0]}:{part[1]} has size {hi - lo}, expected {expected_size}")
    return lo, hi


def grid(dim, cut):
    """Fixed axes use their executed size. A proportional cut scales whole grid cells."""
    if dim.extent is not None:
        return dim.extent, False
    return math.lcm(*(Fraction(v).denominator for v in cut)), True


def crop_grid(dim, cut, extent):
    """The shape check and a direct kernel call must enforce the same proportional grid."""
    unit, scaled = grid(dim, cut)
    if scaled and extent % unit:
        raise ValueError(f"proportional crop of {dim} needs a multiple of {unit}")


def half_pair(ix):
    return isinstance(ix, term.Mod) and ix.out == ix.axis and ix.shift == ("floordiv", ix.axis, 2)


@fact
def instructions(defn):
    if defn is None:
        return ()
    return (*defn.domain, *(t.ix for t in term.walk(defn.out) if isinstance(t, term.Move)))


def sums(defn, size):
    for ix in instructions(defn):
        if isinstance(ix, term.Cat) and ix.out.dim is not None and ix.axes and all(a.dim for a in ix.axes):
            yield ix.out.dim, sum(size(a.dim) for a in ix.axes)


def validate(op, defn, size):
    if defn is None:
        return
    from .reads import interval
    where = f"{op.kind} {op.output.name}"
    for d, total in sums(defn, size):
        if size(d) != total:
            raise ValueError(f"{where}: output feature extent {size(d)} does not equal the sum of input extents {total}")
    for ix in instructions(defn):
        if isinstance(ix, term.Aff) and (cut := interval(ix)) is not None:
            crop_grid(ix.axis.dim, cut, size(ix.axis.dim))
        if half_pair(ix):
            n = size(ix.axis.dim)
            if n % 2:
                raise ValueError(f"{op.kind} {op.output.name!r}: rotary feature dimension must be even, got {n}")
        match ix:
            case term.Bc(extent=("floordiv", Dim() as out, term.Label(dim=Dim() as src))):
                check_repeat(where, src, out, size(src), size(out))
            case term.Aff(axis=a, window=b, lo=("round", l, lo), hi=("round", r, hi)) if a == l == r:
                crop_bounds(op, (-lo, 1 + hi), size(a.dim), size(b.dim))
    for node in term.walk(defn.out):
        match node:
            case term.Pred(pred=("=", term.Label(dim=Dim() as d), ("table", rows, _, _))):
                # A selector of -1 matches no coordinate: the implicit zero row.
                if any(not -1 <= i < size(d) for row in rows for i in row):
                    raise ValueError(f"{where}: its index table reads beyond the {d} rows")
