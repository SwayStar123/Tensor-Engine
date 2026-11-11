"""Certificates that the co-leading attained gradient contributions summed at a tensor do not cancel: a proof at that
sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there (`solve._summed_rest`).
Each kind cites the claim proving it."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives
from .claims import NONCANCEL_DISJOINT_SUPPORT
from .claims.core import Claim
from .graph import Op


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: Claim


# a contribution's consumer: (op, input index)
Read = tuple[Op, int]


def certificate(reads: list[Read | None]) -> Certificate | None:
    """The first kind certifying that contributions sent by ``reads`` (None: no single consumer's, e.g. a seed) do not
    cancel."""
    if len(reads) < 2 or None in reads:
        return None
    return _disjoint_support(reads)


def _disjoint_support(reads: list[Read]) -> Certificate | None:
    """Every read's region (`Primitive.read_region`) is a nonempty fraction (lo < hi) and every two are disjoint at
    every size. A region empty at a small size (round(lo n) = round(hi n)) has a zero contribution there, which the
    claim covers (each other contribution is still at most the sum)."""
    regions = [primitives.of(op).read_region(op, i) for op, i in reads]
    if None in regions or any(not 0 <= lo < hi <= 1 for region in regions for lo, hi in region.values()):
        return None
    if not all(_apart(a, b) for a, b in combinations(regions, 2)):
        return None
    return Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)


def _apart(a: dict, b: dict) -> bool:
    """Whether two regions are disjoint at every extent: on some axis both bound, one fraction ends where the other
    starts or before. `Reshape.run` rounds these same exact bounds (`round`, half to even, monotone), so
    [round(lo n), round(hi n)) stay disjoint."""
    return any(a[k][1] <= b[k][0] or b[k][1] <= a[k][0] for k in a.keys() & b.keys())
