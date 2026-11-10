"""Certificates that the co-leading attained gradient contributions summed at a tensor (or a parameter's uses) do not
cancel: a proof at that sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there
(`solve._summed_rest`). Each kind cites the claim proving it."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives
from .graph import Op

# Lean claim of the support kind: contributions supported on pairwise disjoint coordinates have
# ||sum||^2 = sum ||each||^2 >= max ||each||^2, at every size and gradient scale, under every law
NONCANCEL_DISJOINT_SUPPORT = "NONCANCEL_DISJOINT_SUPPORT"


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: str


# a contribution's consumer: (op, input index), or (op, None) for an op's use of its parameter
Read = tuple[Op, int | None]


def certificate(reads: list[Read | None]) -> Certificate | None:
    """The first kind certifying that the contributions sent by ``reads`` (None: a seed, no consumer) do not cancel."""
    if len(reads) < 2 or None in reads:
        return None
    return _disjoint_support(reads)


def _disjoint_support(reads: list[Read]) -> Certificate | None:
    """Every two reads' regions (`Primitive.read_region`) are disjoint at every size. A parameter use reads its whole
    parameter."""
    regions = [None if i is None else primitives.of(op).read_region(op, i) for op, i in reads]
    if None in regions or not all(_apart(a, b) for a, b in combinations(regions, 2)):
        return None
    return Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)


def _apart(a: dict, b: dict) -> bool:
    """Whether two regions are disjoint at every extent: on some axis both bound, one fraction ends where the other
    starts or before (rounding is monotone, so [round(lo n), round(hi n)) stay disjoint)."""
    return any(a[k][1] <= b[k][0] or b[k][1] <= a[k][0] for k in a.keys() & b.keys())
