"""Certificates that the co-leading attained gradient contributions summed at a tensor do not cancel: a proof at that
sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there (`solve._summed_rest`).
Each kind cites the claim proving it; `_innovation` states the conditions of its use."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives, provenance
from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, Assumptions, GradientScale
from .claims import NONCANCEL_DISJOINT_SUPPORT, NONCANCEL_INNOVATION
from .claims.core import Claim
from .graph import Op
from .primitives.base import random_draw


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: Claim


# a contribution's consumer: (op, input index)
Read = tuple[Op, int]


def certificate(reads: list[Read | None], sizes: list, scales: dict, assumptions: Assumptions) -> Certificate | None:
    """The first kind certifying that the contributions sent by ``reads`` (None: no single consumer's, e.g. a seed), of
    derived ``sizes``, do not cancel, at the derivation's parameter ``scales`` and ``assumptions``."""
    if len(reads) < 2 or None in reads:
        return None
    return _disjoint_support(reads) or _innovation(reads, sizes, scales, assumptions)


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
    starts or before (rounding is monotone, so [round(lo n), round(hi n)) stay disjoint)."""
    return any(a[k][1] <= b[k][0] or b[k][1] <= a[k][0] for k in a.keys() & b.keys())


def _innovation(reads: list[Read], sizes: list, scales: dict, assumptions: Assumptions) -> Certificate | None:
    """At init, some read is a transposed use (`Primitive.transposed_input`: W^T g, W growing on both sides) of a
    random draw (`random_draw`), used once in the unrolled program (not tied, not depth-tied): by NETSOR⊤'s master
    theorem (claims.NETSOR_TRANSPOSE_MASTER_THEOREM) it adds a fresh a* xi that no sibling reads, so the sum's second
    moment is at least a*², that contribution's CLT size: a floor of the sum only where that size is at least every
    sibling's on every ray (one below the peak on some ray floors nothing there). Its class premises are `random backward independence` at
    that use (read only where W has a random part), which stays stated: only `attained part not cancelled` is
    discharged."""
    if assumptions.gradient_scale != GradientScale.INIT:
        return None
    for (op, i), size in zip(reads, sizes):
        p = op.param
        if (p is not None and all(other.le(size) for other in sizes) and not p.tied and primitives.of(op).transposed_input(op, i) and random_draw(op)
                and RANDOM_BACKWARD_INDEPENDENCE in provenance.backward_reads(op, assumptions, scales)[i]):
            return Certificate("innovation", NONCANCEL_INNOVATION)
    return None
