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
from .exponents import mono_max
from .graph import Op
from .primitives.base import random_draw


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: Claim


# a contribution's consumer: (op, input index)
Read = tuple[Op, int]


def certificate(reads: list[Read | None], sizes: list, scales: dict, assumptions: Assumptions) -> Certificate | None:
    """The first kind certifying that contributions of derived ``sizes`` sent by ``reads`` (None: no single consumer's,
    e.g. a seed) do not cancel."""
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
    """At init, each qualifying read (`_fresh_transpose`) adds a fresh a*_r xi_r no other contribution reads (NETSOR⊤'s
    master theorem, claims.NETSOR_TRANSPOSE_MASTER_THEOREM); the lemma once per read, F the rest of the sum, floors it
    at every a*_r^2, so at their top on every ray: certified where that top is at least every co-leading size.
    `random backward independence` stays stated at each use."""
    if assumptions.gradient_scale != GradientScale.INIT:
        return None
    fresh = [size for (op, i), size in zip(reads, sizes) if _fresh_transpose(op, i, scales, assumptions)]
    if fresh and all(other.le(mono_max(fresh)) for other in sizes):
        return Certificate("innovation", NONCANCEL_INNOVATION)
    return None


def _fresh_transpose(op: Op, i: int, scales: dict, assumptions: Assumptions) -> bool:
    """A transposed use (`Primitive.matrix_input`) of a random draw W growing on both sides (with a fixed fan-out W^T g
    is a finite sum of columns weighted by a W-dependent g), untied (so used once, and distinct reads' matrices are
    distinct), read under `random backward independence`."""
    p = op.param
    return (p is not None and not p.tied and primitives.of(op).matrix_input(op, i) and provenance.kind_of(p) == "nn"
            and random_draw(op)
            and RANDOM_BACKWARD_INDEPENDENCE in provenance.backward_reads(op, assumptions, scales)[i])
