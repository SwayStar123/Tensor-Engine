"""Certificates that the co-leading attained gradient contributions summed at a tensor do not cancel: a proof at that
sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there (`solve._summed_rest`).
Each kind cites the claim proving it.

The innovation kind reduces to NETSOR⊤'s master theorem (claims.NETSOR_TRANSPOSE_MASTER_THEOREM): at init a transposed
use of a Gaussian W used once forward adds a fresh a* ξ that no other summed contribution reads, so the sum's second
moment is at least a*², that contribution's CLT size. Its class premises are what `random backward independence` states
at that use, which stays stated: only `attained part not cancelled` is discharged there."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives, provenance
from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, Assumptions, GradientScale
from .claims import NONCANCEL_DISJOINT_SUPPORT, NONCANCEL_INNOVATION
from .claims.core import Claim
from .graph import Op
from .primitives.base import unknown_value


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: Claim


# a contribution's consumer: (op, input index)
Read = tuple[Op, int]


def certificate(reads: list[Read | None], scales: dict, assumptions: Assumptions) -> Certificate | None:
    """The first kind certifying that the contributions sent by ``reads`` (None: no single consumer's, e.g. a seed) do
    not cancel, at the derivation's parameter ``scales`` and ``assumptions``."""
    if len(reads) < 2 or None in reads:
        return None
    return _disjoint_support(reads) or _innovation(reads, scales, assumptions)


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


def _innovation(reads: list[Read], scales: dict, assumptions: Assumptions) -> Certificate | None:
    """At init, some read is a transposed use (`Primitive.transposed_input`) of a parameter drawn at random (Gaussian:
    the law the derivation's claims are proved for; another codegen law states its own cover, `init_law.stated`), not
    zero, used once in the unrolled program (not tied, not depth-tied), whose backward reading there rests on
    `random backward independence`."""
    if assumptions.gradient_scale != GradientScale.INIT:
        return None
    for op, i in reads:
        p = op.param
        if (p is not None and primitives.of(op).transposed_input(op, i) and not p.tied
                and unknown_value(op) == "random draw" and scales[p.name].sigma is not None
                and RANDOM_BACKWARD_INDEPENDENCE in provenance.backward_reads(op, assumptions, scales)[i]):
            return Certificate("innovation", NONCANCEL_INNOVATION)
    return None
