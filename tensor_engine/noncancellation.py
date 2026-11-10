"""Certificates that the co-leading attained gradient contributions summed at a tensor (or a parameter's uses) do not
cancel: a proof at that sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there
(`solve._summed_rest`). Each kind cites the claim proving it.

The innovation kind reduces to NETSOR⊤'s master theorem (claims.NETSOR_TRANSPOSE_MASTER_THEOREM): at init a transposed
use of a Gaussian W used once forward adds a fresh a* ξ that no other summed contribution reads, so the sum's second
moment is at least a*², that contribution's CLT size. Its class premises are what `random backward independence` states
at that use, which stays stated: only `attained part not cancelled` is discharged there."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives, provenance
from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, Assumptions, GradientScale
from .graph import Op
from .primitives.base import unknown_value

# Lean claim of the support kind: contributions supported on pairwise disjoint coordinates have
# ||sum||^2 = sum ||each||^2 >= max ||each||^2, at every size and gradient scale, under every law
NONCANCEL_DISJOINT_SUPPORT = "NONCANCEL_DISJOINT_SUPPORT"
# Lean claim of the innovation kind: E[(a ξ + F)^2] = a^2 + E F^2 >= a^2 for a standard ξ independent of F
NONCANCEL_INNOVATION = "NONCANCEL_INNOVATION"


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: str


# a contribution's consumer: (op, input index), or (op, None) for an op's use of its parameter
Read = tuple[Op, int | None]


def certificate(reads: list[Read | None], scales: dict, assumptions: Assumptions) -> Certificate | None:
    """The first kind certifying that the contributions sent by ``reads`` (None: a seed, no consumer) do not cancel,
    at the derivation's parameter ``scales`` and ``assumptions``."""
    if len(reads) < 2 or None in reads:
        return None
    return _disjoint_support(reads) or _innovation(reads, scales, assumptions)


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


def _innovation(reads: list[Read], scales: dict, assumptions: Assumptions) -> Certificate | None:
    """At init, some read is a transposed use (`Primitive.transposed_input`) of a parameter drawn at random (Gaussian:
    the law the derivation's claims are proved for; another codegen law states its own cover, `init_law.stated`), not
    zero, used once in the unrolled program (not tied, not depth-tied), whose backward reading there rests on
    `random backward independence`."""
    if assumptions.gradient_scale != GradientScale.INIT:
        return None
    for op, i in reads:
        p = op.param
        if (i is not None and p is not None and primitives.of(op).transposed_input(op, i) and not p.tied
                and unknown_value(op) == "random draw" and scales[p.name].sigma is not None
                and RANDOM_BACKWARD_INDEPENDENCE in provenance.backward_reads(op, assumptions, scales)[i]):
            return Certificate("innovation", NONCANCEL_INNOVATION)
    return None
