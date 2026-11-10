"""Certificates that the co-leading attained gradient contributions summed at a tensor do not cancel: a proof at that
sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there (`solve._summed_rest`).
Each kind cites the claim proving it; `_innovation` states the conditions of its use. The innovation floors the sum at
its cotangent's attained size, so that size must be proved, not read: it holds only where the loss's seed reaches the
read through maps exact without premises (`_exact_path`); a fresh matrix alone proves no nonzero innovation."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives, provenance, roles, rules
from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, Assumptions, GradientScale
from .claims import NONCANCEL_DISJOINT_SUPPORT, NONCANCEL_INNOVATION
from .claims.attainment import input_names, role_prefix
from .claims.core import Claim, claims_used
from .claims.positivity import ATTAINS, attains
from .exponents import ONE, mono_max
from .graph import Graph, Op, Tensor
from .primitives.base import random_draw


@dataclass(frozen=True)
class Certificate:
    kind: str
    claim: Claim


# a contribution's consumer: (op, input index)
Read = tuple[Op, int]


def certificate(graph: Graph, reads: list[Read | None], sizes: list, scales: dict,
                assumptions: Assumptions) -> Certificate | None:
    """The first kind certifying that contributions of derived ``sizes`` sent by ``reads`` (None: no single consumer's,
    e.g. a seed) do not cancel."""
    if len(reads) < 2 or None in reads:
        return None
    return _disjoint_support(reads) or _innovation(graph, reads, sizes, scales, assumptions)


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


def _innovation(graph: Graph, reads: list[Read], sizes: list, scales: dict,
                assumptions: Assumptions) -> Certificate | None:
    """At init, each qualifying read (`_fresh_transpose`, its cotangent's size proved: `_exact_path`) adds a fresh
    a*_r xi_r no other contribution reads (NETSOR⊤'s master theorem, claims.NETSOR_TRANSPOSE_MASTER_THEOREM); the
    lemma once per read, F the rest of the sum, floors it at every a*_r^2, so at their top on every ray: certified where
    that top is at least every co-leading size. `random backward independence` stays stated at each use."""
    if assumptions.gradient_scale != GradientScale.INIT:
        return None
    fresh = [size for (op, i), size in zip(reads, sizes)
             if _fresh_transpose(op, i, scales, assumptions) and _exact_path(graph, op.output, scales, assumptions)]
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


def _exact_path(graph: Graph, t: Tensor, scales: dict, assumptions: Assumptions) -> bool:
    """Whether t's gradient is a loss seed carried by single uses whose backward is exact without premises
    (`_exact_backward`): its attained size is then a proved lower bound. A tensor read twice sums contributions (that
    may cancel); a stream op or a repeated block's op sums them over depth."""
    uses = [(op, i) for op in graph.ops for i, x in enumerate(op.inputs) if x is t]
    if any(x is t for x in graph.loss_inputs):
        return not uses
    if len(uses) != 1:
        return False
    op, i = uses[0]
    return (primitives.of(op).stream_role is None and not any(op in block.ops for block in roles.blocks(graph).values())
            and _exact_backward(op, i, scales, assumptions) and _exact_path(graph, op.output, scales, assumptions))


def _exact_backward(op: Op, i: int, scales: dict, assumptions: Assumptions) -> bool:
    """Op's backward to input i reads no regime and only claims whose positivity entries there
    (`positivity.ATTAINS`) are all exact without a condition: a lower bound for every cotangent, so none resting on a
    premise about the cotangent's law (e.g. a norm's uncorrelated coordinates, which a reduction's broadcast breaks)."""
    if provenance.backward_reads(op, assumptions, scales)[i] != ():
        return False
    p = scales[op.param.name] if op.param is not None else None
    with claims_used() as used:
        rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, assumptions)
    if not all(isinstance(c, Claim) for c in used):          # an upper reading
        return False
    sources, role = {c.name for c in used} | {"passthrough"}, f"{role_prefix(op)}in{input_names(op)[i]}:"
    found = [attains(*key) for key in ATTAINS
             if key[:2] == (op.kind, "backward") and key[2] in sources and key[4].startswith(role)]
    return bool(found) and all(how == ("exact", "") for how in found)
