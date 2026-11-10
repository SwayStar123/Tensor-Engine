"""Certificates that the co-leading attained gradient contributions summed at a tensor do not cancel: a proof at that
sum from graph structure alone, read in place of `assumptions.attained_part_uncancelled` there (`solve._summed_rest`);
and that a plain sum's correlated operands do not cancel at init (`forward_innovation`), read in place of
`provenance.NONCANCELLING` there. Each kind cites the claim proving it; `_innovation` states the conditions of its use."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from . import primitives, provenance
from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, Assumptions, GradientScale
from .claims import NONCANCEL_DISJOINT_SUPPORT, NONCANCEL_INNOVATION
from .claims.core import Claim
from .graph import Op, total_size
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
    """At init, some read is a transposed use (`Primitive.matrix_input`: W^T g) of a W growing on both sides in width
    (with a fixed fan-out W^T g is a finite sum of W's columns weighted by g, which depends on W through the forward), a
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
        if (p is not None and all(other.le(size) for other in sizes) and not p.tied and primitives.of(op).matrix_input(op, i)
                and provenance.kind_of(p) == "nn" and random_draw(op)
                and RANDOM_BACKWARD_INDEPENDENCE in provenance.backward_reads(op, assumptions, scales)[i]):
            return Certificate("innovation", NONCANCEL_INNOVATION)
    return None


def forward_innovation(op: Op, pair: tuple[int, int], facts, axes: set[str]) -> Certificate | None:
    """At init, ``op`` is a plain sum (`Primitive.plain_sum`) and one operand of ``pair`` is W z (`Primitive.matrix_input`)
    for a random draw (`random_draw`) not tied, its row count n_out growing along every scaling axis of the graph
    (``axes``, `Graph.scaling_axes`: every axis the sum's law can move along), which z, the other operand s and every
    other input are independent of (`measurable` atoms, ``facts``). Given everything but W, W z's rows are iid centred
    Gaussians N(0, k^2 G) (G: z's Gram over positions), so per row the innovation lemma (claims.NONCANCEL_INNOVATION,
    F the sibling's entry, which reads no xi) gives E[|s + W z|^2 | rest] = |s|^2 + E[|W z|^2 | rest] exactly, and the
    deviation from it over the n_out iid rows has conditional sd at most (sqrt(2) + 1) n_out^-1/2 of that (Chebyshev),
    which vanishes on every ray: realised, not only in mean. A fixed-size random factor of s or z is conditioned on,
    never shared with W's rows. Init only: NONCANCELLING is read at init alone (`provenance.correlated_operands`)."""
    if not primitives.of(op).plain_sum or not axes:
        return None
    for k in pair:
        producer = op.inputs[k].producer
        if producer is None or producer.param is None or producer.param.tied or not random_draw(producer):
            continue
        rows = {s[1] for group in primitives.of(producer).axis_links(producer) if any(s[0] == "param" for s in group)
                for s in group if s[0] == "out"}
        n_out = total_size(tuple(producer.output.dims[j] for j in rows))
        if not (primitives.of(producer).matrix_input(producer, 0) and all(n_out.get(a) > 0 for a in axes)):
            continue
        w = producer.param.name
        if all(facts.independent(t, w) for t in (producer.inputs[0], *(t for i, t in enumerate(op.inputs) if i != k))):
            return Certificate("forward innovation", NONCANCEL_INNOVATION)
    return None
