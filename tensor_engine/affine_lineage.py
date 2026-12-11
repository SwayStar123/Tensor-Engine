"""Exact init affine lineage. These witnesses can only add refusals, never admit a coefficient."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from . import coordinates, provenance
from .exponents import ONE, mono_max, ray_label, witness
from .jets import Jet

if TYPE_CHECKING:
    from .exponents import Mono
    from .graph import Tensor


@dataclass(frozen=True)
class Term:
    source: Tensor | None              # None: scalar constant
    power: Mono = ONE
    coordinates: tuple = ()


def terms(t: Tensor, zero, *, stop: Tensor | None = None) -> dict[Term, Fraction]:
    """Scalar affine terms at init; coordinate maps stay attached to nonconstant terms."""
    return _Lineage(zero, stop).read(t)


class _Lineage:
    def __init__(self, zero, stop):
        self.zero, self.stop = zero, stop
        self.memo = {}

    def read(self, t):
        if t not in self.memo:
            self.memo[t] = self.expand(t)
        return self.memo[t]

    def expand(self, t):
        from .entrywise_cones import scalar_cone_op
        from .primitives import of
        op = t.producer
        leaf = {Term(t, coordinates=coordinates.source(t.name, t.dims)): Fraction(1)}
        if self.zero(t):
            return {}
        if t is self.stop or op is None:
            return leaf
        p = of(op)
        if p.stream_role is not None:
            return leaf
        if p.adds_param and op.param is not None and not op.value_mapped and provenance.zero_at_init(op.param):
            return self.read(op.inputs[0])
        if multiplier := p.scalar_multiplier(op):
            coef, power = multiplier
            return {replace(term, power=term.power + power): c * coef for term, c in self.read(op.inputs[0]).items()}
        if scalar_cone_op(op) and p.affine and p.scalar_function(op) == () and not op.has_factor:
            affine = self.affine(op, p)
            return leaf if affine is None else affine
        if p.value_preserving_inputs(op) == (0,) and "forward" in p.exact_quantities(op):
            x = op.inputs[0]
            if p.held_coordinates(op, coordinates.source(x.name, x.dims)) is None:
                return leaf
            out = defaultdict(Fraction)
            for term, coef in self.read(x).items():
                mapped = () if term.source is None else p.held_coordinates(op, term.coordinates)
                if mapped is None:
                    return leaf
                out[replace(term, coordinates=mapped)] += coef
            return {term: coef for term, coef in out.items() if coef}
        return leaf

    def affine(self, op, primitive):
        if any(isinstance(value, float) and not math.isfinite(value) for value in op.attrs.values()):
            return None                    # the exact real jet cannot represent a nonfinite scalar
        zeros = [Jet.constant(0) for _ in op.inputs]
        origin = primitive.jet(op, zeros)
        slots = [primitive.jet(op, zeros[:i] + [Jet.source()] + zeros[i + 1:]) for i in range(len(zeros))]
        if origin is None or any(slot is None for slot in slots):
            return None
        out = defaultdict(Fraction, {Term(None): origin.value[0]})
        for x, slot in zip(op.inputs, slots):
            if slot.value[1]:
                for source, coef in self.read(x).items():
                    out[source] += slot.value[1] * coef
        return {source: coef for source, coef in out.items() if coef}


def smaller_ray(parts, forward, lower) -> str | None:
    """An exact ray where the remainder's upper envelope vanishes relative to an attained term."""
    upper = mono_max(term.power + (ONE if term.source is None else forward[term.source.name]) for term in parts)
    ray = None if upper is None else witness(ONE, upper - lower)
    return None if ray is None else ray_label(ray)
