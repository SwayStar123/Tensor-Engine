"""Exact init affine lineage (every step: `identically_zero`). Its witnesses add refusals, and through `constancy`
leave a parameter no gradient reaches unstepped; they never admit a coefficient."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from . import coordinates, core, provenance
from .errors import DerivationError
from .checks import Fired
from .exponents import ONE, mono_max, nonnegative_ray, ray_label, witness
from .jets import Jet

if TYPE_CHECKING:
    from .exponents import Mono
    from .graph import Tensor


@dataclass(frozen=True)
class Term:
    source: Tensor | None              # None: scalar constant
    power: Mono = ONE
    coordinates: tuple = ()
    positions: tuple = ()              # the fixed position picks read from ``source``, in order (`_picked`)


def _picked(picks: tuple, pick: tuple) -> tuple:
    """``picks`` then ``pick`` (axis, index): a pick of an axis the last one kept (a tuple index) composes with it."""
    axis, index = pick
    if picks and picks[-1][0] == axis and isinstance(picks[-1][1], tuple):
        kept = picks[-1][1]
        return (*picks[:-1], (axis, kept[index] if isinstance(index, int) else tuple(kept[i] for i in index)))
    return (*picks, pick)


def terms(t: Tensor, zero, *, stop: Tensor | None = None, fixed: bool = False) -> dict[Term, Fraction]:
    """Scalar affine terms at init (``fixed``: at every step, a parameter's op a leaf); coordinate maps stay attached to
    nonconstant terms."""
    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: cannot rule out a refuted affine premise at {t.name}")
    return _Lineage(zero, stop, fixed=fixed).read(t)


def identically_zero(t: Tensor) -> Fired:
    """Whether ``t`` is a sum of fixed multiples of tensors whose coefficients cancel exactly (equal monomials,
    constants summing to 0): zero at every step and size, read through ops without a parameter only."""
    return not _Lineage(lambda u: False, None, fixed=True).read(t)


class _Lineage:
    def __init__(self, zero, stop, *, fixed=False):
        self.zero, self.stop, self.fixed = zero, stop, fixed     # fixed: a parameter's op is a leaf (it trains)
        self.memo = {}

    def read(self, t):
        if t not in self.memo:
            self.memo[t] = self.expand(t)
        return self.memo[t]

    def _picked_source(self, x) -> bool:
        """Whether ``x`` is a lineage source itself or a chain of position picks of one."""
        from .primitives import of
        while x.producer is not None and of(x.producer).position_pick(x.producer) is not None:
            x = x.producer.inputs[0]
        return list(self.read(x)) == [Term(x, coordinates=coordinates.source(x.name, x.dims))]

    def expand(self, t):
        from .entrywise_cones import scalar_cone_op
        from .primitives import of
        op = t.producer
        leaf = {Term(t, coordinates=coordinates.source(t.name, t.dims)): Fraction(1)}
        if self.zero(t):
            return {}
        if t is self.stop or op is None or self.fixed and op.param is not None:
            return leaf
        p = of(op)
        if op.stream_role is not None:
            return leaf
        if p.adds_param(op) and op.param is not None and not op.value_mapped and provenance.zero_at_init(op.param):
            return self.read(op.inputs[0])
        # the same entries of its source, at every step: read only straight off the source or another pick of it (an
        # op between may move positions, which a term's key does not record)
        if self.fixed and (pick := p.position_pick(op)) is not None and self._picked_source(op.inputs[0]):
            out = defaultdict(Fraction)
            for term, coef in self.read(op.inputs[0]).items():
                out[term if term.source is None else replace(term, positions=_picked(term.positions, pick))] += coef
            return {term: coef for term, coef in out.items() if coef}
        if multiplier := p.scalar_multiplier(op):
            slot, coef, power = multiplier
            if not coef:
                return {}
            return {replace(term, power=term.power + power): c * coef for term, c in self.read(op.inputs[slot]).items()}
        # A univariate affine program may have no Taylor instruction (e.g. a quotient).
        if len(op.inputs) == 1 and op.param is None and not op.has_factor:
            from .defn import regions
            from .defn.memo import term_for
            definition = term_for(p, op)
            if definition is not None:
                line, _ = regions.action(definition.out)
                if line is not None:
                    slope, bias = line
                    return self.combine(op.inputs, bias, (slope,))
        if scalar_cone_op(op) and p.affine(op) and p.scalar_function(op) == () and not op.has_factor:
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
        return self.combine(op.inputs, origin.value[0], (slot.value[1] for slot in slots))

    def combine(self, inputs, bias, slopes):
        out = defaultdict(Fraction, {Term(None): bias})
        for x, slope in zip(inputs, slopes, strict=True):
            if slope:
                for source, coef in self.read(x).items():
                    out[source] += slope * coef
        return {source: coef for source, coef in out.items() if coef}


def upper_bound(parts, forward):
    """Triangle-inequality RMS upper bound on the represented terms."""
    return mono_max(term.power + (ONE if term.source is None else forward[term.source.name]) for term in parts)


def smaller_ray(parts, forward, lower) -> str | None:
    """An exact ray where the remainder's upper envelope vanishes relative to an attained term."""
    upper = upper_bound(parts, forward)
    ray = None if upper is None else witness(ONE, upper - lower)
    return None if ray is None else ray_label(ray)


def polynomial_dominance(coefficients, lower, upper, *, centred):
    """{} if a nonvanishing copy dominates globally, else one exact witness or None if unproved.

    On a ray, collect powers again after projection: distinct monomials can coincide and cancel there.
    Centred remainder terms may tie the copy; otherwise they must be strictly smaller.
    """
    assert coefficients
    leading = mono_max(coefficients) + lower
    same_sign = all(c > 0 for c in coefficients.values()) or all(c < 0 for c in coefficients.values())
    if same_sign and (upper is None or centred and any(upper.le(power + lower) for power in coefficients)):
        return {}
    axes = sorted(leading.axes | (upper.axes if upper is not None else set())
                  | set().union(*(m.axes for m in coefficients)))
    rays = [{axis: Fraction(1)} for axis in axes] + [dict.fromkeys(axes, Fraction(1))]
    for power in coefficients:
        competitors = [m + lower for m in coefficients if m != power]
        if upper is not None:
            competitors.append(upper)
        if competitors and (ray := witness(power + lower, mono_max(competitors))):
            rays.append(ray)
        elif centred and upper is not None and (ray := nonnegative_ray(power + lower - upper, axes)):
            rays.append(ray)
    for ray in rays:
        if not ray:
            continue
        lead = defaultdict(Fraction)
        for power, coefficient in coefficients.items():
            lead[power.at(ray)] += coefficient
        order = max((k for k, c in lead.items() if c), default=None)
        if order is not None and (upper is None or order + lower.at(ray) > upper.at(ray)
                                  or centred and order + lower.at(ray) == upper.at(ray)):
            return ray
    return None
