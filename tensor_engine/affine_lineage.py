"""Translate declared init maps to the verified core's lineage language. `energy`'s soundness takes the positive
declared base and the orth / white flags as the Python boundary. `identically_zero` reads every step, in Python."""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction

from . import coordinates, core, measurable, provenance
from .checks import Fired
from .exponents import ONE
from .jets import Jet


def _half_line(op, primitive):
    """A positively homogeneous activation of input 0, read from the op's term, in the half-line calculus."""
    from .activations import ACTIVATIONS
    from .defn.term import Co, Input
    defn = primitive.defn(op)
    out = defn and defn.out
    if not (isinstance(out, Co) and out.fn in ACTIVATIONS and len(out.args) == 1 and isinstance(out.args[0], Input)
            and out.args[0].index == 0):
        return None
    fn = ACTIVATIONS[out.fn]
    return fn.term if fn.scale == "homogeneous" else None


def _affine(op, primitive):
    if any(isinstance(v, float) and not math.isfinite(v) for v in op.attrs.values()):
        return None
    zeros = [Jet.constant(0) for _ in op.inputs]
    origin = primitive.jet(op, zeros)
    slots = [primitive.jet(op, zeros[:i] + [Jet.source()] + zeros[i + 1:]) for i in range(len(zeros))]
    if origin is None or any(slot is None for slot in slots):
        return None
    return origin.value[0], [slot.value[1] for slot in slots]


UNIT = core.lineage_source(0, 0, ONE, False)


def _positive_base(base):
    from .primitives.base import AT_LEAST, EXACT
    return base is not None and base.side in (AT_LEAST, EXACT) and base.value > 0


def identically_zero(t) -> Fired:
    """Whether ``t`` is a sum of fixed multiples of tensors whose coefficients cancel exactly (equal monomials,
    constants summing to 0): zero at every step and size, read through ops without a parameter only."""
    from .entrywise_cones import scalar_cone_op
    from .primitives import of
    memo = {}

    def read(t) -> dict[tuple, Fraction]:       # (source, power, coordinates) -> coefficient; source None: constant
        if t not in memo:
            memo[t] = expand(t)
        return memo[t]

    def expand(t):
        op = t.producer
        leaf = {(t, ONE, coordinates.source(t.name, t.dims)): Fraction(1)}
        if op is None or op.param is not None or (p := of(op)).stream_role is not None:
            return leaf
        if multiplier := p.scalar_multiplier(op):
            coef, power = multiplier
            return {(s, m + power, c): k * coef for (s, m, c), k in read(op.inputs[0]).items()} if coef else {}
        if scalar_cone_op(op) and p.affine(op) and p.scalar_function(op) == () and not op.has_factor:
            affine = _affine(op, p)
            if affine is None:
                return leaf
            offset, slots = affine
            out = defaultdict(Fraction, {(None, ONE, ()): Fraction(offset)})
            for x, slot in zip(op.inputs, slots):
                for term, coef in read(x).items() if slot else ():
                    out[term] += slot * coef
            return {term: coef for term, coef in out.items() if coef}
        if p.value_preserving_inputs(op) == (0,) and "forward" in p.exact_quantities(op):
            x = op.inputs[0]
            if p.held_coordinates(op, coordinates.source(x.name, x.dims)) is None:
                return leaf
            out = defaultdict(Fraction)
            for (s, m, c), coef in read(x).items():
                mapped = () if s is None else p.held_coordinates(op, c)
                if mapped is None:
                    return leaf
                out[(s, m, mapped)] += coef
            return {term: coef for term, coef in out.items() if coef}
        return leaf

    return not read(t)


def _walk(x, leaf, *, zero, rescales, stream=None, bends=False):
    """Pull coordinate maps to the leaves: pointwise functions commute with reindexing.

    ``leaf(t, path, opaque)`` builds a source; ``rescales(op)`` marks a unit-gauge rescaling.
    """
    from .entrywise_cones import scalar_cone_op
    from .primitives import of
    budget = 512  # bound expansion on shared DAGs; an opaque leaf has no size

    def read(t, path=(), whole=True):
        nonlocal budget
        budget -= 1
        op = t.producer
        if zero(t):
            return None
        if budget < 0:
            return leaf(t, path, True)
        if t is stream or op is None:
            return leaf(t, path, False)
        p = of(op)
        # Unit gauge can rescale a whole homogeneous output, never a summand
        # whose relative coefficient the checker would use for cancellation.
        if p.stream_role is not None or not whole and rescales(op):
            return leaf(t, path, False)
        if p.adds_param and op.param is not None and not op.value_mapped and provenance.zero_at_init(op.param):
            return read(op.inputs[0], path, whole)
        if multiplier := p.scalar_multiplier(op):
            c, power = multiplier
            term = read(op.inputs[0], path, whole)
            return core.lineage_mul(c, power, term) if c and term else None
        if scalar_cone_op(op) and not op.has_factor:
            if p.affine(op) and p.scalar_function(op) == () and (affine := _affine(op, p)):
                offset, slots = affine
                result = core.lineage_mul(offset, ONE, UNIT) if offset else None
                single = whole and not offset and sum(map(bool, slots)) == 1
                for c, arg in zip(slots, op.inputs):
                    if c and (term := read(arg, path, single)):
                        part = core.lineage_mul(c, ONE, term)
                        result = part if result is None else core.lineage_add(result, part)
                return result
            if bends and (branch := _half_line(op, p)):
                term = read(op.inputs[0], path, whole)
                return core.lineage_bend(branch, term) if term else None
        if p.value_preserving_inputs(op) == (0,) and "forward" in p.exact_quantities(op):
            arg = op.inputs[0]
            if _compose(arg, (op, *path)) is not None:
                return read(arg, (op, *path), whole)
        return leaf(t, path, False)

    return read(x)


def _compose(t, path):
    """The coordinates ``t`` holds after ``path`` (applied first op first), None if a map is lost."""
    from .primitives import of
    held = coordinates.source(t.name, t.dims)
    for op in path:
        held = of(op).held_coordinates(op, held)
        if held is None:
            break
    return held


def _held(t, path, maps):
    """Index of the tensor's coordinate map after ``path`` (0: unchanged)."""
    held = _compose(t, path)
    if held == coordinates.source(t.name, t.dims):
        return 0
    return maps.setdefault((held, path if held is None else ()), len(maps) + 1)


def _term(x, d, *, stream=None, fixed=0, over=(), energy=False):
    from .own_rows import own_rows, unit_rescales
    from .primitives.base import declared_base
    rows = measurable.rows(d)
    ids, maps = {stream: 1}, {}
    live = {0}  # the uniform unit

    def leaf(t, path, opaque):
        coord = _held(t, path, maps)
        key = ids.setdefault(t, len(ids) + 1)
        if opaque or (t is not stream and any(unit_rescales(op, own) for op in d.graph.upstream_ops((t,)))):
            return core.lineage_opaque(key, coord)
        if energy and _positive_base(declared_base(t, d.graph)):
            live.add(key)
        parity = rows.facts.parity[t.name]
        orth = bool(parity.odd) if stream is None else provenance.odd_product(parity, rows.facts.parity[stream.name])
        base = declared_base(t) if fixed and not coord and t.dims == x.dims else None
        white = base is not None and bool(over) and set(over) <= base.centred
        return core.lineage_source(key, coord, d.forward[t.name], orth or white, white)

    with provenance.scoped():
        own = provenance.cached(("lineage own rows",), d.graph,
                                lambda: own_rows(d.graph, provenance.init_provenance(d.graph)))
        term = _walk(x, leaf, zero=lambda t: rows.zeros[t.name], stream=stream, bends=stream is None,
                     rescales=lambda op: unit_rescales(op, own))
    return term, live


def opposed(op) -> Fired:
    """A summing op's inputs hold opposite copies of one affine source, ``x + (-x)`` included."""
    ids, maps = {}, {}

    def leaf(t, path, opaque):
        key = ids.setdefault(t, len(ids) + 1)
        coord = _held(t, path, maps)
        return core.lineage_opaque(key, coord) if opaque else core.lineage_source(key, coord, ONE, False)

    with provenance.scoped():
        a, b = (_walk(t, leaf, zero=lambda _: False, rescales=lambda _: False) for t in op.inputs)
    return a is not None and b is not None and core.lineage_opposed(a, b)


def lineage(x, d, *, stream=None, size=ONE, fixed=0, over=()):
    term, _ = _term(x, d, stream=stream, fixed=fixed, over=over)
    return core.lineage(stream is not None, size, term, fixed) if term else {}


def reason(x, found: str) -> str:
    """``found`` as a refutation's reason, or without the core the honest one: nothing was checked."""
    return found if core.available() else f"{x.name}: init lineage unchecked ({core.UNAVAILABLE.name})"


def energy(x, d):
    """Peel nonzero row multipliers and exact repetitions; require a surviving positive-energy source."""
    from .primitives import of
    from .primitives.base import RowMultiple
    while (op := x.producer) is not None:
        p = of(op)
        if not (isinstance(p, RowMultiple) and p.row_multiple(op, x.dims)
                or len(op.inputs) == 1 and p.copy_axes(op, repeated=True) and "forward" in p.exact_quantities(op)):
            break
        x = op.inputs[0]
    term, live = _term(x, d, energy=True)
    return term is not None and core.lineage_energy(term, live)
