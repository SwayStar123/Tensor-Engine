"""Translate declared init maps to the verified core's lineage language."""
from __future__ import annotations

import math

from . import coordinates, core, measurable, provenance
from .exponents import ONE
from .jets import Jet


def _affine(op, primitive):
    if any(isinstance(v, float) and not math.isfinite(v) for v in op.attrs.values()):
        return None
    zeros = [Jet.constant(0) for _ in op.inputs]
    origin = primitive.jet(op, zeros)
    slots = [primitive.jet(op, zeros[:i] + [Jet.source()] + zeros[i + 1:]) for i in range(len(zeros))]
    if origin is None or any(slot is None for slot in slots):
        return None
    return origin.value[0], [slot.value[1] for slot in slots]


def _mul(c, power, term):
    return f"* {core._fraction(c)} {core._mono(power)} {term}"


UNIT = "s 0 0 1 1 0 0"


def lineage(x, d, *, stream=None, size=ONE):
    """Pull coordinate maps to the leaves: pointwise functions commute with reindexing."""
    from .entrywise_cones import scalar_cone_op
    from .primitives import of
    rows = measurable.rows(d)
    ids, maps = {stream: 1}, {}
    budget = 512  # bound tree expansion on shared DAGs; an opaque leaf retains its RMS bound

    def source(t, path):
        original = held = coordinates.source(t.name, t.dims)
        for op in path:
            held = of(op).held_coordinates(op, held)
            if held is None:
                break
        coord = 0 if held == original else maps.setdefault((held, path if held is None else ()), len(maps) + 1)
        key = ids.setdefault(t, len(ids) + 1)
        parity = rows.facts.parity[t.name]
        orth = bool(parity.odd) if stream is None else provenance.odd_product(parity, rows.facts.parity[stream.name])
        return f"s {key} {coord} {core._scale(d.forward[t.name])} {int(orth)}"

    def read(t, path=()):
        nonlocal budget
        budget -= 1
        op = t.producer
        if rows.zeros[t.name]:
            return None
        if t is stream or op is None or budget < 0:
            return source(t, path)
        p = of(op)
        if p.stream_role is not None:
            return source(t, path)
        if p.adds_param and op.param is not None and not op.value_mapped and provenance.zero_at_init(op.param):
            return read(op.inputs[0], path)
        if multiplier := p.scalar_multiplier(op):
            c, power = multiplier
            term = read(op.inputs[0], path)
            return _mul(c, power, term) if c and term else None
        if scalar_cone_op(op) and not op.has_factor:
            if p.affine and p.scalar_function(op) == () and (affine := _affine(op, p)):
                offset, slots = affine
                result = _mul(offset, ONE, UNIT) if offset else None
                for c, arg in zip(slots, op.inputs):
                    if c and (term := read(arg, path)):
                        part = _mul(c, ONE, term)
                        result = part if result is None else f"+ {result} {part}"
                return result
            if stream is None and (slopes := p.half_slopes(op)):
                term = read(op.inputs[0], path)
                return f"b {core._fraction(slopes[0])} {core._fraction(slopes[1])} {term}" if term else None
        if p.value_preserving_inputs(op) == (0,) and "forward" in p.exact_quantities(op):
            arg = op.inputs[0]
            if p.held_coordinates(op, coordinates.source(arg.name, arg.dims)) is not None:
                return read(arg, (op, *path))
        return source(t, path)

    with provenance.scoped(rows.init):
        term = read(x)
    return core.lineage(stream is not None, size, term) if term else None
