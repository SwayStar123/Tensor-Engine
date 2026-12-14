"""Translate declared init maps to the verified core's lineage language. `energy`'s soundness takes `_live_source`
(positive base, `keeps_energy`) and the orth / white flags as the Python boundary."""
from __future__ import annotations

import math

from . import coordinates, core, measurable, provenance
from .checks import Fired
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


UNIT = core.lineage_source(0, 0, ONE, False)


def _positive_base(base):
    from .primitives.base import AT_LEAST, EXACT
    return base is not None and base.side in (AT_LEAST, EXACT) and base.value > 0


def _live_source(t, d, base):
    from .onset import copies_at_init
    from .primitives import of
    from .primitives.base import KeepsStreamMoment, declared_base
    from .primitives.stream import stream_updates
    if _positive_base(base):
        return True
    if t.producer is None or of(t.producer).stream_role not in ("start", "update"):
        return False
    start = d.graph.stream_of(t)
    updates = stream_updates(start, d.graph)
    if len(updates) != 1 or not isinstance(rule := of(updates[0]), KeepsStreamMoment):
        return False
    initial = declared_base(start.producer.inputs[0])
    zero = frozenset(p for p, scales in d.scales.items() if scales.sigma is None)
    return _positive_base(initial) and rule.keeps_energy(updates[0], initial, copies_at_init(d.graph, zero))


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
            if p.affine and p.scalar_function(op) == () and (affine := _affine(op, p)):
                offset, slots = affine
                result = core.lineage_mul(offset, ONE, UNIT) if offset else None
                single = whole and not offset and sum(map(bool, slots)) == 1
                for c, arg in zip(slots, op.inputs):
                    if c and (term := read(arg, path, single)):
                        part = core.lineage_mul(c, ONE, term)
                        result = part if result is None else core.lineage_add(result, part)
                return result
            if bends and (branch := p.half_line_term(op)):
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
        if energy and _live_source(t, d, declared_base(t, d.graph)):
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
