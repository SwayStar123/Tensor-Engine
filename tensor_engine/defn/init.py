"""Certified init readings, separate from the numerical prediction law."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from functools import lru_cache

from .. import core, measurable, provenance
from ..assumptions import POOL_OUTPUT_CHECK
from ..graph import Dim, total_size
from ..primitives.base import (AT_LEAST, EXACT, PREMISED, Base, Premise, RowMultiple, conditional_mean, derived_factor,
                               fresh_use, sign_symmetric_draw, unit_start, unknown_value, zero_write)
from . import bounds, fold, laws, queries, retention, structure, term as t
from .contractions import summed
from .memo import fact, term_for
from .scalar import _list


@lru_cache(maxsize=4096)
def ask(wire):
    return core.ask("init.moment " + wire)


@fact
def projection(y):
    """The executed contraction, including packed channels around a window."""
    match y:
        case t.Co(fn="mul", args=(product, t.Fac())):
            while isinstance(product, t.Move) and isinstance(product.ix, t.Radix):
                product, = product.args
            match product:
                case t.Ein(args=(t.Input() | t.Move(), t.Param())):
                    p = structure.parameter(product)
                    if p.matrix and set(summed(product)) == set(p.labels("in")):
                        return p


def dense(op):
    from ..primitives import of
    if op is not None and op.param is not None and not op.value_mapped:
        p = projection(term_for(of(op), op).out)
        if p is not None and isinstance(p.source, t.Input):
            return p


def _same_gain(p, q):
    """Compare exact fan counts; equal labels suffice even before a base is declared."""
    def count(use):
        sizes = [d.base_size for d in use.fans[0]]
        return 1 if use.lookup else None if None in sizes else math.prod(sizes)
    a, b = p.fans[0], q.fans[0]
    return (p.lookup == q.lookup and sorted(d.name for d in a) == sorted(d.name for d in b)
            or count(p) is not None and count(p) == count(q))


def _project(op, p, bases):
    # A tied draw has the gain of its initialising use, not necessarily this use's.
    if not isinstance(p.source, t.Input) or op.value_mapped or not sign_symmetric_draw(op) or not fresh_use(op):
        return None
    init = op.param.init_use
    if init is not None and init is not op:
        first = dense(init)
        if first is None or not _same_gain(first, p):
            return None
    if p.lookup and p.fans[0] != op.inputs[p.source.index].dims:
        return None     # one selected coordinate, not one per member
    x = Base(1., EXACT) if p.lookup else bases[p.source.index]
    if x is None:
        return None
    # Mean commutes with the map only along axes on which the same weight acts.
    kept = x.mean_over & set(op.output.dims) - {l.dim for l in p.weight.labels}
    return x._replace(centred=frozenset(p.fans[1]), mean_over=kept)


def _sum(op, bases):
    for i, base in enumerate(bases):
        other = op.inputs[1 - i]
        if base is None or other.dims != op.output.dims:
            continue
        if zero_write(other):
            return base
        write = retention.transport(other, op.inputs[i])
        if write and (kept := write.kept(base)) is not None:
            return kept


@fact
def _move(y):
    """Bijections and equal repetitions only; a crop, gather or padding has no such law."""
    copies = set()
    while isinstance(y, t.Move):
        if isinstance(y.ix, t.Bc):
            copies.add(y.ix.axis)
        elif not isinstance(y.ix, (t.Radix, t.Drop)):
            return None
        y, = y.args
    if isinstance(y, t.Input):
        return y, copies


def _moved(y, bases):
    parts = _move(y)
    if parts is None:
        return None
    source, copies = parts
    x = bases[source.index]
    if x is None:
        return None
    dims = [l.dim for l in y.labels]
    means = {l.dim for l in y.labels if l.dim is not None and dims.count(l.dim) == 1
             and (l in copies and all(a.dim != l.dim for a in source.labels)
                  or l in source.labels and l.dim in x.mean_over)}
    centred = {l.dim for l in y.labels if l in source.labels and l.dim in x.centred and dims.count(l.dim) == 1}
    return x._replace(centred=frozenset(centred), mean_over=frozenset(means))


def _mixture(op, product, w, v, bases):
    """E[sum w_i v_i | v] = c n mean(v); apply Jensen to the conditional mean."""
    axes = summed(product)
    over = tuple(l.dim for l in axes)
    x = bases[v.index]
    if (not over or None in over or any(d.base_size is None for d in over)
            or any(l.sort in (t.KEY, t.FEATURE) and l in product.labels for l in w.labels)
            or any(l.sort == t.KEY for l in v.labels) or not set(axes) <= set(w.labels) & set(v.labels)
            or x is None or x.side not in (EXACT, AT_LEAST) or not set(over) <= x.mean_over):
        return None
    c = conditional_mean(op.inputs[w.index], op.inputs[v.index])
    if c:
        return Base(abs(c) * math.prod(d.base_size for d in over) * x.value, AT_LEAST)


@fact
def _coindexed(v, z):
    """The two projections must be read through the same coordinates, including masked padding."""
    match v, z:
        case _, t.Co(fn="add", args=(x, t.Param() as bias)) if set(bias.labels) <= set(x.labels):
            return _coindexed(v, x)
        case t.Input(index=0), t.Input(index=1):
            return v.labels == z.labels
        case t.Move(ix=a), t.Move(ix=b) if v.labels == z.labels:
            # A missing slot carries zero value and zero softmax mass.
            masked = isinstance(a, t.Aff) and (a, b) == (replace(a, fill=0.), replace(a, fill=-math.inf))
            return (a == b or masked) and len(v.args) == len(z.args) and all(
                _coindexed(*pair) for pair in zip(v.args, z.args))
    return False


def _pool(op, y, weights, values, slot, bases):
    """POOLED_BASE_LOWER on softmax windows. Concatenation counts the slots of every overlapping window."""
    from ..primitives.pool import LOGIT_SHARE, _shared_fresh_maps, tail_mean
    from .rules import _softmax
    soft = _softmax(weights)
    if not soft or soft[1] != slot or slot.sort != t.ENTRIES or y.groups != 1:
        return None
    if not _coindexed(values, soft[0]):
        return None
    slots = (slot,)
    if isinstance(values, t.Move) and isinstance(values.ix, t.Cat) and values.ix.out == slot:
        slots = values.ix.axes
    if any(not isinstance(l.extent, Dim) or l.extent.base_size is None for l in slots):
        return None
    n = sum(l.extent.base_size for l in slots)
    if n == 1:
        return bases[0]
    maps, (v, z) = _shared_fresh_maps(op), bases
    if (maps is None or None in (v, z) or {v.side, z.side} - {EXACT, AT_LEAST} or op.value_mapped
            or op.param is not None and not (op.param.zero_init and op.param.pretrained is None)):
        return None
    factor_v, factor_z = (abs(m.attrs.get("base_factor", 1.0)) for m in maps)
    floor = LOGIT_SHARE * z.value
    if floor < sys.float_info.min:
        return None
    low = factor_v / factor_z * tail_mean(floor, math.log(n)) / math.sqrt(n)
    if sys.float_info.min <= low < math.inf:
        return Base(low, PREMISED, low, premises=frozenset({Premise(POOL_OUTPUT_CHECK, op.output.name, low)}))


@fact
def _identity(y):
    match y:
        case t.Stop(arg=t.Input(index=i)) | t.Input(index=i):
            return i
    if (a := structure.activation(y)) and a.preserves_values:
        return y.args[0].index


def base_value(rule, op, y, bases, graph):
    if (i := _identity(y)) is not None:
        return bases[i]
    if p := projection(y):
        return _project(op, p, bases)
    if structure.plain_sum(y) and len(op.inputs) == 2 and len(y.args) == 2:
        return _sum(op, bases)
    match y:
        case t.Fold(stream=t.Input(index=i) as state):
            if y.step is state:
                return retention.start(op, bases[i], graph)
            return retention.step(op, bases[i])
        case t.Move():
            return _moved(y, bases)
        case t.Co(fn="mul", args=(t.Input(index=i), t.Fac())):
            return bases[i] if bounds.known_scale(op, y) else None
        case t.Co(fn="mul", args=(t.Input(index=i), t.Param() as w)):
            x = bases[i]
            if x is None or not unit_start(op):
                return None
            if unknown_value(op) is None:
                return x
            if fresh_use(op):
                return x._replace(mean_over=x.mean_over - {l.dim for l in w.labels})
        case t.Co(fn="mul", args=(t.Ein(args=(t.Input() as w, t.Input() as v)) as product, t.Fac())):
            return _mixture(op, product, w, v, bases)
        case t.Red(how="sum", over=(slot,), arg=t.Co(fn="mul", args=(w, v))):
            return _pool(op, y, w, v, slot, bases)
        case _:
            return queries.base_value(y, op, bases, rule.floored)


def _projection_rows(op, p, over, rows):
    if not core.available() or not isinstance(p.source, t.Input) or op.value_mapped:
        return None
    if p.lookup and p.fans[0] != op.inputs[p.source.index].dims:
        return None
    if p.carried_members and len(over) > len(p.fans[1]):
        return None     # entries in different members can have different conditional variances
    facts, y = rows.facts, op.output
    axes = range(len(y.dims) - len(over), len(y.dims))
    sliced = [k for k in axes if op.param.name in facts.sliced_along(y, k, spread=True)]
    fresh = measurable.independent_of_weight(facts, op)
    padded = op.attrs.get("embedding", {}).get("padding_idx") is not None
    if ask(f"row {_list(axes)} {_list(sliced)} {int(fresh)} {int(p.lookup)} {int(padded)}") != "1":
        return None
    # Conditional on the input norm, independent slices concentrate over a growing row.
    read = measurable.EVERY if p.lookup else rows.of(op.inputs[p.source.index], p.fans[0])
    return measurable.weakest(read, measurable.EVERY if provenance.count_grows(total_size(over)) else measurable.SOME)


def init_rows(rule, op, y, over, rows):
    if (i := _identity(y)) is not None:
        return rows.of(op.inputs[i], over)
    if p := projection(y):
        return _projection_rows(op, p, over, rows)
    d = rows.d
    if structure.plain_sum(y):
        return rows.summed([(x, d.forward[x.name]) for x in op.inputs], over)
    if laws.radial(y) and isinstance(rule, RowMultiple) and rule.row_multiple(op, over):
        # The radial map on second moments is increasing, concave and zero at zero.
        return rows.of(op.inputs[0], over)
    match y:
        case t.Co(fn="mul", args=(t.Input(index=i), t.Fac())) if bounds.known_scale(op, y):
            return rows.of(op.inputs[i], over)
        case t.Move(ix=t.Radix(axes=a, outs=b), args=(t.Input(index=i),)) if over == op.output.dims:
            if all(l.sort == t.FEATURE for l in (*a, *b)):
                x = op.inputs[i]
                return rows.of(x, x.dims)
        case t.Fold(stream=t.Input(index=i) as state):
            x = op.inputs[i]
            if y.step is state:
                from ..primitives.stream import stream_updates
                if not provenance.count_grows(y.count):
                    updates = [o.output for o in stream_updates(op.output, d.graph)]
                    return rows.kept(op.output, over, rows.of(x, over), updates)
            match fold.write(y):
                case t.Input(index=j), weight:
                    b = op.inputs[j]
                    if weight is None:
                        return rows.summed([(x, d.forward[x.name]), (b, d.forward[b.name] + derived_factor(op, d))], over)
                    if over == op.output.dims and unknown_value(op) is None:
                        both = measurable.jointly(rows.of(x, over), rows.of(b, over))
                        return measurable.weakest(both, rows.fresh(b, [x], over))
