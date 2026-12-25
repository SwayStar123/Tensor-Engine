"""Certified init readings, separate from the numerical prediction law."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from functools import lru_cache

from .. import core, measurable, provenance
from ..assumptions import POOL_OUTPUT_CHECK
from ..graph import Dim, total_size
from ..primitives.base import (AT_LEAST, EXACT, PREMISED, Base, Premise, conditional_mean, derived_factor,
                               unit_start, unknown_value, zero_write)
from . import bounds, fold, laws, queries, retention, structure, term as t
from .contractions import summed
from .memo import fact, term_for
from .scalar import _list
from .writes import fresh


@lru_cache(maxsize=4096)
def ask(wire):
    return core.ask("init.moment " + wire)


def dense(op):
    from ..primitives import of
    if op is not None and op.param is not None and not op.value_mapped:
        p = laws.matrix(op, term_for(of(op), op).out)
        if p is not None and not p.window:
            return p


def _same_gain(p, q):
    """Compare exact fan counts; equal labels suffice even before a base is declared."""
    def count(use):
        sizes = [d.base_size for d in use.fan]
        return 1 if use.lookup else None if None in sizes else math.prod(sizes)
    a, b = p.fan, q.fan
    return (p.lookup == q.lookup and sorted(d.name for d in a) == sorted(d.name for d in b)
            or count(p) is not None and count(p) == count(q))


def _project(op, p, bases):
    # A tied draw has the gain of its initialising use, not necessarily this use's.
    if p.window or op.value_mapped or not fresh(op):
        return None
    init = op.param.init_use
    if init is not None and init is not op:
        first = dense(init)
        if first is None or not _same_gain(first, p):
            return None
    if p.lookup and p.fan != op.inputs[0].dims:
        return None     # one selected coordinate, not one per member
    x = Base(1., EXACT) if p.lookup else bases[0]
    if x is None:
        return None
    # Mean commutes with the map only along axes on which the same weight acts.
    kept = x.mean_over & set(op.output.dims) - {l.dim for l in structure.use(op).weight.labels}
    return x._replace(centred=frozenset(p.out), mean_over=kept)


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


LOGIT_SHARE = 0.5   # the share of their base values' RMS a pool's values and logits are premised to keep


def tail_mean(rho: float, c: float) -> float:
    """E (rho N - c)_+ for a standard Gaussian N, rho > 0: a logit's given the input only for Gaussian logit-map
    entries (`init_law.InitLaw.GAUSSIAN`); 0, a lower bound, past c / rho = 30 (below 1e-195), where the closed form
    loses its relative precision in the subnormal range."""
    a = c / rho
    if a > 30:
        return 0.0
    return rho * math.exp(-a * a / 2) / math.sqrt(2 * math.pi) - c * math.erfc(a / math.sqrt(2)) / 2


def _fresh_map(tensor):
    """An untied dense projection over a whole input row, as required by POOLED_BASE_LOWER."""
    op = tensor.producer
    p = dense(op)
    if p is None or p.lookup or op.param.tied or not fresh(op):
        return None
    return op if p.fan == op.inputs[0].dims else None


def _shared_fresh_maps(inputs):
    """The values' and logits' producers where they are distinct fresh maps (`_fresh_map`) of one input;
    else None."""
    values, logits = (_fresh_map(t) for t in inputs)
    if values is None or logits is None or values is logits or values.inputs[0] is not logits.inputs[0]:
        return None
    return values, logits


@fact
def _coindexed(v, z):
    """The two projections must be read through the same coordinates, including masked padding."""
    match v, z:
        case _, t.Co(fn="add", args=(x, t.Param() as bias)) if set(bias.labels) <= set(x.labels):
            return _coindexed(v, x)
        case t.Input(index=i), t.Input(index=j) if v.labels == z.labels:
            return i, j
        case t.Move(ix=a), t.Move(ix=b) if v.labels == z.labels:
            # A missing slot carries zero value and zero softmax mass.
            masked = isinstance(a, t.Aff) and (a, b) == (replace(a, fill=0.), replace(a, fill=-math.inf))
            if (a == b or masked) and len(v.args) == len(z.args):
                pairs = {_coindexed(*pair) for pair in zip(v.args, z.args)}
                if len(pairs) == 1:
                    return pairs.pop()
    return None


def _pool(op, y, weights, values, slot, bases):
    """POOLED_BASE_LOWER on softmax windows. Concatenation counts the slots of every overlapping window."""
    from .rules import softmax_parts
    soft = softmax_parts(weights)
    if not soft or soft[1] != slot or slot.sort != t.ENTRIES or y.groups != 1:
        return None
    if not (pair := _coindexed(values, soft[0])):
        return None
    slots = (slot,)
    if isinstance(values, t.Move) and isinstance(values.ix, t.Cat) and values.ix.out == slot:
        slots = values.ix.axes
    if any(not isinstance(l.extent, Dim) or l.extent.base_size is None for l in slots):
        return None
    n = sum(l.extent.base_size for l in slots)
    i, j = pair
    if n == 1:
        return bases[i]
    maps = _shared_fresh_maps((op.inputs[i], op.inputs[j]))
    v, z = bases[i], bases[j]
    if (maps is None or None in (v, z) or {v.side, z.side} - {EXACT, AT_LEAST} or op.value_mapped
            or op.param is not None and not (provenance.zero_at_init(op.param))):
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
    if not core.available():
        return None
    if op.param is not None and provenance.zero_at_init(op.param) and not isinstance(y, t.Red):
        return None
    if (i := _identity(y)) is not None:
        return bases[i]
    if p := laws.matrix(op, y):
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
            # Epsilon selection uses the declared base magnitude, not representability at every precision.
            return bases[i] if bounds.scaled(op, y).known else None
        case t.Co(fn="mul", args=(t.Input(index=i), t.Param() as w)):
            x = bases[i]
            if x is None or not unit_start(op):
                return None
            if unknown_value(op) is None:
                return x
            if fresh(op):
                return x._replace(mean_over=x.mean_over - {l.dim for l in w.labels})
        case t.Co(fn="mul", args=(t.Ein(args=(t.Input() as w, t.Input() as v)) as product, t.Fac())):
            return _mixture(op, product, w, v, bases)
        case t.Red(how="sum", over=(slot,), arg=t.Co(fn="mul", args=(w, v))):
            return _pool(op, y, w, v, slot, bases)
        case _:
            return queries.base_value(y, op, bases, rule.floored)


def _projection_rows(op, p, over, rows):
    return _projection_level(op, p, over, rows.facts, lambda: rows.of(op.inputs[0], p.fan))


def _projection_shape(op, p, over, facts) -> bool:
    """Whether a projection's rows over ``over`` are its draw's independent slices (`_projection_level` at a certain
    input)."""
    return _projection_level(op, p, over, facts, lambda: measurable.EVERY) is not None


def _projection_level(op, p, over, facts, input_level):
    if not core.available() or p.window or op.value_mapped:
        return None
    if p.lookup and p.fan != op.inputs[0].dims:
        return None
    if structure.use(op).carried_members and len(over) > len(p.out):
        return None     # entries in different members can have different conditional variances
    y = op.output
    axes = range(len(y.dims) - len(over), len(y.dims))
    sliced = [k for k in axes if op.param.name in facts.sliced_along(y, k, spread=True)]
    fresh = measurable.independent_of_weight(facts, op)
    padded = op.attrs.get("embedding", {}).get("padding_idx") is not None
    # Labelled output coordinates and independent-slice witnesses are separate inputs.
    outputs = range(len(y.dims) - len(p.out), len(y.dims))
    read = None if p.lookup else input_level()
    grows = provenance.count_grows(total_size(over))
    from .writes import bits
    flags = bits(provenance.zero_at_init(op.param), fresh, op.value_mapped, p.lookup, padded, grows)
    return measurable.level(ask(f"row {_list(axes)} {_list(sliced)} {_list(outputs)} {flags} {measurable.symbol(read)}"))


def passed_row(op, y, over):
    """The input row an output row over ``over`` is, up to one known nonzero factor: the input itself, its multiple or
    a regrouping of all its features."""
    if (i := _identity(y)) is not None:
        return op.inputs[i], over
    match y:
        case t.Co(fn="mul", args=(t.Input(index=i), t.Fac())) if bounds.scaled(op, y).known:
            return op.inputs[i], over
        case t.Move(ix=t.Radix(axes=a, outs=b), args=(t.Input(index=i),)) if over == op.output.dims:
            if all(l.sort == t.FEATURE for l in (*a, *b)):
                return op.inputs[i], op.inputs[i].dims


def init_rows(rule, op, y, over, rows):
    if not core.available() or op.param is not None and provenance.zero_at_init(op.param):
        return None
    if (x := passed_row(op, y, over)) is not None:
        return rows.of(*x)
    if p := laws.matrix(op, y):
        return _projection_rows(op, p, over, rows)
    d = rows.d
    if structure.plain_sum(y):
        return rows.summed([(x, d.forward[x.name]) for x in op.inputs], over)
    if laws.radial(y) and rule.row_multiple(op, over):
        # The radial map on second moments is increasing, concave and zero at zero.
        return rows.of(op.inputs[0], over)
    match y:
        case t.Fold(stream=t.Input(index=i) as state):
            x = op.inputs[i]
            if y.step is state:
                from ..copies import stream_updates
                if not provenance.count_grows(y.count):
                    updates = stream_updates(d.graph).get(op.output.name, [])
                    return rows.kept(op.output, over, rows.of(x, over), updates)
            match fold.residual_ports(y):
                case t.Input(index=j), weight:
                    b = op.inputs[j]
                    if weight is None:
                        return rows.summed([(x, d.forward[x.name]), (b, d.forward[b.name] + derived_factor(op, d))], over)
                    if over == op.output.dims and unknown_value(op) is None:
                        both = measurable.jointly(rows.of(x, over), rows.of(b, over))
                        return measurable.weakest(both, rows.fresh(b, [x], over))
