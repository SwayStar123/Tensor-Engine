"""Queries on a coordinate image or an input divided by its root statistic, before sizes are known."""
from __future__ import annotations

import math

from .. import provenance
from ..activations import ACTIVATIONS
from ..assumptions import ACT_ZEROS_IN_RANGE, FLOOR_ROWS_CHECK
from ..constants import exact_second_moment
from ..exponents import ONE
from ..primitives.base import (AT_LEAST, AT_MOST, EXACT, UNIT, Base, Premise, bounding, floor_ratio, fresh_use,
                               sign_symmetric_draw, unit_start, unknown_value)
from ..vanish import NONE, UNDECIDED, act_zero_set
from . import term as t
from .laws import radial
from .structure import activation


def channel(y, op, inner):
    """The channel variance law along a chain of independent maps, direction projections and a last image."""
    if activation(y):
        law = inner()
        return law if law is None or ACTIVATIONS[y.fn].preserves_values else law.mapped(op)
    if r := radial(y):
        from ..primitives.norm import not_feature_statistics
        p = op.param
        ones = p is None or not p.zero_init and p.init_law is None and unknown_value(op) is None
        if ones and None not in r.dims and not not_feature_statistics(op):
            law = inner()
            return None if law is None else law.normed(r.dims)
    return None


def limit(r, op, ins):
    """Over a growing feature group the denominator concentrates; an unknown gain can mix scales."""
    if None in r.dims:
        return None
    if r.size == ONE:
        return "steady"
    if not provenance.grows(r.dims):
        return None
    known = op.param is None or unknown_value(op) is None
    return "gaussian" if known and ins[r.source.index] == "gaussian" else "steady"


def order(y, op, orders, n):
    """Small-ball order: the certified zero set on [-8,8] for an image; a whole unfloored row has fixed length."""
    if activation(y):
        verdict = act_zero_set(y.fn)
        if verdict == UNDECIDED:
            return None
        if ACT_ZEROS_IN_RANGE not in orders.stated:
            orders.stated.append(ACT_ZEROS_IN_RANGE)
        return math.inf if verdict == NONE else orders.of(op.inputs[y.args[0].index], n)
    if r := radial(y):
        from ..primitives.norm import reduction_count
        if n >= reduction_count(op, orders.ctx) and not r.eps(orders.ctx):
            return math.inf
        return orders.of(op.inputs[r.source.index], n)
    return None


def _symmetric(x):
    """A fresh sign-symmetric parameter enters linearly, so its output is sign-symmetric."""
    from ..primitives import of
    if x is None or x.param is None or not sign_symmetric_draw(x) or not fresh_use(x):
        return False
    from ..primitives.base import term_for
    definition = term_for(of(x), x)
    match definition.out:
        case t.Co(fn="mul", args=(t.Ein(args=(t.Input() | t.Move(), t.Param())), t.Fac())):
            return True
    return False


def base_value(y, op, bases, floored):
    if activation(y):
        i = y.args[0].index
        c = exact_second_moment(y.fn)
        if c is None or bases[i] is None or not _symmetric(op.inputs[i].producer):
            return None
        return bases[i].scaled(math.sqrt(c))._replace(centred=frozenset(), mean_over=frozenset())
    r = radial(y)
    if r is None or r.centred or op.param is not None and not unit_start(op):
        return None
    entries = r.entries
    if entries is None:
        return None
    gains = [g.value for g in r.gains if isinstance(g, t.Const)]
    if any(map(callable, gains)):
        return None     # a gain set at execution has no static value
    gain = abs(math.prod(gains)) / math.sqrt(entries)
    if not floored(op):
        return Base(gain, EXACT)
    x = bases[r.source.index]
    if not provenance.count_grows(r.size) or x is None or x.side == UNIT:
        return None
    # m/(m+eps) and min(1,m/eps²) are concave. A lower bound on m alone gives only the unit cap.
    passed = 1.0
    if x.side != AT_LEAST:
        ratio = floor_ratio(r.against(op) / entries, x)
        if ratio is None:
            return None
        passed = min(1.0, 1 / ratio) if r.clamp else 1 / (1 + ratio)
    return Base(gain * math.sqrt(passed), AT_MOST, gain * (1.0 if r.clamp else math.sqrt(0.5)),
                premises=frozenset({Premise(FLOOR_ROWS_CHECK, op.output.name)}))


def eps_moment(r, op, ins, bases):
    """The scale and side of the statistic compared to a floor on its square or root."""
    i, entries, eps = r.source.index, r.entries, r.against(op)
    moment = ins[i] * 2 + (r.size if r.summed else ONE)
    base, n = bases[i], r.count
    if base is None:
        ratio = None
    elif r.centred and base.side == AT_LEAST and n is not None and set(r.dims) <= base.centred:
        ratio, side = floor_ratio(eps, base.scaled(math.sqrt(1 - 1 / n))), AT_LEAST
    else:
        ratio = floor_ratio(eps / (entries or 1), base)
        side = bounding(base.side, AT_MOST if r.centred else AT_LEAST if entries is None else EXACT)
    return (moment, eps / (entries or 1), UNIT) if ratio is None else (moment, ratio, side)


def composed_moment(out, op, ins):
    """Lower scale of every statistic, without a base estimate for accumulated or interpolated values."""
    from ..exponents import Mono, mono_min
    from . import contractions, fold, normalise
    r = normalise.statistic(out)
    if not r or r.summed or r.centred:
        return None
    if isinstance(out, t.Fold) and (pair := fold.write(out)) and pair[1] is not None:
        # Under UNCORRELATED_WRITES, min_c ((1-c)^2 X + c^2 B) = XB/(X+B) >= min(X,B)/2.
        a, b = ins[out.stream.index], ins[pair[0].index]
        least = Mono.from_dict({axis: min(a.get(axis), b.get(axis)) for axis in a.axes | b.axes})
    elif isinstance(r.source, (t.Input, t.Move)) and contractions.mixture_axis(out) in r.source.labels:
        least = mono_min(tuple(ins[n.index] for n in t.walk(r.source) if isinstance(n, t.Input)))
    else:
        return None
    return least * 2, r.against(op), UNIT
