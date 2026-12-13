"""Init-law queries before sizes are known. Keep bound sides and premises with their witnesses."""
from __future__ import annotations

import math
import sys

from .. import provenance
from ..activations import ACTIVATIONS
from ..assumptions import ACT_ZEROS_IN_RANGE, FLOOR_ROWS_CHECK, POOL_OUTPUT_CHECK
from ..constants import exact_second_moment
from ..exponents import ONE
from ..primitives.base import (AT_LEAST, AT_MOST, EXACT, PREMISED, UNIT, Base, KeepsStreamMoment, Premise, bounding,
                               centred_write, conditional_mean, floor_ratio, fresh_use, sign_symmetric_draw, term_for,
                               unit_start, unknown_value, zero_write)
from ..vanish import NONE, UNDECIDED, act_zero_set
from . import contractions, movement, pointwise, structure, term as t
from .laws import projected, radial
from .structure import activation


def channel(y, op, inner, keeps):
    """The channel variance law along a chain of independent maps, direction projections and a last image."""
    if isinstance(y, t.Stop) and isinstance(y.arg, t.Input):
        return inner()
    if projection := projected(op, y):
        return projection.channel(op, inner)
    if structure.shift(y):
        return inner() if op.param.zero_init and op.param.pretrained is None else None
    if movement.view(op, y) and keeps(op):
        return inner()
    if activation(y):
        law = inner()
        return law if law is None or ACTIVATIONS[y.fn].preserves_values else law.mapped(op)
    if r := radial(y):
        from ..primitives.norm import not_feature_statistics
        p = op.param
        ones = p is None or not p.zero_init and p.init_law is None and unknown_value(op) is None
        if ones and r.finite_floor(op) and None not in r.dims and not not_feature_statistics(op):
            law = inner()
            return None if law is None else law.normed(r.dims)
    return None


def limit(r, op, ins):
    """Over a growing feature group the denominator concentrates; an unknown gain can mix scales."""
    if None in r.dims or not r.finite_floor(op):
        return None
    if r.size == ONE:
        return "steady"
    if not provenance.grows(r.dims):
        return None
    known = op.param is None or unknown_value(op) is None
    return "gaussian" if known and ins[r.source.index] == "gaussian" else "steady"


def order(y, op, orders, n):
    """Small-ball order: the certified zero set on [-8,8] for an image; a whole unfloored row has fixed length."""
    from . import scan, step_moves
    if isinstance(y, t.Rec) and scan.rank_one(y):
        return 1
    if op.param is not None and (projection := projected(op, y)):
        return projection.order(op, orders, n)
    if isinstance(y, t.Ein) and op.param is not None and not op.param.zero_init:
        # A channelwise causal tap contraction reads just its current tap on the first row.
        for a in y.args:
            frame = movement.window(a)
            if (frame and frame.reverse and frame.lo == ("add", frame.kernel, -1)
                    and contractions.summed(y) == (frame.tap,) and isinstance(a.args[0], t.Input)
                    and y.labels == a.args[0].labels and len(y.args) == 2
                    and any(isinstance(w, t.Param) and frame.tap in w.labels for w in y.args)):
                return orders.of(op.inputs[a.args[0].index], n)
    if isinstance(y, t.Input):
        return orders.of(op.inputs[y.index], n)
    regroup = isinstance(y, t.Move) and all(isinstance(a, t.Input) or isinstance(a, t.Move)
                                             and isinstance(a.ix, t.Radix) for a in t.walk(y))
    if step_moves.rotated_axis(y) or regroup and movement.keeps_positions(y):
        return orders.of(op.inputs[0], n)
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


def radial_inputs(y, orders, threshold):
    """Below both ranks the written value columns are injective. Varying their scale, a scalar decay
    or a write strength moves the read by O(its norm), unlike varying its query or channelwise decay."""
    from . import scan
    if not isinstance(y, t.Rec) or not (transition := scan.rank_one(y)):
        return ()
    operands = dict(zip(transition.slots, y.args))
    ranks = (orders.numel([operands[s].labels[-1].dim]) for s in ("q", "v"))
    if threshold >= min(ranks):
        return ()
    slots = {"v", "beta"}
    if transition.per == "head":
        slots.add("decay")
    return tuple(a.index for s, a in operands.items() if s in slots and isinstance(a, t.Input))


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


def _start(op, bases, graph):
    """Induct over every write, requiring the spread invariant and a finite depth for premised retention."""
    from ..primitives import of
    from ..primitives.stream import KEPT_SHARE, _largest_bound, spread_bounded, stream_updates
    if graph is None or bases[0] is None:
        return None
    updates = stream_updates(op.output, graph)
    rules = [of(o) if isinstance(of(o), KeepsStreamMoment) else None for o in updates]
    base = bases[0]
    for o, rule in zip(updates, rules):
        base = None if rule is None or base is None else rule.keeps_stream_moment(o, base)
    if base is not None:
        return base._replace(side=AT_LEAST, lower=None) if base.side in (EXACT, AT_LEAST) else None
    shares, base = [], bases[0]
    for o, rule in zip(updates, rules):
        share = None if rule is None else rule.premised_retention(o, base)
        if share is None:
            return None
        shares.append(share)
        base = share.kept
    blocks = graph.base_depths.get(op.output.name)
    if blocks is None or not all(spread_bounded(op.inputs[0], s.axis, graph) for s in shares):
        return None
    bound = _largest_bound(tuple(s.rho for s in shares), blocks)
    if bound is None:
        return None
    lower = base.value * math.sqrt(KEPT_SHARE)
    return Base(lower, PREMISED, lower, mean_over=base.mean_over,
                premises=frozenset(Premise(s.check, s.source, bound) for s in shares))


def _write(op, base, rule):
    if base is None or not isinstance(rule, KeepsStreamMoment):
        return None
    if kept := rule.keeps_stream_moment(op, base):
        return kept
    share = rule.premised_retention(op, base)
    if share and any((p.check, p.source) == (share.check, share.source) for p in base.premises):
        return share.kept
    return None


def _sum(op, bases, args):
    for x, b in (args, args[::-1]):
        base, other = bases[x.index], op.inputs[b.index]
        if base is None or other.dims != op.output.dims:
            continue
        if zero_write(other):
            return base
        write = centred_write(other, op.inputs[x.index])
        if write is not None and base.side in (EXACT, AT_LEAST):
            return base._replace(side=AT_LEAST, lower=None, centred=base.centred & write)
    return None


def _matrix(op, base, m):
    """A reused draw needs the initialising use's gain, unless both gains agree."""
    from ..primitives import of
    if not fresh_use(op) or not sign_symmetric_draw(op) or m.window or op.value_mapped:
        return None
    init = op.param.init_use
    if init is not None and init is not op:
        initial = projected(init, term_for(of(init), init).out)
        if not initial or initial.window or init.value_mapped or not m.same_gain(initial):
            return None
    found = Base(1.0, EXACT) if m.lookup else base
    if found is not None:
        kept = found.mean_over & set(op.output.dims) - set(op.param.shape)
        return found._replace(centred=frozenset(m.out), mean_over=kept)
    return None


def _weighted(op, bases, dot):
    weights, values = dot.args
    over = contractions.summed(dot)
    base = bases[values.index]
    if (not over or any(l.sort != t.FEATURE or l not in values.labels or l.dim.base_size is None for l in over)
            or any(l.sort == t.FEATURE and l not in over for l in weights.labels)
            or any(l.sort == t.KEY for l in values.labels) or base is None or base.side not in (EXACT, AT_LEAST)
            or not all(l.dim in base.mean_over for l in over)):
        return None
    c = conditional_mean(op.inputs[weights.index], op.inputs[values.index])
    return None if not c else Base(abs(c) * math.prod(l.dim.base_size for l in over) * base.value, AT_LEAST)


def _window(op, bases, frame, overlap):
    """Lower bound for matching slots of two fresh maps, premised on the executed output."""
    from ..primitives.pool import LOGIT_SHARE, _shared_fresh_maps, tail_mean
    block = frame.kernel.base_size
    if block is None:
        return None
    n = block * (2 if overlap else 1)
    if n == 1:
        return bases[0]
    maps, (v, z) = _shared_fresh_maps(op), bases[:2]
    if (maps is None or None in (v, z) or {v.side, z.side} - {EXACT, AT_LEAST} or z.value <= 0 or op.value_mapped
            or op.param is not None and not (op.param.zero_init and op.param.pretrained is None)):
        return None
    factor_v, factor_z = (abs(m.attrs.get("base_factor", 1.0)) for m in maps)
    floor = LOGIT_SHARE * z.value
    if floor < sys.float_info.min:
        return None
    low = factor_v / factor_z * tail_mean(floor, math.log(n)) / math.sqrt(n)
    if not sys.float_info.min <= low < math.inf:
        return None
    return Base(low, PREMISED, low, premises=frozenset({Premise(POOL_OUTPUT_CHECK, op.output.name, low)}))


def _move(y, op, base):
    if base is None or {"slice", "select", "position_index", "physical_index"} & op.attrs.keys():
        return None
    if isinstance(y, t.Move) and (pairs := movement.copies(y)) is not None:
        pairs = [(d, src) for d, src in pairs if op.output.dims.count(d) == 1]
        new = {d for d, src in pairs if src is None and d not in op.inputs[0].dims}
        kept = {d for d, src in pairs if src == d and d in base.mean_over}
        return base._replace(centred=frozenset(), mean_over=frozenset(new | kept))
    if movement.view(op, y) and all(isinstance(a, t.Input) or isinstance(a.ix, t.Radix) for a in t.walk(y)):
        return base._replace(centred=frozenset(), mean_over=frozenset())
    return None


def base_value(y, op, bases, graph, rule):
    from . import rows
    if m := projected(op, y):
        return _matrix(op, bases[0], m)
    match y:
        case t.Fold(stream=t.Input() as x):
            return _start(op, bases, graph) if x is y.step else _write(op, bases[x.index], rule)
        case t.Stop(arg=t.Input() as x):
            return bases[x.index]
        case t.Move() | t.Input():
            return _move(y, op, bases[0])
        case t.Co(fn="add") if args := pointwise.binary_inputs(y):
            return _sum(op, bases, args)
        case t.Co(fn="mul", args=(t.Input() as x, t.Fac())):
            return bases[x.index] if rows.multiple(y, op, ()) else None
        case t.Co(fn="mul", args=(t.Input() as x, t.Param() as weight)):
            base = bases[x.index]
            if base is None or not unit_start(op):
                return None
            if unknown_value(op) is not None:
                return base._replace(mean_over=base.mean_over - {l.dim for l in weight.labels})
            return base
        case t.Co(fn="mul", args=(t.Ein(args=(t.Input(), t.Input())) as dot, t.Fac())):
            return _weighted(op, bases, dot)
        case t.Red(how="sum", arg=t.Co(fn="mul", args=(w, v))) if contractions.mixture_axis(y):
            window = contractions.window(w, v)
            return _window(op, bases, *window) if window else None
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
    gain = abs(math.prod(g.resolve(None) for g in r.gains if isinstance(g, t.Const))) / math.sqrt(entries)
    floor = rule.floored(op)
    if floor is None:
        return None
    if not floor:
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
