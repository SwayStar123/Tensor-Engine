"""Finite extents of the labels a forward or adjoint contraction sums. A scaling exponent alone
does not determine an extent, even for an axis that does not grow."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import certified
from ..crossover import BaseCount
from ..exponents import ONE, mono_max
from ..graph import Dim, _Unfixed, count_value, total_size
from ..param_geometry import UNRECORDED, member_share, op_share, routed_share, use_terms
from . import counts, diff
from .contractions import fold_sum, stream_horizon, summed, tap_counts
from .structure import parameter, use
from .term import FEATURE, KEY, Co, Ein, Fold, Rec, Red, Sel, walk


def _extent(graph, expr):
    def leaf(x):
        if isinstance(x, Dim) and x.base_size is not None:
            return x.base_size
        if isinstance(x, tuple) and x[1:] in graph.counts.position_extents:
            return graph.counts.position_extents[x[1:]][0]
        raise _Unfixed
    try:
        return count_value(expr, leaf)
    except _Unfixed:
        return None


def label_count(graph, name, labels, groups=1, what="", *, extent=False):
    values = [_extent(graph, lab.dim or lab.extent) for lab in labels]
    base = None if None in values else math.prod(values) // groups
    description = what + " x ".join(l.dim.name if l.dim else l.name for l in labels)
    # A matrix writes all rows before selection; only the adjoint sum counts active members.
    size = sum((l.dim.size if extent else l.terms for l in labels), ONE)
    return BaseCount(name, description, size, base)


def base_counts(op, graph, defn):
    out = defn.out
    if op.param is not None:
        p = parameter(out)
        if p.matrix:
            yield from _matrix_counts(op, graph, p)
            return
        if p.mixture is not None:
            blocks = graph.base_depths.get(graph.stream_of(op.inputs[0]).name)
            query = update_fan_in(p, graph)
            yield BaseCount("fan_in", "the depth stack's sources", p.mixture.terms,
                            None if blocks is None else blocks + 1)
            yield BaseCount("fan_out", "the keys' features", query.size, query.base)
            yield query
            return
    nodes = walk(out)
    if isinstance(out, Fold) and out.step is not out.stream and (fold_sum(out) or stream_horizon(out)):
        start = graph.stream_of(op.output).name
        yield BaseCount("depth", f"blocks of stream {start}", out.count, graph.base_depths.get(start))
    yield from tap_counts(defn)
    if op.param is not None:
        grad = diff.parameter_adjoint(defn)
        if isinstance(grad, Ein):
            prefix = tuple(l for l in summed(grad) if l.sort == FEATURE)
            if prefix:
                yield label_count(graph, "copies", prefix, what="broadcast over ")
    for t in nodes:
        if isinstance(t, Rec):
            yield BaseCount("size", "memory", t.memory, None)
        elif isinstance(t, Red) and isinstance(t.arg, Co) and t.arg.fn == "sq":
            yield label_count(graph, "size", t.over, t.groups)
        elif isinstance(t, Sel) and t.along.dim is not None:
            k = t.executed_k
            top = k if isinstance(k, int) else k.base_size
            yield BaseCount("top", f"members selected of {t.along.dim.name}", t.k, top)
            yield label_count(graph, "over", (t.along,))
        elif isinstance(t, Ein):
            over = summed(t)
            if any(l.sort == KEY for l in over):
                yield label_count(graph, "size", over)
                for a in t.args:
                    axes = tuple(l for l in t.labels if l not in a.labels)
                    if axes and all(l.dim is not None or l.count is not None for l in axes):
                        yield label_count(graph, "count", axes)
            elif set(over).intersection(counts.selection_masks(t)):
                features = tuple(l for l in t.labels if l.sort == FEATURE)
                yield label_count(graph, "size", features, what="value coordinates ")


def entries_bound(op, graph, slot, numerator=None):
    """A count the entries a mixture weights along ``slot`` never exceed, as their count's scale moves from the base
    build: the selected count where a selection's indicator is a factor of ``numerator`` (the weights before
    normalisation), a declared dim's base size, a stream's entries' bound (`depth_read.sources_bound`). None: not
    known."""
    from ..primitives.depth_read import sources_bound
    factors = numerator.args if isinstance(numerator, Co) and numerator.fn == "mul" else (numerator,)
    selections = [n for n in factors if isinstance(n, Sel) and n.along == slot]
    if selections:
        k = selections[0].executed_k
        return k if isinstance(k, int) else k.base_size
    if slot.dim is not None:
        return slot.dim.base_size
    stream = graph is not None and op.param is not None and use(op).mixture is not None
    return sources_bound(op, graph) if stream else None


def normalised(value, labels, ctx):
    if not labels:
        return value
    size = math.prod(ctx.base_size(l.dim) for l in labels)
    return certified.times(value, [(Fraction(size), Fraction(-1, 2))])


def update_fan_in(p, graph):
    """The contraction moved by a parameter update, not the key gradient's source count."""
    if p.mixture is not None:
        features = label_count(graph, "fan_in", p.labels("in"))
        return BaseCount("fan_in", "the query's features", features.size, features.base)
    if not p.matrix:
        return None
    if p.lookup:
        return BaseCount("fan_in", "a one-hot lookup's fan-in", ONE, 1)
    return label_count(graph, "fan_in", p.labels("in"), what="fan-in ", extent=True)


def _matrix_counts(op, graph, p):
    read = update_fan_in(p, graph)
    written = label_count(graph, "fan_out", p.labels("out"), what="fan-out ", extent=True)
    fan_in, fan_out = read.size, written.size
    fans = read.base, written.base
    over = op.attrs.get("support_over")
    uses = (op.attrs.get("uses", ONE), graph.base_uses.get(op.output.name))
    # a routed member's terms are its k / N share of the uses (the rank reading's, `calculus.read_rank`); an
    # unrecorded share leaves its base unknown
    terms, expected = use_terms(*uses, member_share(op)) or (uses[0], None)
    counts = [read, written,
              # P_eff, at most the uses per step (a routed member's claim takes all of them as its argument and
              # applies the share itself), and the cap on a flat update's rank, at most the use's terms per step
              BaseCount("positions", f"{op.output.name}'s uses per step (batch x positions)", *uses, bound=True),
              BaseCount("cap", f"{op.output.name}'s outer-product terms per step", terms, expected, bound=True),
              BaseCount("rank", f"min(fan-in, fan-out) of {op.output.name}", fan_in.min(fan_out),
                        None if None in fans else min(fans))]
    if over is not None:        # a routed member: k of the N members of its group (`route.refresh_routed_support`)
        top = None if over.base_size is None or op_share(op) == UNRECORDED else routed_share(
            over.base_size, op.attrs["exposure_constant"], f"members selected of {over.name}")
        counts += [BaseCount("members", f"members of {over.name}", over.size, over.base_size),
                   BaseCount("top", f"members selected of {over.name}", op.attrs["support"], top)]
    return tuple(counts)


def refreshed_positions(op, coherent):
    """Its builder counts its prefix into P_eff: each coherent growing prefix axis one position (``common_part``),
    capped by `span_rank` (``span_rank``; ``incomparable``, `solve._check_sign_positions`)."""
    from ..primitives.linear import span_rank, use_axes
    common = total_size(tuple(d for d in coherent if d.size.powers))
    positions, attrs = op.attrs["positions"] - common, {"common_part": True} if common != ONE else {}
    rank = span_rank(op, *use_axes(op))
    if rank is not None:        # a count of entries, so at least one: a P_eff at most one is never capped
        rank = mono_max([rank, ONE])
    if rank is not None and not positions.le(rank):
        if rank.le(positions):
            positions, attrs["span_rank"] = rank, True
        else:
            attrs["incomparable"] = f"P_eff {positions} and the rank {rank} its inputs are confined to"
    return attrs | {"positions": positions} if attrs else {}


def positions_law(op, graph, ratios):
    from ..primitives.depth_read import _whole, most_sources
    p = use(op)
    if p.mixture is None:
        return None
    from ..effective_positions import mixture       # cycle: effective_positions imports the primitives
    uses, sources = graph.base_uses.get(op.output.name), most_sources(op, graph, ratios)
    if uses is None or sources is None or sources < 2:
        return None
    size = op.attrs.get("uses", ONE)
    built = tuple(sorted((axis, float(ratios.get(axis, 1))) for axis in size.axes | p.mixture.terms.axes))
    return mixture(_whole(uses * size.factor(ratios), f"{op.output.name}'s uses"), sources, built)
