"""Which init second moment a centred write preserves, outright or under a transport bound."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .. import core, provenance
from ..assumptions import SINKHORN_RANGE_CHECK
from ..graph import Dim
from ..primitives.base import (AT_LEAST, EXACT, NONNEGATIVE, POSITIVE, PREMISED, Base, MixingBound, Premise,
                               entry_floor)
from . import fold, term
from .contractions import summed
from .memo import dependent, term_for
from .scalar import _list, _number
from .writes import witness


KEPT_SHARE = 0.5        # the share of its start's mean square a premised stream keeps (`defn.retention.start`)


def largest_bound(rhos: tuple, blocks: int) -> float | None:
    """The largest h found by bisection (from below: it holds there) with prod_i rho_i(h)^blocks >= `KEPT_SHARE`
    (rho_i None: no share holds); None where even h = 0 keeps less."""
    def holds(h):
        found = [rho(h) for rho in rhos]
        if None in found or not all(map(math.isfinite, found)):
            return False
        return core.ask(f"init.moment budget {blocks} {_list(_number(r) for r in found)}") == "1"
    if not holds(0.0):
        return None
    low, high = 0.0, 1.0
    while holds(high):
        low, high = high, 2 * high
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if holds(middle) else (low, middle)
    return low


def spread_bounded(t, axis, graph):
    """Trace back through same-axis share steps to an exact-copy start."""
    from .. import copies
    if not core.available():
        return False
    exact = copies.exact_axes(graph)
    while True:
        copy = axis in t.dims and t.dims.index(axis) in exact.get(t.name, ())
        if copy or t.producer is None or t.producer.stream_role != "update":
            return copy
        stream = graph.stream_of(t)
        steps = [update(t.producer) for t in copies.stream_updates(graph).get(stream.name, ())]
        wire = _list(f"share {id(s.axis)}" if s and s.spread_axis is not None else "whole 0" for s in steps)
        if core.ask(f"init.moment spread 0 {id(axis)} {wire}") != "1":
            return False
        t = initial(stream.producer)


def initial(op):
    from ..primitives import of
    return op.inputs[term_for(of(op), op).out.stream.index]


@dataclass(frozen=True)
class Transport:
    centred: frozenset
    axis: Dim | None = None           # mixed: it is the mean over this axis whose energy survives
    source: str | None = None
    bound: MixingBound | None = None

    @property
    def spread_axis(self):
        return self.axis if self.source is not None else None

    def kept(self, base):
        if base is None or base.side not in (EXACT, AT_LEAST):
            return None
        if self.axis is None:
            return base._replace(side=AT_LEAST, lower=None, centred=base.centred & self.centred)
        if self.axis in base.mean_over:
            return Base(base.value, AT_LEAST, mean_over=frozenset({self.axis}))


def transport(branch, state, *, mixing=None, coefficients=None, axis=None, depth=None):
    """The flip has to fix *all* factors of the cross term."""
    from ..primitives import of
    if not core.available():
        return None
    bound = source = None
    exact, share, positive = True, False, False
    if mixing is None:
        proof = witness(branch, state)
    else:
        p = mixing.producer
        bound = None if p is None else of(p).mixing_bound(p, axis.name, depth)
        if bound is None:
            return None
        source = mixing.name
        exact, share = bound.doubly_stochastic, bound.retention is not None
        positive = entry_floor(coefficients) in (POSITIVE, NONNEGATIVE)
        proof = witness(branch, state, mixing, coefficients)
    wire = f"{proof.kind} {int(exact)} {int(share)} {int(positive)}"
    match core.ask("init.moment write " + wire):
        case "whole":
            return Transport(proof.axes, axis)
        case "share":
            return Transport(proof.axes, axis, source, bound)
    # A sum no joint flip negates (a later term reads an earlier one's draw): each term against the state alone.
    terms = summands(branch)
    if mixing is None and len(terms) > 1:
        kept = [core.ask(f"init.moment write {witness(x, state).kind} 1 0 0") for x in terms]
        if core.ask(f"init.moment terms {len(kept)} {' '.join(kept)}") == "whole":
            return Transport(frozenset(), axis)


def summands(t):
    """The terms of the plain sums ``t`` is built from (itself where it is none)."""
    from ..primitives import of
    op = t.producer
    if op is None or op.param is not None or not of(op).sums_operands or any(x.dims != t.dims for x in op.inputs):
        return (t,)
    return tuple(found for x in op.inputs for found in summands(x))


def update(op):
    if not core.available():
        return None
    state = provenance.memoized_state()
    zeros = frozenset(name for name, law in state["init"].items() if law == "zero") if state else frozenset()
    return _update(op, zeros)


@dependent
def _update(op, _zeros):
    from ..primitives import of
    definition = term_for(of(op), op)
    y = definition.out if definition else None
    if not isinstance(y, term.Fold) or not isinstance(y.stream, term.Input):
        return None
    state = op.inputs[y.stream.index]
    match fold.residual_ports(y):
        case term.Input(index=i), None:
            return transport(op.inputs[i], state)
    # X'_k = Σ_j M_jk X_j + s c_k b. Source and target must be different
    # coordinates of the same stream dimension, not just equally sized sums.
    match y.step:
        # An appended entry adds to the state the stack's tensor stands for (the sum of its entries).
        case term.Move(ix=term.Cat(), args=(x, term.Move(ix=term.Bc(extent=1), args=(term.Input(index=i),)))) if (
                x is y.stream):
            return transport(op.inputs[i], state)
        case term.Co(fn="add", args=(term.Ein(args=(x, term.Input() as m)) as mix,
                                    term.Co(fn="mul", args=(term.Fac(), term.Co(fn="mul", args=(
                                        term.Input() as c, term.Input() as b)))))) if x is y.stream:
            match summed(mix), tuple(l for l in mix.labels if l not in x.labels):
                case (src,), (dst,) if src.dim is not None and src.dim == dst.dim:
                    if (m.labels == (*c.labels[:-1], src, dst) and c.labels[-1:] == (dst,)
                            and b.labels == tuple(l for l in x.labels if l != src)
                            and mix.labels == tuple(dst if l == src else l for l in x.labels)):
                        return transport(op.inputs[b.index], state, mixing=op.inputs[m.index],
                                         coefficients=op.inputs[c.index], axis=src.dim, depth=y.count)


def step(op, base):
    """A premised start already budgets the loss for every prefix of the stream."""
    if base is None:
        return None
    t = update(op)
    if t is None:
        return None
    if t.spread_axis is None or any(p.check == SINKHORN_RANGE_CHECK and p.source == t.source for p in base.premises):
        return t.kept(base)


def start(op, base, graph):
    """Compose the block's writes. Premised shares also require the spread invariant at the start."""
    from ..copies import stream_updates
    if graph is None or base is None or base.side not in (EXACT, AT_LEAST):
        return None
    steps = [update(t.producer) for t in stream_updates(graph).get(op.output.name, ())]
    for t in steps:
        if t is None or (base := t.kept(base)) is None:
            return None
    if not any(t.spread_axis is not None for t in steps):
        return base._replace(side=AT_LEAST, lower=None)
    blocks = graph.base_depths.get(op.output.name)
    if blocks is None or not all(t.spread_axis is not None and spread_bounded(initial(op), t.axis, graph)
                                 for t in steps):
        return None
    bound = largest_bound(tuple(t.bound.retention for t in steps), blocks)
    if bound is not None:
        lower = base.value * math.sqrt(KEPT_SHARE)
        return Base(lower, PREMISED, lower, mean_over=base.mean_over,
                    premises=frozenset(Premise(SINKHORN_RANGE_CHECK, t.source, bound) for t in steps))
