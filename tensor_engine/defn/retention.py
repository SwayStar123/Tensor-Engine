"""Which init second moment a centred write preserves, outright or under a transport bound."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .. import core
from ..assumptions import SINKHORN_RANGE_CHECK
from ..graph import Dim
from ..primitives.base import (AT_LEAST, EXACT, NONNEGATIVE, POSITIVE, PREMISED, Base, MixingBound, Premise,
                               centred_write, entry_floor)
from . import fold, term
from .contractions import summed
from .memo import dependent, term_for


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
        axes = centred_write(branch, state)
    else:
        p = mixing.producer
        bound = None if p is None else of(p).mixing_bound(p, axis.name, depth)
        if bound is None:
            return None
        source = mixing.name
        exact, share = bound.doubly_stochastic, bound.retention is not None
        positive = entry_floor(coefficients) in (POSITIVE, NONNEGATIVE)
        axes = centred_write(branch, state, mixing, coefficients)
    wire = " ".join(str(int(x)) for x in (axes is not None, exact, share, positive))
    match core.ask("init.moment write " + wire):
        case "whole":
            return Transport(axes, axis)
        case "share":
            return Transport(axes, axis, source, bound)


@dependent
def update(op):
    from ..primitives import of
    definition = term_for(of(op), op)
    y = definition.out if definition else None
    if not isinstance(y, term.Fold) or not isinstance(y.stream, term.Input):
        return None
    state = op.inputs[y.stream.index]
    match fold.write(y):
        case term.Input(index=i), None:
            return transport(op.inputs[i], state)
    # X'_k = Σ_j M_jk X_j + s c_k b. Source and target must be different
    # coordinates of the same stream dimension, not just equally sized sums.
    match y.step:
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
    t = update(op)
    if t is None or base is None:
        return None
    if t.spread_axis is None or any(p.check == SINKHORN_RANGE_CHECK and p.source == t.source for p in base.premises):
        return t.kept(base)


def start(op, base, graph):
    """Compose the block's writes. Premised shares also require the spread invariant at the start."""
    from ..primitives.stream import KEPT_SHARE, _largest_bound, spread_bounded, stream_updates
    if graph is None or base is None or base.side not in (EXACT, AT_LEAST):
        return None
    steps = [update(o) for o in stream_updates(op.output, graph)]
    for t in steps:
        if t is None or (base := t.kept(base)) is None:
            return None
    if not any(t.spread_axis is not None for t in steps):
        return base._replace(side=AT_LEAST, lower=None)
    blocks = graph.base_depths.get(op.output.name)
    if blocks is None or not all(t.spread_axis is not None and spread_bounded(op.inputs[0], t.axis, graph)
                                 for t in steps):
        return None
    bound = _largest_bound(tuple(t.bound.retention for t in steps), blocks)
    if bound is not None:
        lower = base.value * math.sqrt(KEPT_SHARE)
        return Base(lower, PREMISED, lower, mean_over=base.mean_over,
                    premises=frozenset(Premise(SINKHORN_RANGE_CHECK, t.source, bound) for t in steps))
