"""Exponential rows: support, score reads, and the inputs cut off by a constant weight."""
from dataclasses import dataclass
from functools import lru_cache

from .. import core
from . import bounds, contractions, term
from .memo import dependent, term_for
from .scalar import _extent, _list, divisor, program


@dataclass(frozen=True)
class Row:
    weights: term.Co
    scores: term.Term
    axis: term.Label
    empty: bool
    visible: bool
    inputs: tuple
    flat: tuple

    def direct(self, out):
        """The weights themselves, including the diagonal of a group mask, not a weighted sum."""
        if out is not self.weights:
            match out:
                case term.Ein(args=(w, term.Pred(pred=("=", axis, target)))) if (
                        w is self.weights and axis == self.axis and target.extent == axis):
                    pass
                case _:
                    return None
        match self.scores:
            case term.Input(index=i) | term.Co(fn="where", args=(term.Pred(), term.Input(index=i), term.Const())):
                return i


def _singletons(op, nodes, graph):
    """Fixed extents and an unextended stream whose initial value inserts one entry."""
    from ..primitives import of
    from ..primitives.stream import stream_updates
    for x in nodes:
        if not isinstance(x, term.Input):
            continue
        for axis in x.labels:
            if axis.sort != term.ENTRIES or not graph:
                continue
            t = op.inputs[x.index]
            if t.producer is None or of(t.producer).stream_role != "start" or stream_updates(t, graph):
                continue
            match term_for(of(t.producer), t.producer).out:
                case term.Fold(step=term.Move(ix=term.Bc(extent=1) as ix) as step) if (
                        step.labels.index(ix.axis) == x.labels.index(axis)):
                    yield axis


@lru_cache(maxsize=4096)
def _ask(wire):
    return core.ask("scalar.row " + wire)


@dependent
def row(op, defn, graph=None):
    nodes = term.walk(defn.out)
    if not contractions.has_exponential(nodes) or not core.available() or any(isinstance(n, term.Rec) for n in nodes):
        return None
    _, wire, labels = program(op, defn)
    ones = set(_singletons(op, nodes, graph))
    ones.update(l for l in labels if _extent(l) == 1 or getattr(l.extent, "extent", None) == 1)
    reply = _ask(wire + " " + _list(labels[l] for l in ones))
    if reply == "_":
        return None
    i, s, k, empty, visible, used, flat = reply.split()
    inputs = tuple(j for j, b in enumerate(used[:-1]) if b == "1")
    return Row(nodes[int(i)], nodes[int(s)], tuple(labels)[int(k)], empty == "1", visible == "1", inputs,
               tuple(b == "1" for b in flat))


def flat_at(op, defn, values, graph):
    out = defn.out
    if core.available() and (image := bounds.image(out)):
        i = out.args[0].index
        c = values[i]
        if c is not None:
            evidence = _list(int(image.derivative_vanishes(x, dtype)) for x, dtype in c.points())
            if core.ask("scalar.image " + evidence) == "1":
                return [j == i for j in range(len(values))], False
    if (r := row(op, defn, graph)) and any(r.flat) and divisor(op, defn, (), None):
        return list(r.flat[:-1]), r.flat[-1]
    return [False] * len(op.inputs), False


def pooled_guard(op, defn, step):
    """A sum over the very slots whose weights divide. A finite additive bias never hides a slot."""
    from ..primitives.base import MASKED, visible_keys
    out = defn.out
    if not isinstance(out, term.Red) or out.how != "sum" or not (r := row(op, defn)):
        return None
    match out.arg:
        case term.Co(fn="mul", args=(w, _)) if w is r.weights and out.over == (r.axis,):
            pass
        case _:
            return None
    if step is None:
        hidden = (visible_keys(op.inputs[i]) for i in r.inputs)
        return r.empty if any(h and h.hidden == MASKED for h in hidden) else r.visible
    import torch

    from .run import node_value
    data = [x.masked_fill(x.isnan(), 0) for x in step.constants]
    bias = None if step.w_shape is None else data[0].new_zeros(step.w_shape)
    maximum = term.red("max", (r.axis,), r.scores)
    maxima = node_value(maximum, maximum, op, data, bias, step.ctx)
    return torch.where(maxima.isfinite(), r.visible, r.empty)
