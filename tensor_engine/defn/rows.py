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
    inputs: tuple
    flat: tuple

    def direct(self, out):
        """The weights themselves, including the diagonal of a group mask, not a weighted sum."""
        if out is not self.weights:
            match out:
                case term.Ein(args=(w, term.Pred(pred=("=", axis, target)))) if (
                        w is self.weights and axis == self.axis and isinstance(target, term.Label) and target.extent == axis):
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
    ones.update(l for l in labels if _extent(l) == 1 or isinstance(l.extent, term.Dim) and l.extent.extent == 1)
    reply = _ask(wire + " " + _list(labels[l] for l in ones))
    if reply == "_":
        return None
    i, s, k, used, flat = reply.split()
    inputs = tuple(j for j, b in enumerate(used[:-1]) if b == "1")
    return Row(nodes[int(i)], nodes[int(s)], tuple(labels)[int(k)], inputs, tuple(b == "1" for b in flat))


def flat_at(op, defn, values, graph):
    out = defn.out
    if core.available() and (image := bounds.image(out)):
        i = out.args[0].index
        c = values[i]
        # The registry supplies the executed derivative certificate, including torch's breakpoint convention.
        if c is not None and all(image.derivative_vanishes(x, dtype) for x, dtype in c.points()):
            return [j == i for j in range(len(values))], False
    if core.available() and (r := row(op, defn, graph)) and any(r.flat) and divisor(op, defn, ()):
        return list(r.flat[:-1]), r.flat[-1]
    return [False] * len(op.inputs), False
