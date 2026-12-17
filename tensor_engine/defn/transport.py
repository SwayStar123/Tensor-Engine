"""Entry images of labelled terms. Only uniform fibres can stand in for a whole input."""
from dataclasses import dataclass
from functools import lru_cache

from .. import coordinates, core
from . import term
from .memo import fact
from .reads import feature_labels


@dataclass(frozen=True)
class Image:
    source: term.Input
    unchanged: bool
    single: bool
    transpose: bool

    def values(self):
        # A gather or repeat is not an alias for the original tensor in the upstream walks.
        return (self.source.index,) if self.unchanged and self.single else ()

    def exact(self):
        if self.source.index != 0:
            return ()
        return (("forward",) if self.unchanged else ()) + (("grad",) if self.transpose else ()) + ("delta",)


@lru_cache(maxsize=256)
def _query(steps):
    return tuple(s == "true" for s in core.ask(" ".join(("transport", *steps))).split())


@fact
def image(defn):
    """Encode local maps with a uniform inverse multiplicity. Selections, windows and fills lack that contract."""
    if defn is None or not core.available():
        return None
    t = defn.out
    steps = []
    while not isinstance(t, term.Input):
        match t:
            case term.Stop(arg=x):
                step = "stop"
            case term.Fold(step=x):
                step = "fold"
            case term.Co(fn="identity", args=(x,)) if t.labels == x.labels:
                step = "identity"
            case term.Co(fn="add", args=(x, term.Const() | term.Buf())) if t.labels == x.labels:
                step = "offset"
            case term.Move(args=(x,), ix=term.Radix()):
                step = "radix"
            case term.Move(args=(x,), ix=term.Drop()):
                step = "drop"
            case term.Move(args=(x,), ix=term.Bc(extent=n)):
                step = "unit" if n == 1 else "bc"
            case term.Move(args=(x,), ix=term.Mod(extent=None)):
                step = "roll"
            case _:
                return None
        steps.append(step)
        t = x
    return Image(t, *_query(tuple(steps)))


def _positions(t):
    return tuple(l for l in t.labels if l.sort not in (term.FEATURE, term.ENTRIES))


def held_coordinates(op, defn, held):
    view = image(defn)
    if view is None or not view.values():
        return None
    source, out = view.source, defn.out
    if any(isinstance(t, term.Move) and isinstance(t.ix, term.Mod) for t in term.walk(out)):
        return None
    if source.labels == out.labels:
        return held
    if (_positions(source) != _positions(out) or any(l.sort == term.STORAGE for l in source.labels)
            or len(set(source.labels)) != len(source.labels)):
        return None
    x, y = op.inputs[source.index], op.output
    before, after = feature_labels(x, source.labels), feature_labels(y, out.labels)
    if set(before) == set(after):
        return tuple(held[before.index(l)] for l in after)
    # A row-major split or merge of the middle block. Never infer a regroup from equal sizes alone.
    if not isinstance(out, term.Move) or not isinstance(out.ix, term.Radix) or out.args != (source,):
        return None
    lead = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    tail = 0
    while tail + lead < min(len(before), len(after)) and before[-1-tail] == after[-1-tail]:
        tail += 1
    old, new = before[lead:len(before)-tail], after[lead:len(after)-tail]
    if (list(_digits(out.ix.axes)), list(_digits(out.ix.outs))) != (old, new):
        return None
    return coordinates.regrouped(held, lead, tail, tuple(l.dim for l in new))


def _digits(labels):
    return (d for l in labels for d in l.packed or (l,))


@fact
def parts(defn):
    """The operand in each disjoint Cat part, including a broadcast over leading axes."""
    if defn is None or not isinstance(out := defn.out, term.Move) or not isinstance(out.ix, term.Cat):
        return ()
    result = []
    for arg in out.args:
        while isinstance(arg, term.Move) and isinstance(arg.ix, (term.Mod, term.Bc, term.Drop)):
            arg, = arg.args
        if not isinstance(arg, term.Input):
            return ()
        result.append(arg.index)
    return tuple(result)


@lru_cache(maxsize=128)
def _separate(n, slots):
    return core.ask(" ".join(map(str, ("separate", n, len(slots), *slots)))) == "true"


def joins(op, defn):
    slots = parts(defn)
    return bool(slots) and core.available() and _separate(len(op.inputs), slots)
