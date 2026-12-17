"""Entry images of labelled terms. Only uniform fibres can stand in for a whole input."""
from dataclasses import dataclass
from functools import lru_cache

from .. import coordinates, core
from . import structure, term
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
            case term.Co(args=(x,)) if (t.labels == x.labels and (act := structure.activation(t))
                                        and act.preserves_values):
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


def positions(t):
    return tuple(l for l in t.labels if l.sort not in (term.FEATURE, term.ENTRIES))


@lru_cache(maxsize=256)
def _fixes(before, after):
    wire = ("transport.fixes", len(before), *before, len(after), *after)
    return core.ask(" ".join(map(str, wire))) == "true"


@fact
def _same_positions(source, out):
    ids, units = {}, set()
    if isinstance(out, term.Move) and isinstance(ix := out.ix, term.Radix) and out.args == (source,):
        if all(l.sort == term.POSITION for l in (*ix.axes, *ix.outs)):
            if ix.extents and all(n == 1 for n in ix.extents):
                units.update((*ix.axes, *ix.outs))  # equal product at a valid reshape: all singletons
            elif len(ix.axes) == len(ix.outs) == 1:
                ids[ix.axes[0]] = ids[ix.outs[0]] = 1

    def encode(t):
        return tuple(0 if l.sort == term.FEATURE else ids.setdefault(l, len(ids) + 1)
                     for l in t.labels if l not in units)
    return _fixes(encode(source), encode(out))


def held_coordinates(op, defn, held):
    view = image(defn)
    if view is None or not view.values():
        return None
    source, out = view.source, defn.out
    if any(isinstance(t, term.Move) and isinstance(t.ix, term.Mod) for t in term.walk(out)):
        return None
    if len(set(source.labels)) != len(source.labels):
        return None
    if not any(isinstance(t, term.Move) and isinstance(t.ix, term.Radix) for t in term.walk(out)):
        return held
    if any(l.sort == term.STORAGE for l in source.labels) or not _same_positions(source, out):
        return None
    x, y = op.inputs[source.index], op.output
    digits = dict(zip(feature_labels(x, source.labels), held, strict=True))
    for node in term.walk(out):
        if not isinstance(node, term.Move) or not isinstance(ix := node.ix, term.Radix):
            continue
        if not any(l.sort == term.FEATURE for l in (*ix.axes, *ix.outs)):
            continue
        # The instruction supplies both digit orders; matching shapes alone say nothing.
        if not all(l.sort == term.FEATURE for l in (*ix.axes, *ix.outs)):
            return None
        old = tuple(digits[l] for l in _digits(ix.axes))
        new = _digits(ix.outs)
        grouped = coordinates.regrouped(old, 0, 0, tuple(l.dim for l in new))
        if grouped is None:
            return None
        digits.update(zip(new, grouped, strict=True))
    return tuple(digits[l] for l in feature_labels(y, out.labels))


def _digits(labels):
    return tuple(d for l in labels for d in l.packed or (l,))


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
