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
        return (("forward",) if self.unchanged else ()) + (("grad",) if self.transpose else ()) + ("delta",)


@lru_cache(maxsize=256)
def _query(steps):
    return tuple(s == "true" for s in core.ask(" ".join(("transport", *steps))).split())


@fact
def _path(defn):
    """Encode local maps with a uniform inverse multiplicity. Selections, windows and fills lack that contract."""
    if defn is None:
        return None
    t = defn.out
    steps = []
    while not isinstance(t, term.Input):
        match t:
            case term.Stop(arg=x):
                step = "stop"
            case term.Fold(step=x, stream=start) if t is defn.out and x is start and t.labels == x.labels:
                step = "start"
            case term.Fold(step=term.Input() as x, stream=term.Input()) if t is defn.out and t.labels == x.labels:
                step = "replace"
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
    return t, tuple(steps)


def image(defn):
    if not core.available() or (path := _path(defn)) is None:
        return None
    source, steps = path
    return Image(source, *_query(steps))


def values(defn):
    # This walk is used to *find* obligations (e.g. depth of mapped streams), not just discharge them.
    # Without Lean retain the literal aliases in the kernel syntax, never a gradient or cancellation fact.
    if not core.available():
        path = _path(defn)
        if path is None:
            return ()
        source, steps = path
        aliases = {"start", "replace", "unit", "radix", "identity", "stop"}
        return (source.index,) if all(s in aliases for s in steps) else ()
    view = image(defn)
    return () if view is None else view.values()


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
    held_by_label = dict(zip(feature_labels(x, source.labels), held, strict=True))
    for node in term.walk(out):
        if not isinstance(node, term.Move) or not isinstance(ix := node.ix, term.Radix):
            continue
        if not any(l.sort == term.FEATURE for l in (*ix.axes, *ix.outs)):
            continue
        # The instruction supplies both digit orders; matching shapes alone say nothing.
        if not all(l.sort == term.FEATURE for l in (*ix.axes, *ix.outs)):
            return None
        old = tuple(held_by_label[l] for l in digits(ix.axes))
        new = digits(ix.outs)
        grouped = coordinates.regrouped(old, 0, 0, tuple(l.dim for l in new))
        if grouped is None:
            return None
        held_by_label.update(zip(new, grouped, strict=True))
    return tuple(held_by_label[l] for l in feature_labels(y, out.labels))


def digits(labels):
    return tuple(d for l in labels for d in l.packed or (l,))


@fact
def parts(defn):
    """The operand in each disjoint Cat part, including a broadcast over leading axes."""
    if defn is None or not isinstance(out := defn.out, term.Move) or not isinstance(out.ix, term.Cat):
        return ()
    owners = {}
    for node in term.walk(out):
        if isinstance(node, term.Input):
            owners[node] = node.index
        elif (isinstance(node, term.Move) and isinstance(node.ix, (term.Mod, term.Bc, term.Drop))
              and len(node.args) == 1 and node.args[0] in owners):
            owners[node] = owners[node.args[0]]
    return tuple(owners[a] for a in out.args) if all(a in owners for a in out.args) else ()


@lru_cache(maxsize=128)
def _separate(n, slots):
    return core.ask(" ".join(map(str, ("separate", n, len(slots), *slots)))) == "true"


def joins(op, defn):
    slots = parts(defn)
    return bool(slots) and core.available() and _separate(len(op.inputs), slots)
