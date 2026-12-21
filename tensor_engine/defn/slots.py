"""Wire for Core/Slots. Registry contracts are per instruction; shape/count names are local integers."""
from dataclasses import dataclass
from functools import lru_cache

from .. import core
from ..activations import ACTIVATIONS
from . import scalar, term
from .memo import dependent, term_for
from .scalar import _list

CLAIMS = ("NORM_SIGN_EQUIVARIANT",)


@dataclass(frozen=True)
class Facts:
    linear: tuple = ()
    odd: tuple = ()
    even: tuple = ()
    joint: bool = False
    adds: bool = False
    score: bool | None = False
    swap: bool = False
    plain: bool = False
    shift: bool = False
    keeps: bool = False
    own: bool = False
    activation: bool = False
    raw_shift: bool = False
    gates: tuple = ()
    pairs: tuple = ()
    radial: tuple = ()


def _unknown(op):
    """Absence of a gate is a claim. Retain every possible modulation and refuse score clipping."""
    from ..primitives.base import PARAM
    inputs = tuple(range(len(op.inputs)))
    factors = inputs if op.param is None else (*inputs, PARAM)
    return Facts(score=None, gates=inputs if op.param else (),
                 pairs=tuple((i, j) for i in inputs for j in factors if i != j))


@lru_cache(maxsize=16384)
def _reply(request):
    from ..primitives.base import PARAM
    degrees, flags, gates, pairs, radial = core.ask(request).split("|")
    if len(flags) != 10:
        raise core.CoreError("unexpected slot flags; rebuild the verified core")
    slots = (*range(len(degrees) - 1), PARAM)

    def matching(chars):
        return tuple(i for i, d in zip(slots, degrees) if d in chars)

    def indices(text):
        return tuple(map(int, text.split(","))) if text else ()

    edges = sorted(tuple(map(int, pair.split(":"))) for pair in pairs.split(",") if pair)
    return Facts(matching("l"), matching("lo"), matching("e"), *(b == "1" for b in flags), tuple(sorted(indices(gates))),
                 tuple((slots[i], slots[j]) for i, j in edges), indices(radial))


def _contract(t):
    if isinstance(t, term.Co) and t.fn.partition("@")[0] in ACTIVATIONS and scalar._function(t) != "?":
        a = ACTIVATIONS[t.fn]
        return int(a.odd), int(a.monotone), int(a.one_signed)
    return 0, 0, 0


def _wire(op, out, dims):
    from ..claims import NORM_SIGN_EQUIVARIANT
    nodes, wire, labels = scalar.program(op, term.Defn(out))
    # An embedding reads ids even when its input is produced upstream, not a one-hot graph leaf.
    ids = [t.index for t in nodes if isinstance(t, term.Input) and "embedding" in op.attrs]
    acts = " ".join(str(bit) for t in nodes for bit in _contract(t))
    axes = [_list(i for l, i in labels.items() if l.sort == sort)
            for sort in (term.FEATURE, term.KEY, term.POSITION)]
    single = _list(i for l, i in labels.items() if getattr(l.extent, "extent", l.extent) == 1)
    factors = _list(i for i, t in enumerate(nodes) if isinstance(t, term.Fac))
    predicates = _list(i for i, t in enumerate(nodes) if isinstance(t, term.Pred))
    cats = _list(f"{i} {labels[t.ix.out]}" for i, t in enumerate(nodes)
                 if isinstance(t, term.Move) and isinstance(t.ix, term.Cat))
    counts, shapes = {}, {}
    sizes = _list(dims.setdefault(l.dim, len(dims) + 1) if l.dim else 0 for l in labels)
    named = _list(counts.setdefault(l.count, len(counts)) for l in labels)
    bounded = _list(i for l, i in labels.items() if l.attr or l.extent not in (None, "infer"))
    pairs = op.own_pairs
    own = _list(counts.setdefault(c, len(counts)) for c in (() if pairs is None else (pairs.keys, pairs.queries)))
    inputs = _list(shapes.setdefault(x.dims, len(shapes)) for x in op.inputs)
    laws = []
    for kind in ("rms", "l2"):
        if f"{kind}_sign_equivariant" in NORM_SIGN_EQUIVARIANT.facts:
            laws.append("1")
        else:
            laws.append("0")
    view = "parameter_map" in op.attrs
    return " ".join([wire, str(int(op.value_mapped)), str(int(view)), _list(ids), acts, *axes, single,
                     factors, predicates, cats, sizes, named,
                     bounded, own, inputs, *laws])


@dependent
def read(op, out):
    if out is None or not core.available():
        return _unknown(op)
    wire = _wire(op, out, {})
    return _reply(f"slots {wire} 0")


def facts(prim, op):
    if not core.available():
        return _unknown(op)
    definition = term_for(prim, op)
    return read(op, definition.out if definition else None)


def equivariant(prim, op):
    axes = facts(prim, op).radial
    if not axes:
        return frozenset()
    _, _, labels = scalar.program(op, term_for(prim, op))
    ordered = tuple(labels)
    return frozenset(ordered[i].dim for i in axes)


def coherence(prim, op, own):
    result = facts(prim, op)
    if (result.own if own else result.keeps):
        return None
    if result.shift:
        return f"{op.output.name} feeds a trained matrix and has no sign rule"
    if result.activation:
        fn = term_for(prim, op).out.fn.partition("@")[0]
        if not result.keeps:
            return f"{fn} is not monotone"
        return f"{fn} feeds a trained matrix and can change sign"
    return f"{prim.kind} has no sign rule"


def permits(graph, op):
    """Encode all direct readers, with the same dimension numbering as the producer."""
    from ..primitives import of
    if not core.available():
        return False
    dims, readers = {}, []
    definition = term_for(of(op), op)
    if definition is None:
        return False
    wire = _wire(op, definition.out, dims)
    for r in graph.ops:
        if op.output not in r.inputs:
            continue
        decl = term_for(of(r), r)
        if decl is None:
            return False
        p = r.param
        properties = (p is not None and p.tied, p is not None and p.pretrained is not None,
                      "parameter_map" in r.attrs)
        body = _wire(r, decl.out, dims)
        readers.append(" ".join([body, *(str(int(b)) for b in properties)]))
    return _reply(f"slots {wire} {_list(readers)}").swap
