"""Structural facts about contractions and reductions."""
from __future__ import annotations

from typing import NamedTuple

from ..graph import Dim
from . import term
from .memo import fact


def contracts(t: term.Term) -> bool:
    return isinstance(t, (term.Red, term.Rec)) or isinstance(t, term.Ein) and bool(summed(t))


def has_exponential(nodes) -> bool:
    """Whether any of the terms (`term.walk`) is an exponential."""
    return any(isinstance(t, term.Co) and t.fn == "exp" for t in nodes)


def fold_sum(fold: term.Fold) -> bool:
    """A repeated write adds to the incoming state or its transport, possibly before normalising."""
    from .structure import projection
    step = fold.step
    if step is fold.stream:
        return False
    if square := projection(step):
        step = square.arg.args[0]
    return (isinstance(step, term.Co) and step.fn in ("add", "sub")
            and any(fold.stream in term.walk(a) for a in step.args))


def stream_horizon(fold: term.Fold) -> bool:
    """A stream input denotes the state at a typical layer, even at its start or after a separate map."""
    return isinstance(fold.stream, term.Input) and (
        fold.step is fold.stream or fold.stream not in term.walk(fold.step))


def tap_counts(defn: term.Defn):
    """A window contracted with a tap parameter supplies the taps claim's count."""
    from ..crossover import BaseCount
    for t in term.walk(defn.out):
        if not isinstance(t, term.Ein):
            continue
        for a in t.args:
            if isinstance(a, term.Move) and isinstance(a.ix, term.Aff):
                tap = a.ix.tap
                if (tap is not None and tap not in t.labels and isinstance(a.ix.kernel, Dim)
                        and any(isinstance(w, term.Param) and tap in w.labels for w in t.args)):
                    k = a.ix.kernel
                    yield BaseCount("taps", f"taps {k.name}", k.size, k.base_size)


def gram(query: term.Label, key: term.Label, free: tuple, over: tuple, batch: term.Label = term.B):
    """The labels (q, k, scores) of inner products over ``over`` of every (query, key) pair of positions,
    q[b,q,*free,*over] k[b,k,*free,*over] -> s[b,q,k,*free] (`Contract.defn`)."""
    return (batch, query, *free, *over), (batch, key, *free, *over), (batch, query, key, *free)


def summed(t):
    """The axes bound by a reduction or contraction; a packed feature axis binds its factors (`term.bind_axes`)."""
    if isinstance(t, term.Red):
        return tuple(_unpacked(t.over))
    kept = set(_unpacked(t.labels))
    return tuple(dict.fromkeys(lab for a in t.args for lab in _unpacked(a.labels) if lab not in kept))


def _unpacked(labels):
    return (u for lab in labels for u in lab.packed or (lab,))


def centred_source(square):
    """The source of a squared deviation from the mean on the same groups."""
    match square.arg.args[0]:
        case term.Co(fn="sub", args=(x, term.Red(how="mean") as mean)) if (
                mean.arg is x and mean.over == square.over and mean.groups == square.groups):
            return x
    return None


def mixture_axis(out):
    """An axis contracted against weights normalised over it."""
    if isinstance(out, term.Red) and out.how in ("mean", "sum"):
        args = out.arg.args if isinstance(out.arg, term.Co) and out.arg.fn == "mul" else (out.arg,)
    elif isinstance(out, term.Ein):
        args = out.args
    else:
        return None
    over = summed(out)
    if len(over) == 1 and over[0].sort == term.ENTRIES:
        for a in args:
            if isinstance(a, term.Co) and a.fn == "div":
                numerator, total = a.args
                if (isinstance(total, term.Red) and total.how == "sum" and total.arg is numerator
                        and total.over == over):
                    return over[0]
    return None


class Pairs(NamedTuple):
    scores: bool = False
    weights: tuple = ()
    heads: tuple = ()
    carried: tuple = ()


@fact
def pairs(defn):
    """Distinguish forming pairs, summing over keys, and mixing features at retained pairs."""
    if defn is None:
        return Pairs()
    out = defn.out
    scaled = isinstance(out, term.Co) and out.fn == "mul" and isinstance(out.args[-1], term.Fac)
    if scaled:
        out = out.args[0]
    if not isinstance(out, term.Ein) or len(out.args) != 2 or not all(isinstance(a, term.Input) for a in out.args):
        return Pairs()
    a, b = out.args
    shared = tuple(l.dim for l in a.labels if l.sort == term.FEATURE and l in b.labels and l in out.labels)
    keys = {k for k in (*a.labels, *b.labels) if k.sort == term.KEY}
    if len(keys) != 1:
        return Pairs()
    k, = keys
    if k not in out.labels:
        from .key_sum import over_keys
        if not scaled and over_keys(out, a, b, secondary=True):
            return Pairs(weights=(a.index, b.index), heads=((b.index, shared),) if shared else ())
        return Pairs()
    query = next((q for q in out.labels if q.sort == term.POSITION), None)
    if query is None:
        return Pairs()
    if (query in a.labels and k not in a.labels and k in b.labels and query not in b.labels
            and tuple(l for l in a.labels if l != query) == tuple(l for l in b.labels if l != k)):
        return Pairs(scores=True, heads=tuple((x.index, shared) for x in out.args) if shared else ())
    return Pairs(carried=tuple(x.index for x in out.args if query in x.labels and k in x.labels))


def contracts_joined_axis(op, readers) -> bool:
    """Whether every reader of the feature concat ``op`` contracts its joined axis against a weight (its axis links,
    `Primitive.axis_links`, tie that axis to a parameter's and to no output axis), whose random and grown parts mix the
    rows: a reader passing it through leaves each part's slice to the downstream rows' gradients."""
    from ..errors import DerivationError
    from ..primitives import of
    from .memo import term_for
    out = term_for(of(op), op).out
    features = [l for l in out.labels if l.sort == term.FEATURE]
    joined = features.index(out.ix.out)
    from . import evidence
    ports = []
    for r in readers:
        try:
            groups = of(r).axis_links(r)
        except DerivationError:
            return False
        for i, t in enumerate(r.inputs):
            if t is op.output:
                ports.append(evidence.sequence({"param": 1, "out": 2}.get(slot[0], 0)
                                               for group in groups if ("in", i, joined) in group for slot in group))
    return evidence.proves("contracted", evidence.sequence(ports))
