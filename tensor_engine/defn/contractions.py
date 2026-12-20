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


class Roles(NamedTuple):
    """Orient the two ports by incidence, independently of storage order."""
    left: term.Term
    right: term.Term
    over: tuple[term.Label, ...]
    query: term.Label | None = None
    key: term.Label | None = None

    @property
    def attends(self):
        return self.key in self.over

    @property
    def scores(self):
        return self.query is not None and not self.attends


@fact
def roles(out):
    a, b = out.args
    over = summed(out)
    if isinstance(a, term.Param):
        a, b = b, a
    if isinstance(b, term.Param):
        return Roles(a, b, over)
    left, right = set(a.labels), set(b.labels)
    if (not set(over) <= left & right or not set(out.labels) <= left | right
            or any(l.sort not in (term.BATCH, term.POSITION, term.KEY, term.FEATURE) for l in left | right)):
        return None
    exclusive = left ^ right
    keys = [l for l in left | right if l.sort == term.KEY]
    queries = [l for l in exclusive if l.sort == term.POSITION]
    if len(keys) > 1 or len(queries) > 1:
        return None
    key = next(iter(keys), None)
    if queries:
        # A query varies only on the coefficient side. The key varies on
        # both sides at a key sum, on the opposite side at a score.
        query, = queries
        if query in right:
            a, b, left, right = b, a, right, left
        if key not in right or left - right != {query}:
            return None
        if key in over:
            if len(over) != 1 or any(l.sort != term.FEATURE for l in right - left):
                return None
        elif right - left != {key} or any(l.sort != term.FEATURE for l in over):
            return None
        return Roles(a, b, over, query, key)
    # A mixture may carry a key on the values only. Otherwise the output
    # orders coefficient targets before the values' free features.
    if key in left & right or any(l.sort != term.FEATURE for l in (*over, *exclusive) if l != key):
        return None
    first = next((l for l in out.labels if l in exclusive), None)
    if key in left or key is None and (right < left or left - right and first in right):
        a, b = b, a
    return Roles(a, b, over, key=key)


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
    ports = roles(out)
    if ports is None or ports.query is None:
        query = next((l for l in out.labels if l.sort == term.POSITION), None)
        keys = [l for l in out.labels if l.sort == term.KEY]
        if query is None or len(keys) != 1:
            return Pairs()
        return Pairs(carried=tuple(x.index for x in out.args if query in x.labels and keys[0] in x.labels))
    a, b = ports.left, ports.right
    shared = tuple(l.dim for l in a.labels if l.sort == term.FEATURE and l in b.labels and l in out.labels)
    if ports.attends:
        if scaled:
            return Pairs()
        return Pairs(weights=(a.index, b.index), heads=((b.index, shared),) if shared else ())
    return Pairs(scores=True, heads=tuple((x.index, shared) for x in out.args) if shared else ())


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
