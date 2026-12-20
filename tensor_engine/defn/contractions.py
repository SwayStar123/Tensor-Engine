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
    """Primal and pullback reductions are the labels missing at each of the three ports."""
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

    def reductions(self):
        left, right = set(self.left.labels), set(self.right.labels)
        return self.over, tuple(right - left), tuple(left - right)

    def sums(self):
        """One count per homogeneous block. No free labels means a feature product of size one."""
        counts = []
        for block in self.reductions():
            # A key broadcast over a per-position coefficient joins its free feature count.
            sorts = {l.sort for l in block if self.query is not None or l != self.key}
            if len(sorts) > 1:
                return None
            counts.append(next(iter(sorts), term.FEATURE))
        return tuple(counts)

    def ordered_weights(self, out):
        """The overlap wire reads query and key after batch. Dropping each from
        the expanded product must reproduce the result and value axes respectively."""
        expanded = tuple(l for axis in out.labels for l in (
            (axis, self.key) if axis == self.query else (axis,)))
        return (expanded and expanded[0].sort == term.BATCH and expanded[1:3] == (self.query, self.key)
                and all(l.sort in (term.FEATURE, term.POSITION) for l in expanded[3:])
                and self.left.labels == expanded[:len(self.left.labels)]
                and self.right.labels == tuple(l for l in expanded if l != self.query))


def count_matches(op, expr, labels, ports):
    """Read shape-only count expressions as sets of axis occurrences. Products join
    disjoint blocks; quotients drop a sub-block. Equal growth never identifies two axes."""
    from functools import cache
    from .. import rulelang as r
    from ..errors import DerivationError
    from ..exponents import ONE
    from ..primitives import softmax
    from ..rulelang import semantics, vocabulary

    inputs = {x.index: {l for l in x.labels if l.sort == term.FEATURE} for x in (ports.left, ports.right)}
    features = set().union(*inputs.values())
    # Shape leaves in rulelang.vocabulary. Empty target blocks have no label carrying their attribute.
    blocks = {"input_size": inputs.get(r.X.index), "output_size": features.difference(ports.over),
              "targets_size": set()}
    for l in features:
        if l.attr:
            for name, _ in ((l.attr,) if isinstance(l.attr[0], str) else l.attr):
                blocks.setdefault(name + "_size", set()).add(l)
    left, right = set(ports.left.labels), set(ports.right.labels)
    positions = {softmax.VISIBLE.e.name: {l for l in left | right if l.sort == term.KEY},
                 softmax.ATTENDING.e.name: {l for l in left ^ right if l.sort == term.POSITION}}

    @cache
    def axes(node):
        match node:
            case r.Var(name=name):
                return blocks.get(name)
            case r.Item(what="size", slot=slot) if slot is not None:
                return inputs.get(vocabulary.slot_index(op, slot))
            case r.Attr(name=name):
                return positions.get(name)
            case r.Need(e=body):
                return axes(body)
            case r.Sub(a=a, b=b):
                whole, part = axes(a), axes(b)
                if whole is not None and part is not None and part <= whole:
                    return whole - part
            case r.Sum(parts=parts):
                result = set()
                for part in parts:
                    group = axes(part)
                    if group is None or group & result:
                        return None
                    result.update(group)
                return result
            case r.If(cond=cond, then=yes, orelse=no):
                # Presence of a count is a shape fact; execution-dependent flags are not.
                if isinstance(cond, r.Absent) and isinstance(cond.e, r.Attr) and cond.e.name in positions:
                    return axes(yes if semantics.condition(cond, op) else no)
        return None

    try:
        return (axes(expr) == set(labels) and all(l.count is not None or l.dim is not None for l in labels)
                and semantics.quantity(expr, op) == sum((l.terms for l in labels), ONE))
    except (AttributeError, DerivationError, IndexError, KeyError, TypeError, ValueError):
        return False


@fact
def roles(out):
    a, b = out.args
    over = summed(out)
    if isinstance(a, term.Param):
        a, b = b, a
    if isinstance(b, term.Param):
        return Roles(a, b, over)
    left, right = set(a.labels), set(b.labels)
    if not set(over) <= left & right or not set(out.labels) <= left | right:
        return None

    query = key = None
    exclusive = left ^ right
    for label in left | right:
        if label.sort == term.KEY:
            if key is not None:
                return None
            key = label
        elif label.sort == term.POSITION:
            if label in over:
                return None
            if label in exclusive:
                if query is not None:
                    return None
                query = label
        elif label.sort == term.BATCH:
            if label in exclusive or label in over:
                return None
        elif label.sort != term.FEATURE:
            return None

    # Only one port varies over queries, the other supplies keys. In a pure feature
    # product orient the empty free side first, then use the target order of the result.
    if query is not None:
        if key is None:
            return None
        swap = query in right
    elif key is not None:
        swap = key in left
    else:
        first = next((l for l in out.labels if l in exclusive), None)
        swap = right < left or (bool(left - right) and first in right)
    if swap:
        a, b, left, right = b, a, right, left
    if key is not None and (key not in right or (key in left) != (key in over)):
        return None
    if key in over and query is None:
        return None
    ports = Roles(a, b, over, query, key)
    return ports if ports.sums() is not None else None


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
        if scaled or not ports.ordered_weights(out):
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
