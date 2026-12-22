"""Structural facts about contractions and reductions."""
from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import NamedTuple

from ..assumptions import CONTRACT_FORWARD_MOMENTS, CONTRACT_FORWARD_PRODUCT_LAW, ORTHOGONAL_TERMS
from ..graph import Dim, as_dims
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


def binary_product(out):
    """A binary Ein, optionally multiplied by one scalar Fac in either order."""
    if isinstance(out, term.Co) and out.fn == "mul" and out.attr is None and len(out.args) == 2:
        tensors = [x for x in out.args if not (isinstance(x, term.Fac) and not x.labels)]
        if len(tensors) != 1:
            return None
        out, = tensors
    if isinstance(out, term.Ein) and len(out.args) == 2:
        return out
    return None


class MissingLaw(NamedTuple):
    description: str


class Block(NamedTuple):
    """A Cartesian product of coordinates absent from one port, partitioned by sum law."""
    features: tuple[term.Label, ...]
    rows: tuple[term.Label, ...]
    pair: tuple[term.Label, ...]

    @property
    def labels(self):
        return self.features + self.rows + self.pair

    def missing_law(self):
        if sum(bool(group) for group in self) > 1:
            sorts = {term.FEATURE: "feature", term.KEY: "key", term.POSITION: "position"}
            axes = " and ".join(f"{sorts[l.sort]} label {l.name}" for l in self.labels)
            return MissingLaw(f"a joint sum law for {axes}")


class Roles(NamedTuple):
    """Primal and pullback reductions are the labels missing at each of the three ports."""
    left: term.Term
    right: term.Term
    over: tuple[term.Label, ...]
    query: term.Label | None = None
    key: term.Label | None = None
    coefficient: term.Term | None = None

    @property
    def attends(self):
        return self.key in self.over

    @property
    def scores(self):
        return self.query is not None and not self.attends

    def _block(self, absent):
        features, rows, pair = [], [], []
        # Only a row or pair action distinguishes positions from other free coordinates.
        positions = rows if self.attends else pair if self.scores else features
        for label in absent:
            group = features if label.sort == term.FEATURE else positions
            group.append(label)
        return Block(tuple(features), tuple(rows), tuple(pair))

    def absent(self, target, source):
        """Axes absent at target; each other occurrence is carried."""
        present = set(target.labels)
        return self._block(l for l in source.labels if l not in present)

    def blocks(self):
        return self._block(self.over), self.absent(self.left, self.right), self.absent(self.right, self.left)

    def row_action(self):
        """One weight per query and shared coordinate, broadcast over the value-only axes."""
        return self.attends and set(self.left.labels) - set(self.right.labels) == {self.query}


def row_ports(out):
    """The row law can reindex the position Gram as a key Gram only when no position remains on values."""
    ports = roles(out)
    if (ports and ports.row_action()
            and not any(l.sort == term.POSITION for l in ports.right.labels)):
        return ports
    return None


class Premises:
    """A value-comparable premise program, also usable as the kernel's solve-time method."""
    def __get__(self, instance, owner):
        return self if instance is None else MethodType(self, instance)


@dataclass(frozen=True)
class FeaturePremises(Premises):
    independent: tuple
    diagonal: bool = False

    def __call__(self, primitive, op, assumptions=None):
        """The CLT premise applies iff a complement is left, for every solve-time coherent subcount."""
        from ..primitives.base import Primitive, coherent_sum
        from ..rulelang import Flag, semantics
        own = Primitive.own_stated(primitive, op, assumptions)
        if ((self.diagonal and semantics.condition(Flag("same_inputs"), op))
                or coherent_sum(op, assumptions)):
            return own
        return own + self.independent


paired_premises = FeaturePremises((CONTRACT_FORWARD_PRODUCT_LAW, CONTRACT_FORWARD_MOMENTS), diagonal=True)
weighted_premises = FeaturePremises((ORTHOGONAL_TERMS,))


def count_matches(op, expr, labels, ports):
    from . import evidence
    code = count_program(op, expr, ports, (), labels)
    if code is None:
        return False
    quantity, _, required = code
    return evidence.proves("quantity", quantity, required)


def count_program(op, expr, ports, target, source, symbols=None):
    """Serialize shape leaves with their actual axis bindings and share subexpressions.
    Only the core interprets products and quotients or compares with the missing axes.
    """
    from . import evidence
    from functools import cache
    from .. import rulelang as r
    from ..errors import DerivationError
    from ..exponents import ONE
    from ..rulelang import semantics, vocabulary

    inputs = {x.index: {l for l in x.labels if l.sort == term.FEATURE} for x in (ports.left, ports.right)}
    features = set().union(*inputs.values())
    attributes = {}
    for label in features:
        if label.attr:
            for name, i in ((label.attr,) if isinstance(label.attr[0], str) else label.attr):
                attributes.setdefault(name, {})[i] = label
    positions = {}
    for port in (ports.left, ports.right):
        for label in port.labels:
            if label.count_source is not None:
                positions.setdefault(label.count_source.name, set()).add(label)

    def leaf_axes(node):
        match node:
            case r.Var(name=name):
                leaf = vocabulary.VARS.get(name)
                if type(leaf) is not vocabulary.Size:
                    return None
                if leaf.attribute is None:
                    return features.difference(ports.over) if leaf.port is None else inputs.get(leaf.port)
                dims = as_dims(op.attrs.get(leaf.attribute))
                group = attributes.get(leaf.attribute, {})
                if len(group) == len(dims) and all(i in group and group[i].dim == d for i, d in enumerate(dims)):
                    return set(group.values())
            case r.Item(what=what, slot=slot) if slot is not None:
                leaf = vocabulary.ITEMS.get(what)
                if type(leaf) is vocabulary.Size and leaf == vocabulary.Size():
                    return inputs.get(vocabulary.slot_index(op, slot))
            case r.Attr(name=name) if vocabulary.direct_attr(name):
                return positions.get(name)
        return None

    labels = {} if symbols is None else symbols
    leaves, instructions = [], []

    def ids(axes):
        return evidence.sequence(labels.setdefault(l, len(labels)) for l in axes)

    @cache
    def emit(node):
        match node:
            case r.Need(e=body):
                return emit(body)
            case r.Sub(a=a, b=b):
                whole, part = emit(a), emit(b)
                if whole is None or part is None:
                    return None
                instruction = f"quotient {whole} {part}"
            case r.Sum(parts=parts) if parts:
                refs = tuple(map(emit, parts))
                if None in refs:
                    return None
                instruction = "product " + evidence.sequence(refs)
            case r.If(cond=cond, then=yes, orelse=no):
                choice = semantics.shape_condition(cond, op)
                return None if choice is None else emit(yes if choice else no)
            case _:
                group = leaf_axes(node)
                if group is None or any(l.count is None and l.dim is None for l in group):
                    return None
                if semantics.quantity(node, op) != sum((l.terms for l in group), ONE):
                    return None
                instruction = f"leaf {len(leaves)}"
                leaves.append(ids(group))
        instructions.append(instruction)
        return len(instructions) - 1

    try:
        if emit(expr) is None:
            return None
    except (DerivationError, ValueError):
        return None
    return evidence.sequence(leaves) + " " + evidence.sequence(instructions), ids(target), ids(source)


def roles(out):
    """Optional evidence for readers that do not require a contraction."""
    result = resolve_roles(out)
    return result if isinstance(result, Roles) else None


@fact
def resolve_roles(out) -> Roles | MissingLaw:
    a, b = out.args
    over = summed(out)
    if isinstance(a, term.Param):
        a, b = b, a
    if isinstance(b, term.Param):
        return Roles(a, b, over)
    left, right = set(a.labels), set(b.labels)
    for label in over:
        if label not in left or label not in right:
            return MissingLaw(f"a one-sided sum law for label {label.name}")
    for label in out.labels:
        if label not in left and label not in right:
            return MissingLaw(f"a broadcast law for new output label {label.name}")

    query = key = None
    exclusive = left ^ right
    for label in dict.fromkeys((*a.labels, *b.labels)):
        if label.sort == term.KEY:
            if key is not None:
                return MissingLaw(f"a sum law for multiple key labels {key.name} and {label.name}")
            key = label
        elif label.sort == term.POSITION:
            if label in over:
                return MissingLaw(f"a sum law for summed position label {label.name}")
            if label in exclusive:
                if query is not None:
                    return MissingLaw(f"an adjoint sum law for multiple query labels {query.name} and {label.name}")
                query = label
        elif label.sort == term.BATCH:
            if label in over:
                return MissingLaw(f"a sum law for summed batch label {label.name}")
            if label in exclusive:
                return MissingLaw(f"an adjoint sum law for exclusive batch label {label.name}")
        elif label.sort != term.FEATURE:
            return MissingLaw(f"a block law for label {label.name} of sort {label.sort}")

    # Label incidence determines the coefficient edge before choosing a storage order.
    # A query-only factor crossed with a key-only factor is symmetric: neither is a weight.
    if query is not None:
        if key is None:
            return MissingLaw(f"an adjoint sum law for query label {query.name} without a key")
        row = a if query in left else b
        coefficient = row if key in over else None
        first = row
    elif key is not None:
        if key in over:
            return MissingLaw(f"a sum law for key label {key.name} without a query")
        first = coefficient = b if key in left else a
    else:
        # A scalar coefficient has no free coordinates. Otherwise the result declares
        # target coordinates before the value coordinates of the linear combination.
        target = next((l for l in out.labels if l in exclusive), None)
        first = coefficient = b if right < left or (left - right and target in right) else a
    if first is not a:
        a, b, left, right = b, a, right, left
    if key is not None and (key not in right or (key in left) != (key in over)):
        placement = "on both operands" if key in right else "only on the query operand"
        return MissingLaw(f"a pair law for key label {key.name} retained {placement}")
    ports = Roles(a, b, over, query, key, coefficient)
    for block in ports.blocks():
        if missing := block.missing_law():
            return missing
    return ports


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
    out = binary_product(defn.out)
    if out is None or not all(isinstance(a, term.Input) for a in out.args):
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
        if not ports.row_action():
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
