"""Init dependence at each use, not a certificate of independence.

May sets are for *adding* requirements. They are never evidence for a cancellation,
a fixed sum, attainment, a conditional law or propagation of a Gram. An exact count
reader must require the relevant site, not substitute a different reduction.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

from .. import core
from ..errors import DerivationError
from ..exponents import Mono
from ..graph import Op
from . import term
from .memo import dependent, term_for


@dataclass(frozen=True)
class Mixture:
    axis: term.Label
    value: int
    weight: int
    logits: int  # node, not an input index: includes any bias, mask or movement


@dataclass(frozen=True)
class Site:
    node: term.Term
    children: tuple[int, ...]
    ports: tuple[int, ...]
    resources: tuple[term.Term, ...]
    over: tuple[term.Label, ...]
    feature: bool
    position: bool
    layers: Mono | None
    memory: Mono | None
    mixture: Mixture | None


@dataclass(frozen=True)
class Coverage:
    """The port numbers index op.inputs, even when two ports name the same Tensor."""
    pairs: tuple[tuple[int, int], ...]
    along: tuple[tuple[int, int], ...]
    layers: tuple[int, ...]
    across: tuple[tuple[int, int], ...]
    means: tuple[int, ...]
    _sites: tuple[Site, ...]
    refusal: str | None = None

    def require_row(self, index: int) -> Mixture:
        """Local identity conditional on the row execution domain, not a visibility proof."""
        row = self.require()[index].mixture
        if row is None:
            raise DerivationError("unverified normalising axis at the requested reduction")
        return row

    def row_count(self, index: int) -> Mono:
        """Declared growth, not a claim that the finite extent is this monomial."""
        lab = self.require_row(index).axis
        if lab.count is None and lab.dim is None:
            raise DerivationError("normalising axis has no declared count")
        return lab.terms

    @property
    def uncorrelated(self):
        return self.along

    def require(self) -> tuple[Site, ...]:
        """A missing program is not an empty list of reductions."""
        if self.refusal is not None:
            raise DerivationError(self.refusal)
        return self._sites


def _top(op, why):
    ports = tuple(range(len(op.inputs)))
    pairs = tuple(combinations(ports, 2))
    axes = tuple((i, j) for i, t in enumerate(op.inputs) for j in range(len(t.dims)))
    return Coverage(pairs, axes, ports, pairs, ports, (), why)


def _ids(xs):
    items = tuple(map(str, xs))
    return " ".join((str(len(items)), *items))


@dataclass(frozen=True)
class Wire:
    text: str
    nodes: tuple[term.Term, ...]
    labels: tuple[term.Label, ...]
    resources: tuple[term.Term, ...]
    children: tuple[tuple[int, ...], ...]


def encode(op: Op, definition: term.Defn) -> Wire:
    """Term node wire, retaining auxiliary edges and abstracting coordinate movements
    by arbitrary functions of all arguments. No dependence on the op's kind or attrs."""
    # Even unused state/argument binders occupy their ordered Rec slots.
    order = {}
    for x in term.walk(definition.out, auxiliary=True):
        if isinstance(x, term.Rec):
            order.update(dict.fromkeys((x.state, *x.at)))
        order[x] = None
    nodes = tuple(order)
    index = {x: i for i, x in enumerate(nodes)}
    labels = {}
    resources = []
    children = []

    def label(l):
        return labels.setdefault(l, len(labels))

    def instruction(x):
        ls = _ids(map(label, x.labels))
        if isinstance(x, term.Input):
            return f"in {x.index} {ls}"
        if isinstance(x, term.Co):
            return f"co {ls} {core._name(x.fn)} {_ids(map(index.get, x.args))}"
        if isinstance(x, term.Ein):
            return f"ein {ls} {_ids(map(index.get, x.args))}"
        if isinstance(x, term.Red):
            tag = "sum" if x.how == "sum" else "red"
            return f"{tag} {ls} {_ids(map(label, x.over))} {index[x.arg]}"
        if isinstance(x, term.Stop):
            return f"stop {ls} {index[x.arg]}"
        if isinstance(x, term.Sel):
            return f"sel {ls} {label(x.along)} {index[x.arg]}"
        if isinstance(x, term.Fold):
            return f"fold {ls} {index[x.step]} {index[x.stream]}"
        if isinstance(x, term.Slot):
            return f"slot {ls}"
        if isinstance(x, term.Rec):
            args = _ids(map(index.get, x.args))
            slots = _ids(map(index.get, x.at))
            return f"rec {ls} {args} {index[x.state]} {slots} {index[x.next]} {index[x.out]}"
        return f"opaque {ls} {_ids(index[a] for a in term.children(x))}"

    records = []
    for x in nodes:
        edges = tuple(index[a] for a in term.children(x, auxiliary=True))
        auxiliary = edges[len(term.children(x)):]
        if isinstance(x, term.Rec):
            edges = tuple(index[a] for a in (*x.args, x.state, x.next, x.out, *x.at))
        children.append(edges)
        keys = ()
        if isinstance(x, (term.Param, term.Draw, term.Buf, term.Const, term.Fac)):
            keys = (len(op.inputs) + len(resources),)
            resources.append(x)
        records.append(f"{instruction(x)} {_value(x)} {_ids(keys)} {_ids(auxiliary)}")
    features = _ids(int(l.sort == term.FEATURE) for l in labels)
    coherence = str(int(definition.coherence is not None))
    text = " ".join(("reads.coverage", str(len(op.inputs)), str(len(op.inputs) + len(resources)),
                     coherence, features, str(len(nodes)), *records, str(index[definition.out])))
    return Wire(text, nodes, tuple(labels), tuple(resources), tuple(children))


def _value(x):
    if isinstance(x, term.Red) and x.groups == 1 and x.first is None and x.how in ("max", "mean", "sum"):
        return x.how
    return "_"


def _numbers(s):
    return tuple(map(int, s.split(","))) if s else ()


def _bits(mask):
    for i, byte in enumerate(mask.to_bytes((mask.bit_length() + 7) // 8, "little")):
        while byte:
            bit = byte & -byte
            yield 8 * i + bit.bit_length() - 1
            byte ^= bit


def _decode(op, definition, wire, reply):
    try:
        return _unpack(op, definition, wire, reply)
    except (ValueError, IndexError, AttributeError, KeyError, OverflowError) as error:
        raise core.CoreError("invalid meet coverage reply") from error


def _unpack(op, definition, wire, reply):
    pair_text, across_text, masks, records = reply.split("|")
    pairs = tuple(_numbers(x) for x in pair_text.split())
    across = tuple(_numbers(x) for x in across_text.split())
    feature, layer, position = _numbers(masks)
    sites = []
    flags = {"0": False, "1": True}

    def inputs(mask):
        return tuple(i for i in _bits(mask) if i < len(op.inputs))

    for node, edges, record in zip(wire.nodes, wire.children, records.split(), strict=True):
        bits, f, p, loop, row, over = record.split(":")
        loop = {"-": None, "L": "layers", "M": "memory", "E": "coherence"}[loop]
        mask = int(bits)
        ports = inputs(mask)
        resources = tuple(wire.resources[j] for j in _bits(mask >> len(op.inputs)))
        mixture = None
        if row != "-":
            axis, v, w, z = _numbers(row)
            mixture = Mixture(wire.labels[axis], v, w, z)
        memory = layers = None
        if loop == "coherence":
            memory = definition.coherence
        elif loop == "memory":
            memory = node.memory
        elif loop == "layers":
            layers = node.count
        sites.append(Site(node, edges, ports, resources, tuple(wire.labels[i] for i in _numbers(over)),
                          flags[f], flags[p], layers, memory, mixture))
    along = tuple((i, j) for i in inputs(feature) for j in range(len(op.inputs[i].dims)))
    return Coverage(pairs, along, inputs(layer), across, inputs(position), tuple(sites))


@dependent
def _read(op, definition, ask):
    wire = encode(op, definition)
    reply = ask(wire.text)
    if reply == "?":
        return _top(op, "unsupported meet coverage program")
    return _decode(op, definition, wire, reply)


def read(op: Op, ask: Callable[[str], str]) -> Coverage:
    """The integration owner supplies the registered query. Gate before the memo."""
    from ..primitives import of
    if not core.available():
        return _top(op, core.UNAVAILABLE.name)
    definition = term_for(of(op), op)
    if definition is None:
        return _top(op, "missing definition for meet coverage")
    return _read(op, definition, ask)
