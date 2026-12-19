"""Structural read cylinders on a labelled term. A live path is not a guaranteed active read."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .. import core
from ..errors import UnlinkedAxes
from ..graph import Dim, Op
from ..index_maps import IndexMap, Map, unknown
from ..physical_layout import expanded
from . import memo, reads, term


@dataclass(frozen=True)
class Port:
    """Fixed digits equal the output's; earlier digits are at most the output's."""
    fixed: tuple[term.Label, ...] = ()
    earlier: tuple[term.Label, ...] = ()
    local: frozenset[Dim] = frozenset()


@dataclass(frozen=True)
class Image:
    index_map: IndexMap
    inputs: tuple[Port, ...]
    groups: tuple[tuple, ...] | None = None
    keeps_entries: bool | None = None
    product: tuple[int, int] | None = None

    def local_along(self, dim, index):
        return True if dim in self.inputs[index].local else None


def _top(op):
    # indexed is a MAY in solve._unplaced_tables: never exempt a parameter.
    return Image(replace(unknown(op), indexed=op.param is not None), (Port(),) * len(op.inputs))


def _list(items):
    items = tuple(items)
    return " ".join(map(str, (len(items), *items)))


def _layout(t):
    return _list("b" if axis == "batch" else "f" + core._name(axis.name) if isinstance(axis, Dim) else "p"
                 for axis in expanded(t.physical_layout or ()))


@dataclass(frozen=True, eq=False)
class _Port:
    """Only slot observations. The shared encoder needn't chase upstream readers or assume plain keys."""
    dims: tuple
    producer: None = None


@memo.dependent
def _program(op, defn):
    nodes = term.walk(defn.out, auxiliary=True)
    # The current valued wire cannot represent these instructions faithfully.
    for t in nodes:
        if any(l == term.UNPLACED or l.sort == term.STORAGE for l in t.labels):
            return None
        if isinstance(t, term.Rec) and t.reverse or isinstance(t, term.Input) and t.one_hot:
            return None
    aux = sum(isinstance(t, term.Red) and t.first is not None
              or isinstance(t, term.Param) and t.differential is not None for t in nodes)
    ports = tuple(_Port(x.dims) for x in op.inputs)
    wire, labels = reads.valued(Op(op.kind, ports, op.output), defn, "read.image")
    return f"{wire} {aux}", labels, nodes


def _attributes(labels):
    for i, lab in enumerate(labels):
        if lab.attr:
            attrs = (lab.attr,) if isinstance(lab.attr[0], str) else lab.attr
            for attr in attrs:
                yield i, ("attr", *attr)


def _ids(tokens):
    return tuple(int(next(tokens)) for _ in range(int(next(tokens))))


def _groups(tokens, attrs):
    if next(tokens) == "_":
        return None
    src, dst = _ids(tokens), _ids(tokens)
    groups = {}
    for j, lab in enumerate(dst):
        groups[lab] = [("out", j)]
    for j, lab in enumerate(src):
        groups.setdefault(lab, []).append(("in", 0, j))
    for _ in range(int(next(tokens))):
        lab, slot = int(next(tokens)), int(next(tokens))
        groups.setdefault(lab, []).append(attrs[slot][1])
    return tuple(tuple(g) for g in groups.values() if len(g) > 1)


@memo.dependent
def _read(op, defn):
    program = _program(op, defn)
    if program is None:
        return _top(op)
    wire, labels, nodes = program
    attrs = tuple(_attributes(labels))
    slots = _list(f"{lab} {i}" for i, (lab, _) in enumerate(attrs))
    src = "0" if len(op.inputs) != 1 else _layout(*op.inputs)
    params = sum(isinstance(t, term.Param) for t in nodes)
    reply = core.ask(f"{wire} image {src} {_layout(op.output)} {slots} {params}")
    if reply == "_":
        return _top(op)
    tokens = iter(reply.split())
    ports = [Port()] * len(op.inputs)
    maps = list(unknown(op).inputs)
    for _ in range(int(next(tokens))):
        i = int(next(tokens))
        rel = {"1": "identity", "0": "top"}[next(tokens)]
        live = {"1": True, "0": False}[next(tokens)]
        fixed, earlier = (tuple(labels[k] for k in _ids(tokens)) for _ in range(2))
        dims = {core._name(d.name): d for d in op.inputs[i].dims}
        local = frozenset(dims[next(tokens)] for _ in range(int(next(tokens))))
        ports[i] = Port(fixed, earlier, local)
        maps[i] = Map(rel, rel, unsure=True, detached=not live)
    groups = _groups(tokens, attrs)
    kind = next(tokens)
    entry = {"uniform": True, "view": True, "_": None}[kind]
    pair = next(tokens)
    product = None if pair == "_" else (int(pair), int(next(tokens)))
    _end(tokens)
    if kind == "uniform":
        mapped = IndexMap((Map(),), rows=1, uniform=True, origins=(0,))
    else:
        mapped = IndexMap(tuple(maps), rows=None, indexed=op.param is not None)
    return Image(mapped, tuple(ports), groups, entry, product)


def read(op: Op) -> Image:
    from ..primitives import of
    if not core.available():
        return _top(op)
    definition = memo.term_for(of(op), op)
    return _top(op) if definition is None else _read(op, definition)


def axis_links(op: Op) -> tuple[tuple, ...]:
    groups = read(op).groups
    if groups is None:
        why = "incomplete coordinate placement" if core.available() else core.UNAVAILABLE.name
        raise UnlinkedAxes(f"{op.output.name}: {why}")
    return groups


def _end(tokens):
    if next(tokens, None) is not None:
        raise core.CoreError("trailing read image fields")


def _at(op, extents, point, key=None):
    from ..primitives import of
    if not core.available() or (definition := memo.term_for(of(op), op)) is None:
        return None
    program = _program(op, definition)
    if program is None:
        return None
    wire, labels, _ = program
    sizes = _list(extents[l] for l in labels)
    coords = _list(0 if l == key else point[l] for l in labels)
    query = "pull" if key is None else f"row {labels.index(key)}"
    reply = core.ask(f"{wire} {query} {sizes} {coords}")
    if reply == "_":
        return None
    tokens = iter(reply.split())
    i = int(next(tokens))
    if key is not None:
        result = _ids(tokens)
    elif {"fill": False, "at": True}[next(tokens)]:
        result = dict(zip(labels, _ids(tokens), strict=True))
    else:
        result = None
    _end(tokens)
    return i, result


def visible(op: Op, key: term.Label, extents: dict, row: dict):
    """For a direct predicate mask return the score port and selected keys on this actual row only."""
    return _at(op, extents, row, key)


def pull(op: Op, extents: dict, point: dict):
    """At a valid output point: (input port, assignment), (port, None) for padding, None for unknown."""
    return _at(op, extents, point)
