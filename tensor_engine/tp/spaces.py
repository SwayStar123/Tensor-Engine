"""Index spaces: the TP limit reads which growing dims a source varies along by dim name (`tape.Layout`), so a name
must not label two index spaces. Two axes are one space where an op links them (`Primitive.axis_links`, stated
positionally by every primitive: a linear's input prefix with its output's, its contracted axes with its weight's read
side, an expand's kept axes with their copies' sources); names play no part. `split` gives every space past a name's
first its own dim, so a key's dims, a sum's and a regroup's are per index space."""
from __future__ import annotations

import copy
import dataclasses

from ..errors import LimitRefusal
from ..graph import Dim, Graph

SPACE = "'"     # separates a dim's name from its space's index (`split`)


class Union:
    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, slots) -> None:
        slots = list(slots)
        for s in slots[1:]:
            self.parent[self.find(s)] = self.find(slots[0])


def _grows(d: Dim) -> bool:
    return bool(d.size.powers)


def graph_slot(op, slot) -> tuple:
    """A declared slot (`Primitive.axis_links`) as a graph slot: ("t", tensor, axis), ("p", parameter, side, axis) or
    ("a", op, attribute, entry)."""
    if slot[0] == "in":
        return "t", op.inputs[slot[1]].name, slot[2]
    if slot[0] == "out":
        return "t", op.output.name, slot[1]
    if slot[0] == "param":
        return "p", op.param.name, slot[1], slot[2]
    return "a", id(op), slot[1], slot[2]


def _attr_dims(value) -> tuple:
    return value if isinstance(value, tuple) else (value,)


def _dim(graph: Graph, ops: dict, slot) -> Dim:
    if slot[0] == "t":
        return graph.tensors[slot[1]].dims[slot[2]]
    if slot[0] == "p":
        return getattr(graph.params[slot[1]], slot[2])[slot[3]]
    return _attr_dims(ops[slot[1]].attrs[slot[2]])[slot[3]]


def index_spaces(graph: Graph) -> tuple[Union, dict]:
    """(the union of the slots every op links, op id -> op); refuses (`LimitRefusal`) an op that links two different
    dims."""
    from ..primitives import of
    union, ops = Union(), {id(op): op for op in graph.ops}
    for t in graph.tensors.values():
        for i in range(len(t.dims)):
            union.find(("t", t.name, i))
    for p in graph.params.values():
        for side in ("group_dims", "out_dims", "in_dims"):
            for i in range(len(getattr(p, side))):
                union.find(("p", p.name, side, i))
    for op in graph.ops:
        for group in of(op).axis_links(op):
            slots = [graph_slot(op, s) for s in group]
            dims = {_dim(graph, ops, s) for s in slots}
            if len(dims) > 1:
                raise LimitRefusal(f"{op.kind} {op.output.name}: its axis links join different dims "
                                   f"{sorted(map(str, dims))}")
            union.join(slots)
    return union, ops


def param_spaces(union: Union, param) -> frozenset:
    """The index spaces of a parameter's axes (``union``: `index_spaces`')."""
    return frozenset(union.find(("p", param.name, side, k)) for side in ("group_dims", "out_dims", "in_dims")
                     for k in range(len(getattr(param, side))))


def split(graph: Graph, base: dict) -> tuple[Graph, dict]:
    """(``graph`` with one dim per index space, ``base`` with each new dim at its name's base size); the graph itself
    where no name labels two spaces. A dim an op attribute or a tensor layout names where no link places it, while the
    op or tensor holds two spaces of that name, is refused (`LimitRefusal`)."""
    if any(SPACE in name for name in graph.dims):
        raise LimitRefusal(f"a dim name with {SPACE!r}, which separates a dim's name from its space's index (`split`)")
    union, ops = index_spaces(graph)
    position = {t.name: i for i, t in enumerate(graph.tensors.values())}
    first: dict = {}        # space -> where it first appears (its first tensor in graph order, then parameters)
    for slot in union.parent:
        if slot[0] == "a":
            continue
        at_slot = (position[slot[1]], slot[2]) if slot[0] == "t" else (len(position), slot[1], slot[2], slot[3])
        root = union.find(slot)
        first[root] = min(first.get(root, at_slot), at_slot)
    roots: dict[str, list] = {}
    for root in sorted(first, key=first.get):
        d = _dim(graph, ops, root)
        if _grows(d):
            roots.setdefault(d.name, []).append(root)
    if all(len(r) == 1 for r in roots.values()):
        return graph, base
    order = {r: name if k == 1 else f"{name}{SPACE}{k}" for name, rs in roots.items() for k, r in enumerate(rs, 1)}
    dims, base = dict(graph.dims), dict(base)
    for root, new in order.items():
        if new not in dims:
            old = _dim(graph, ops, root)
            dims[new] = dataclasses.replace(old, name=new)
            base[new] = base[old.name]

    def at(slot) -> Dim:
        old = _dim(graph, ops, slot)
        return dims[order[union.find(slot)]] if _grows(old) else old

    params = {p.name: dataclasses.replace(p, **{side: tuple(at(("p", p.name, side, i))
                                                            for i in range(len(getattr(p, side))))
                                                for side in ("group_dims", "out_dims", "in_dims")})
              for p in graph.params.values()}
    tensors = {}
    for t in graph.tensors.values():
        new_dims = tuple(at(("t", t.name, i)) for i in range(len(t.dims)))
        new = dataclasses.replace(t, dims=new_dims, producer=None, layout=_layout(t.layout, t.dims, new_dims))
        new.source = t.source
        tensors[t.name] = new
    linked: dict = {}           # op id -> its attributes a link places (`Primitive.axis_links`)
    for slot in union.parent:
        if slot[0] == "a":
            linked.setdefault(slot[1], set()).add(slot[2])
    new_ops, made = [], {}
    for op in graph.ops:
        held: dict[str, set] = {}
        pairs = [(t.dims, tensors[t.name].dims) for t in (*op.inputs, op.output)]
        if op.param is not None:
            pairs.append((op.param.shape, params[op.param.name].shape))
        for old, new in pairs:
            for d, nd in zip(old, new):
                held.setdefault(d.name, set()).add(nd)
        local = {n: next(iter(ds)) if len(ds) == 1 else None for n, ds in held.items()}
        attrs = {}
        for key, value in op.attrs.items():
            if key in linked.get(id(op), ()):         # entry by entry: a linked one placed, the rest as below
                placed = tuple(at(slot) if (slot := ("a", id(op), key, k)) in union.parent
                               else _substitute(entry, local, _own(op, params))
                               for k, entry in enumerate(_attr_dims(value)))
                attrs[key] = placed if isinstance(value, tuple) else placed[0]
            else:
                attrs[key] = _substitute(value, local, _own(op, params))
        new = dataclasses.replace(op, inputs=tuple(tensors[t.name] for t in op.inputs), output=tensors[op.output.name],
                                  param=None if op.param is None else params[op.param.name], attrs=attrs)
        tensors[op.output.name].producer = new
        new_ops.append(new)
        made[id(op)] = new
    out = copy.copy(graph)
    out.dims, out.params, out.tensors, out.ops = dims, params, tensors, new_ops
    out.loss_inputs = [tensors[t.name] for t in graph.loss_inputs]
    out.objectives = {tensors[t.name]: objective for t, objective in graph.objectives.items()}
    out.return_inputs = [tensors[t.name] for t in graph.return_inputs]
    out.unit_tensors = [tensors[t.name] for t in graph.unit_tensors]
    for name, p in params.items():
        initial = graph.init_use(graph.params[name])
        p.init_use = made.get(id(initial), initial)
    return out, base


def _layout(layout, old: tuple, new: tuple):
    """A tensor's physical layout on its new dims: its feature entries are its dims in order (else by unique name)."""
    if layout is None:
        return None
    features = [i for i, a in enumerate(layout) if isinstance(a, Dim)]
    if [layout[i] for i in features] == list(old):
        out = list(layout)
        for i, d in zip(features, new):
            out[i] = d
        return tuple(out)
    held: dict[str, set] = {}
    for d, nd in zip(old, new):
        held.setdefault(d.name, set()).add(nd)
    return _substitute(layout, {n: next(iter(ds)) if len(ds) == 1 else None for n, ds in held.items()})


def _own(op, params: dict) -> tuple:
    """(old name, new dim) of each growing dim of the op's parameter, in its shape's order."""
    if op.param is None:
        return ()
    return tuple((d.name, nd) for d, nd in zip(op.param.shape, params[op.param.name].shape) if _grows(d))


def _has_dim(value) -> bool:
    if isinstance(value, Dim):
        return True
    if isinstance(value, (tuple, list)):
        return any(map(_has_dim, value))
    if isinstance(value, dict):
        return any(map(_has_dim, value.values()))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_has_dim(getattr(value, f.name)) for f in dataclasses.fields(value))
    return False


def _substitute(value, local: dict, own: tuple = ()):
    """``value`` (an attribute or a layout no link places) with each growing `Dim` replaced by the one space of its
    name the op or tensor holds. A tuple of exactly the op parameter's dims (``own``: (old name, new dim) per side) is
    its storage and takes them one to one (a stored square matrix's axes are its two sides, in an order not trusted:
    only sizes and the set of spaces are read from it)."""
    if not _has_dim(value):
        return value
    if isinstance(value, Dim):
        if not _grows(value) or value.name not in local:
            return value
        if local[value.name] is None:
            raise LimitRefusal(f"{value.name} names two index spaces where an attribute reads it")
        return local[value.name]
    if isinstance(value, tuple):
        names = sorted(v.name for v in value if isinstance(v, Dim) and _grows(v))
        if own and names == sorted(n for n, _ in own):
            left = list(own)
            return tuple(left.pop(next(i for i, (n, _) in enumerate(left) if n == v.name))[1]
                         if isinstance(v, Dim) and _grows(v) else v for v in value)
        return tuple(_substitute(v, local, own) for v in value)
    if isinstance(value, list):
        return [_substitute(v, local, own) for v in value]
    if isinstance(value, dict):
        return {k: _substitute(v, local, own) for k, v in value.items()}
    fields = [f.name for f in dataclasses.fields(value) if f.init and _has_dim(getattr(value, f.name))]
    return dataclasses.replace(value, **{name: _substitute(getattr(value, name), local, own) for name in fields})
