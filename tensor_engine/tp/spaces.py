"""Index spaces: the TP limit reads which growing dims a source varies along by dim name (`tape.Layout`), so a name
must not label two index spaces. Two axes are one space where an op aligns them: axes of one name across an op's
inputs, output and parameter, except a matrix's two sides (W of d_model x d_model maps one d_model space to another,
as a merge of heads into d_model read by W_o, or an MLP's hidden-to-hidden weight). `split` gives every space past a
name's first its own dim, so a key's dims, a sum's and a regroup's are per index space, not per name."""
from __future__ import annotations

import copy
import dataclasses

from ..graph import Dim, Graph

SPACE = "'"     # separates a dim's name from its space's index (`split`)


class _Union:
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


def _tensor_slots(t, name: str):
    return [("t", t.name, i) for i, d in enumerate(t.dims) if d.name == name]


def _param_slots(p, side: str, name: str):
    return [("p", p.name, side, i) for i, d in enumerate(getattr(p, side)) if d.name == name]


def _sides(op) -> dict[str, tuple]:
    """Per growing name of an op: the slot groups it aligns (one group, or a matrix's input and output sides: the side
    a use reads is its in side, its out side if the use is transposed, ``transpose``)."""
    names = {d.name for t in (*op.inputs, op.output) for d in t.dims if _grows(d)}
    p = op.param
    if p is not None:
        names |= {d.name for side in ("group_dims", "out_dims", "in_dims") for d in getattr(p, side) if _grows(d)}
    out = {}
    for n in names:
        inputs = [s for t in op.inputs for s in _tensor_slots(t, n)]
        output = _tensor_slots(op.output, n)
        if p is not None and _param_slots(p, "in_dims", n) and _param_slots(p, "out_dims", n):
            read, other = ("out_dims", "in_dims") if op.attrs.get("transpose") else ("in_dims", "out_dims")
            if (len(inputs) > len(_param_slots(p, read, n)) or len(output) > len(_param_slots(p, other, n))
                    or _param_slots(p, "group_dims", n)):
                raise NotImplementedError(f"{op.output.name}: {n} is both sides of {p.name} and another axis of the "
                                          "use: which space that axis is in is not determined")
            out[n] = (inputs + _param_slots(p, read, n), output + _param_slots(p, other, n))
        else:
            params = [] if p is None else [s for side in ("group_dims", "out_dims", "in_dims")
                                           for s in _param_slots(p, side, n)]
            out[n] = (inputs + output + params,)
    return out


def _spaces(graph: Graph) -> tuple[_Union, dict]:
    """(the union of aligned slots, op -> `_sides`)."""
    union, sides = _Union(), {}
    for t in graph.tensors.values():
        for i, d in enumerate(t.dims):
            if _grows(d):
                union.find(("t", t.name, i))
    for op in graph.ops:
        sides[op] = _sides(op)
        for groups in sides[op].values():
            for group in groups:
                union.join(group)
    for p in graph.params.values():
        for side in ("group_dims", "out_dims", "in_dims"):
            for i, d in enumerate(getattr(p, side)):
                if _grows(d):
                    union.find(("p", p.name, side, i))
    return union, sides


def split(graph: Graph, base: dict) -> tuple[Graph, dict]:
    """(``graph`` with one dim per index space, ``base`` with each new dim at its name's base size); the graph itself
    where no name labels two spaces. An op attribute or a tensor layout naming a dim both of whose spaces the op or
    tensor holds is refused (NotImplementedError): which one it means is not determined."""
    if any(SPACE in name for name in graph.dims):
        raise ValueError(f"{SPACE!r} separates a dim's name from its index space's (`split`)")
    union, sides = _spaces(graph)
    position = {t.name: i for i, t in enumerate(graph.tensors.values())}
    first: dict = {}        # space -> where it first appears (its first tensor in graph order, then parameters)
    for slot in union.parent:
        at_slot = (position[slot[1]], slot[2]) if slot[0] == "t" else (len(position), slot[1], slot[2], slot[3])
        root = union.find(slot)
        first[root] = min(first.get(root, at_slot), at_slot)
    roots: dict[str, list] = {}
    for root in sorted(first, key=first.get):
        roots.setdefault(_slot_dim(graph, root).name, []).append(root)
    if all(len(r) == 1 for r in roots.values()):
        return graph, base
    order = {r: name if k == 1 else f"{name}{SPACE}{k}" for name, rs in roots.items() for k, r in enumerate(rs, 1)}
    dims = dict(graph.dims)
    base = dict(base)
    for name, rs in roots.items():
        for r in rs:
            new = order[r]
            if new not in dims:
                old = graph.dims[name]
                dims[new] = dataclasses.replace(old, name=new)
                base[new] = base[name]

    def at(slot) -> Dim:
        return dims[order[union.find(slot)]]

    params = {}
    for p in graph.params.values():
        params[p.name] = dataclasses.replace(p, **{side: tuple(
            at(("p", p.name, side, i)) if _grows(d) else d for i, d in enumerate(getattr(p, side)))
            for side in ("group_dims", "out_dims", "in_dims")})
    tensors = {}
    for t in graph.tensors.values():
        new_dims = tuple(at(("t", t.name, i)) if _grows(d) else d for i, d in enumerate(t.dims))
        held: dict[str, set] = {}
        for d, nd in zip(t.dims, new_dims):
            held.setdefault(d.name, set()).add(nd)
        local = _local(held)
        new = dataclasses.replace(t, dims=new_dims, producer=None, layout=_substitute(t.layout, local))
        new.source = t.source
        tensors[t.name] = new
    ops = []
    for op in graph.ops:
        local = _local({n: {at(group[0]) for group in groups if group} for n, groups in sides[op].items()})
        new = dataclasses.replace(op, inputs=tuple(tensors[t.name] for t in op.inputs), output=tensors[op.output.name],
                                  param=None if op.param is None else params[op.param.name],
                                  attrs=_substitute(op.attrs, local, _own(op, params)))
        tensors[op.output.name].producer = new
        ops.append(new)
    out = copy.copy(graph)
    out.dims, out.params, out.tensors, out.ops = dims, params, tensors, ops
    out.loss_inputs = [tensors[t.name] for t in graph.loss_inputs]
    out.return_inputs = [tensors[t.name] for t in graph.return_inputs]
    out.unit_tensors = [tensors[t.name] for t in graph.unit_tensors]
    return out, base


def _own(op, params: dict) -> tuple:
    """(old name, new dim) of each growing dim of the op's parameter, in its shape's order."""
    if op.param is None:
        return ()
    return tuple((d.name, nd) for d, nd in zip(op.param.shape, params[op.param.name].shape) if _grows(d))


def _slot_dim(graph: Graph, slot) -> Dim:
    if slot[0] == "t":
        return graph.tensors[slot[1]].dims[slot[2]]
    return getattr(graph.params[slot[1]], slot[2])[slot[3]]


def _local(held: dict[str, set]) -> dict[str, Dim | None]:
    """Name -> the one new dim an op or tensor holds under it; None where it holds two (ambiguous for an attribute)."""
    return {n: next(iter(ds)) if len(ds) == 1 else None for n, ds in held.items()}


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
    """``value`` (an attribute or a layout) with each growing `Dim` replaced by the op's or tensor's own one. A tuple of
    exactly the op parameter's dims (``own``: (old name, new dim) per side) is its storage and takes them one to one
    (a stored square matrix's axes are its two sides, in an order not trusted: only sizes and the set of spaces are read
    from it)."""
    if not _has_dim(value):
        return value
    if isinstance(value, Dim):
        if not _grows(value) or value.name not in local:
            return value
        if local[value.name] is None:
            raise NotImplementedError(f"{value.name} names two index spaces where an attribute reads it")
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
