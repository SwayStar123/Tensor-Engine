"""Codec for Core.SignedReads: local affine actions in the executed storage frame.

A node lists its consumers. Losses and any unmodelled use start fresh, arbitrary
cotangents; only the core composes the maps or combines paths.
"""
from collections import defaultdict
from typing import NamedTuple

from .. import core, rule_memo
from ..exponents import ONE
from . import term
from .entrywise import coefficient
from .memo import term_for
from .reads import _degree_kernel, _literal
from .run import is_run


def _scalar(op, definition, t):
    if type(t) is term.Fac and op.has_factor:
        base = op.attrs.get("base_factor", 1.)
        if _literal(base):
            return f"fac {int(op.factor == ONE)} {int(bool(definition.normalise))} {core._fraction(coefficient(base))}"
    if type(t) is term.Const and not t.labels and t.table is None and _literal(t.value):
        return "lit " + core._fraction(coefficient(t.value))
    return "_"


def _placed(t):
    return all(l != term.UNPLACED and l.sort != term.STORAGE and l.width in (None, 1) for l in t.labels)


def _line(out, terms):
    """The chart reader's global affine law, not an asymptotic or a local jet."""
    from .regions import action
    if type(out) is not term.Co or not _placed(out):
        return None
    if not any(type(t) is term.Input for t in terms):
        return None
    if any(type(t) not in (term.Input, term.Const, term.Co) or
           type(t) is term.Co and _degree_kernel(t.fn) != t.fn for t in terms):
        return None
    return action(out)[0]


def _period(op, operand, axis):
    """Only an established tensor frame can license a period, not a use's own input_shape."""
    if type(operand) is not term.Input or axis.dim is None or axis.extent != "infer":
        return 0
    x = op.inputs[operand.index]
    layout = term.placement(x)
    if layout is None or len(layout) != len(operand.labels) or axis not in operand.labels:
        return 0
    slot = operand.labels.index(axis)
    if layout[slot] != axis.dim or axis.dim not in x.dims:
        return 0
    return axis.dim.extent or 0


def _instruction(op, definition, ids, t, i):
    if type(t) is term.Co:
        # A registered activation may shadow a scalar instruction.
        fn = _degree_kernel(t.fn)
        if not fn or fn != t.fn:
            return "_"
        sibling = _scalar(op, definition, t.args[1 - i]) if len(t.args) == 2 else "_"
        return f"co {core._name(fn)} {len(t.args)} {i} {sibling}"
    if type(t) is term.Move and len(t.args) == 1:
        ix = t.ix
        if type(ix) is term.Bc:
            return "bc"
        if type(ix) is term.Radix:
            sizes = ix.extents or (None,) * len(ix.outs)
            if len(sizes) != len(ix.outs):
                return "_"
            axes = (str(ids[l]) for l in ix.axes)
            outs = (f"{ids[l]} {n if type(n) is int and n > 0 else 0}" for l, n in zip(ix.outs, sizes))
            return " ".join(("radix", str(len(ix.axes)), *axes, str(len(ix.outs)), *outs))
        if type(ix) is term.Drop:
            return f"drop {ids[ix.axis]}"
        if type(ix) is term.Mod and ix.extent is None and type(ix.shift) is int:
            period = _period(op, t.args[i], ix.axis)
            return f"roll {ids[ix.axis]} {ids[ix.out]} {period} {core._integer(ix.shift)}"
        if type(ix) in (term.Mod, term.Gat):
            data = "0"
            if type(ix) is term.Gat and isinstance(ix.ids, slice):
                bounds = (ix.ids.start, ix.ids.stop, ix.ids.step)
                if all(v is None or type(v) is int for v in bounds):
                    data = "1 " + " ".join("0" if v is None else f"1 {v}" for v in bounds)
            return f"gather {ids[ix.axis]} {ids.get(ix.out, 0)} {data}"
    return "_"


class Cancelled(NamedTuple):
    tensors: frozenset
    uses: frozenset  # ops whose parameter slot alone has zero demand
    shared: frozenset  # zero at shared storage, not necessarily at each use


def _boundaries(graph):
    """Seed losses and the implicit next-layer reads of each reached block, never a diagnostic return."""
    from ..roles import blocks
    inside = defaultdict(list)
    for block in blocks(graph).values():
        for op in block.ops:
            inside[op].append(block)
    roots = set(graph.loss_inputs)
    if inside:
        pending, seen, seeded = list(roots), set(), set()
        while pending:
            op = pending.pop().producer
            if op is None or op in seen:
                continue
            seen.add(op)
            pending.extend(op.inputs)
            for block in inside.get(op, ()):
                if block.stream not in seeded:
                    seeded.add(block.stream)
                    for update in block.updates:
                        roots.add(update.output)
                        pending.append(update.output)
    return roots, inside


def _query(graph, cut):
    from ..primitives import of

    nodes, slots, ranks = [], {}, {}
    uses, params = defaultdict(list), defaultdict(list)
    storage = defaultdict(list)
    roots, inside = _boundaries(graph)
    dim_ids = {None: 0}

    def dims(values):
        entries = [str(dim_ids.setdefault(d, len(dim_ids))) for d in values]
        return " ".join((str(len(entries)), *entries))

    def bind(x, value):
        # A position run binds the axes left over by the other labels (run._spread).
        # With a recorded layout require one slot per axis; otherwise preserve the run's frame.
        layout = term.placement(x)
        rank = len(value.labels)
        runs = tuple(i for i, lab in enumerate(value.labels) if is_run(lab))
        frame = rank, runs if layout is None else ()
        if (layout is not None and len(layout) != rank or len(runs) > 1
                or ranks.setdefault(x, frame) != frame):
            uses[x].append(None)

    def put(edges):
        j = len(nodes)
        nodes.append(" ".join((str(len(edges)), *edges)) if edges and None not in edges else "0")
        return j

    for t in roots:
        uses[t].append(None)
    for op in reversed(graph.ops):
        y = op.output
        if y not in uses:
            continue  # absent from the loss DAG, not an arbitrary seed
        primitive = of(op)
        shared = op.param is not None and op.param.tied
        if shared:
            storage[op.param.name].append(None)  # an unbound use blocks a storage proof
        # GraphModel can multiply the result by a separate unit gain after evaluating the term.
        definition = None if primitive.unit_constant else term_for(primitive, op)
        if definition is not None:
            bind(y, definition.out)
        slots[y] = put(uses[y])
        if definition is None or op.stream_role is not None:
            for x in op.inputs:
                uses[x].append(None)
            continue
        out = definition.out
        local, linked = defaultdict(list), set()
        terms = term.walk(out)
        ids = {lab: i for i, lab in enumerate(dict.fromkeys(l for t in terms for l in t.labels), 1)}

        def labels(value):
            return " ".join(map(str, (len(value.labels), *(ids[l] for l in value.labels))))

        if len(op.inputs) == 1 and op.param is None and (line := _line(out, terms)) is not None:
            x, = op.inputs
            bind(x, out)
            own = labels(out)
            uses[x].append(None if (id(op), 0) in cut else f"{slots[y]} {own} {own} line {core._fraction(line[0])}")
            continue
        leaves = sum(type(a) is term.Param for a in terms) if shared else 0
        for t in reversed(terms):
            j = slots[y] if t is out else put(local[t])
            placed = _placed(t)
            own = labels(t)
            if type(t) is term.Param and op.param is not None:
                params[op].append(j)
                if shared and placed:
                    from .structure import parameter
                    # The fan labels are exactly those read by Primitive.base_gain.
                    fan = parameter(out).labels("in") if leaves == 1 else ()
                    facts = (op in inside, op.attrs.get("parameter_detached"), op.attrs.get("parameter_map") is not None,
                             op.attrs.get("raw_parameter_view"), t.differential is not None)
                    binding = (dims(op.param.shape), dims(l.dim for l in t.labels), dims(l.dim for l in fan),
                               str(leaves), *(str(int(bool(f))) for f in facts))
                    storage[op.param.name][-1] = " ".join((str(j), own, own, "storage", *binding))
            if type(t) is term.Input:
                x = op.inputs[t.index]
                linked.add(t.index)
                bind(x, t)
                edge = f"{j} {own} {own} in" if placed and not t.one_hot and (id(op), t.index) not in cut else None
                uses[x].append(edge)
            for i, a in enumerate(term.children(t)):
                code = _instruction(op, definition, ids, t, i)
                local[a].append(f"{j} {own} {labels(a)} {code}" if placed else None)
        for i, x in enumerate(op.inputs):
            if i not in linked:
                uses[x].append(None)
    for t in graph.tensors.values():
        if t.producer is None and t in uses:
            slots[t] = put(uses[t])
    owners = {name: put(edges) for name, edges in storage.items() if len(edges) > 1}
    reply = core.ask(" ".join(("reads.signed", str(len(nodes)), *nodes)))
    return Cancelled(frozenset(t for t, j in slots.items() if reply[j] == "1"),
                     frozenset(op for op, js in params.items() if all(reply[j] == "1" for j in js)),
                     frozenset(name for name, j in owners.items() if reply[j] == "1"))


def cancelled(graph, cut=frozenset()):
    """Tensors with identically zero total demand, never a proof of a live read."""
    if not core.available():
        return Cancelled(frozenset(), frozenset(), frozenset())
    return rule_memo.once(("signed reads", graph, cut), graph, lambda: _query(graph, cut))
