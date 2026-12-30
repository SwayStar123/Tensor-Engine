"""Codec for Core.SignedReads: local affine actions in the executed storage frame.

A node lists its consumers. Losses and any unmodelled use start fresh, arbitrary
cotangents; only the core composes the maps or combines paths.
"""
import math
from collections import defaultdict
from numbers import Rational, Real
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


def _unbound_frames(graph):
    """A missing extent cannot license a period. A conflicting frame cannot license any projection."""
    from .layout import source_layout

    from ..graph import Dim, exact_count
    from .pointwise import singleton_extent

    def conflict(x, claimed):
        actual = x.physical_layout
        if claimed is None or actual == claimed:
            return False
        if actual is None or len(actual) != len(claimed):
            return True
        # A symbolic position may have different count expressions on two paths. Neither
        # a dimension, an exact size nor a singleton assertion can be changed this way.
        def fixed(a):
            return isinstance(a, Dim) or exact_count(a) is not None or singleton_extent(a)
        return any(a != b and (fixed(a) or fixed(b)) for a, b in zip(actual, claimed))

    missing, conflicting = set(), set()
    for op in graph.ops:
        if op.output.physical_layout is None or any(x in missing for x in op.inputs):
            missing.add(op.output)
        if any(x in conflicting or conflict(x, source_layout(op, i)) for i, x in enumerate(op.inputs)):
            conflicting.add(op.output)
    return missing, conflicting


def _periods(op, terms, unbound):
    """Bind verified operand sizes and transport the coordinate extents of unary index maps."""
    frames = {}
    for t in terms:
        if type(t) is term.Input:
            x = op.inputs[t.index]
            layout = x.physical_layout
            if x not in unbound and layout is not None and len(layout) == len(t.labels):
                frames[t] = {l: d.extent for l, d in zip(t.labels, layout)
                             if l.dim is not None and l.extent == "infer" and d == l.dim and d in x.dims}
        if type(t) is term.Move and type(t.ix) in (term.Mod, term.Gat):
            operand, = t.args
            ix = t.ix
            frame = frames[t] = frames.get(operand, {}).copy()
            n = frame.pop(ix.axis, None)
            if n and ix.out is not None:
                if type(ix) is term.Mod and ix.extent is None:
                    frame[ix.out] = n
                if type(ix) is term.Gat and isinstance(ix.ids, slice):
                    bounds = ix.ids.start, ix.ids.stop, ix.ids.step
                    if all(v is None or type(v) is int for v in bounds) and ix.ids.step != 0:
                        try:
                            frame[ix.out] = len(range(n)[ix.ids])
                        except OverflowError:
                            pass  # a symbolic dimension need not fit a runtime index
    return frames


def _instruction(op, definition, ids, frames, t, i, *, value=False):
    if type(t) is term.Co:
        # A registered activation may shadow a scalar instruction.
        fn = _degree_kernel(t.fn)
        if not fn or fn != t.fn:
            return "_"
        sibling = _scalar(op, definition, t.args[1 - i]) if not value and len(t.args) == 2 else "_"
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
            period = frames.get(t.args[i], {}).get(ix.axis) or 0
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


def _boundaries(graph, tensors):
    """Use the executor's actual block and input bindings. A late read of the start reads the final state."""
    from .. import roles
    blocks = roles.bounded_blocks(graph)
    if blocks is None:
        return None
    roots = set(tensors)
    if not blocks:
        return roots, {}
    owners = {op: name for name, block in blocks.items() for op in block.ops}
    if len(owners) != sum(len(b.ops) for b in blocks.values()):
        return None  # one op executed under multiple independent clocks
    starts = {b.stream.producer: name for name, b in blocks.items()}
    if starts.keys() & owners.keys():
        return None
    active = roles.execution_upstream(roots, blocks, owners | starts)
    roots.update(b.output for b in blocks.values() if b.output.producer in active)
    return roots, owners


def executed_upstream(graph, tensors):
    """Include the executor's implicit state reads in a premise walk. Unresolved clocks: charge all."""
    bindings = _boundaries(graph, tensors)
    return set(graph.ops) if bindings is None else set(graph.upstream_ops(tuple(bindings[0])))


def _bound(ranks, x, value):
    """A position run binds all axes left over by other labels (run._spread)."""
    layout = term.placement(x)
    rank = len(value.labels)
    runs = tuple(i for i, lab in enumerate(value.labels) if is_run(lab))
    frame = rank, runs if layout is None else ()
    return ((layout is None or len(layout) == rank) and len(runs) <= 1
            and ranks.setdefault(x, frame) == frame)


def _components(graph):
    """Check independent losses separately. Sharing an input or a storage slot connects their domains."""
    active = executed_upstream(graph, graph.loss_inputs)
    ops = [op for op in graph.ops if op in active]
    if len(graph.loss_inputs) <= 1:
        return (ops,)
    edges = defaultdict(list)
    for op in ops:
        linked = op.inputs if op.param is None else (*op.inputs, op.param.name)
        for x in linked:
            edges[x].append(op.output)
            edges[op.output].append(x)
    groups = {}
    parts = []
    for op in ops:
        if op.output not in groups:
            part = []
            parts.append(part)
            work = [op.output]
            while work:
                x = work.pop()
                if x not in groups:
                    groups[x] = part
                    work.extend(edges[x])
        groups[op.output].append(op)
    return parts


def _real_domain(ops, outputs):
    """Never apply real identities across mask sentinels. An exponential row with a
    verified denominator consumes the mask; other uses are outside this fragment."""
    from ..primitives import of
    from . import keys, scalar

    def nonfinite(v):
        if v is None or callable(v) or isinstance(v, Rational):
            return False
        if isinstance(v, Real):
            return not math.isfinite(v)
        if isinstance(v, (tuple, list)):
            return any(map(nonfinite, v))
        if hasattr(v, "isfinite"):
            return not v.isfinite().all().item()
        import numpy as np
        return not np.isfinite(v).all()

    from .rows import candidate
    nodes, slots, real = [], {}, set()
    for op in ops:
        definition = term_for(of(op), op)
        if definition is None:
            slots[op.output] = len(nodes)
            nodes.append("0 0 0 0 0 0 0")
            continue
        clean, sentinel = True, False
        for t in term.walk(definition.out):
            if type(t) is term.Const and nonfinite(t.value):
                if isinstance(t.value, Real) and t.value == -math.inf:
                    sentinel = True
                else:
                    clean = False
            if (type(t) is term.Fac and nonfinite(op.attrs.get("base_factor"))
                    or type(t) is term.Buf and nonfinite(t.recorded)
                    or type(t) is term.Move and type(t.ix) is term.Aff and nonfinite(t.ix.fill)):
                clean = False
        # Serialize local kernel evidence, never infer finite descendants here.
        view = keys.keys(op, definition) if sentinel or candidate(definition.out) else None
        row = view is not None and view.kind == "weights"
        hidden = sentinel and view.kind == "mask"
        flags = clean, sentinel, hidden, row, scalar.divisor(op, definition, ()), op.output in outputs
        parents = [slots[x] for x in op.inputs if x.producer is not None]
        slots[op.output] = len(nodes)
        nodes.append(" ".join(map(str, (len(parents), *parents, *map(int, flags)))))
        if not hidden:
            real.add(op.output.name)
    checked = core.ask(" ".join(("reads.domain", str(len(nodes)), *nodes)))
    if checked == "1" * len(nodes):
        return real, real
    # A value needs only its cone. A reverse cut needs all consumers,
    # including those on other losses and implicit state reads.
    if any(op.stream_role for op in ops):
        return (), ()  # a failed write could feed another layer
    return (t.name for t, i in slots.items() if checked[i] == "1" and t.name in real), ()


def real_outputs(graph, *, reverse=False):
    """Sites certified to use the real-valued calculus, in the requested direction."""
    if not core.available():
        return frozenset()

    def read():
        from ..roles import feedback
        outputs = set(graph.loss_inputs) | set(feedback(graph).values())
        forward, backward = set(), set()
        for ops in _components(graph):
            values, gradients = _real_domain(ops, outputs)
            forward.update(values)
            backward.update(gradients)
        return frozenset(forward), frozenset(backward)
    return rule_memo.once(("real affine domain", graph), graph, read)[int(reverse)]


def _storage(op, out, t, j, labels, leaves, inside, dim_ids):
    """The same storage wire for values and pullbacks, including every execution gain."""
    from .structure import parameter

    def dims(values):
        entries = [str(dim_ids.setdefault(d, len(dim_ids))) for d in values]
        return " ".join((str(len(entries)), *entries))

    fan = parameter(out).labels("in") if leaves == 1 else ()
    facts = (op in inside, op.attrs.get("parameter_detached"), op.attrs.get("parameter_map") is not None,
             op.attrs.get("raw_parameter_view"), t.differential is not None)
    return " ".join((str(j), labels, labels, "storage", dims(op.param.shape), dims(l.dim for l in t.labels),
                     dims(l.dim for l in fan), str(leaves), *(str(int(bool(f))) for f in facts)))


def _labels(ids, value):
    return " ".join(map(str, (len(value.labels), *(ids[l] for l in value.labels))))


def zero_values(graph):
    """Names of proved zero values on the executed loss graph, including each independent leaf.
    A missing name can mean either a surviving term or an unknown form; neither proves attainment."""
    real = real_outputs(graph)
    if not real:
        return frozenset()
    return rule_memo.once(("signed values", graph), graph, lambda: _values(graph, real))


def _values(graph, real):
    from ..primitives import of

    bindings = _boundaries(graph, graph.loss_inputs)
    if bindings is None:
        return frozenset()
    _, inside = bindings
    from ..roles import feedback
    final = feedback(graph)
    storage, dim_ids = {}, {None: 0}
    # Source zero is the constant-one array on the empty coordinate. Every
    # unsupported output is an independent array, even if its VJP is zero.
    nodes, slots, ranks = ["0"], {}, {}
    unbound, conflicting = _unbound_frames(graph)

    def put(edges=()):
        j = len(nodes)
        nodes.append(" ".join((str(len(edges)), *edges)) if edges else "0")
        return j

    for x in graph.tensors.values():
        if x.producer is None:
            slots[x] = put()
    for op in graph.ops:
        y, primitive = op.output, of(op)
        opaque = (y.name not in real or primitive.unit_constant or op.stream_role or y in conflicting
                  or op.param is not None and not op.param.tied)
        definition = None if opaque else term_for(primitive, op)
        if definition is None or not _bound(ranks, y, definition.out):
            slots[y] = put()
            continue
        # Graph.executed's late-read binding without copying the graph. The
        # start slot inside the block and the last write are independent.
        inputs = tuple(final[x] if x in final and inside.get(op) != x.name else x for x in op.inputs)
        out = definition.out
        terms = term.walk(out)
        ids = {lab: i for i, lab in enumerate(dict.fromkeys(l for t in terms for l in t.labels), 1)}
        frame = _periods(op, terms, unbound)
        own = _labels(ids, out)
        if len(op.inputs) == 1 and op.param is None and _placed(out):
            x, = inputs
            line = _line(out, terms)
            if (line is None and op.has_factor and not definition.normalise
                    and all(type(t) is not term.Co or _degree_kernel(t.fn) == t.fn for t in terms)):
                multiple = primitive.scalar_multiplier(op)
                if multiple is not None and multiple[2] == ONE:
                    line = multiple[1], 0
            if line is not None and _bound(ranks, x, out):
                slots[y] = put([f"{slots[x]} {own} {own} line {core._fraction(line[0])}",
                                f"0 {own} 0 line {core._fraction(line[1])}"])
                continue
        local = {}
        leaves = sum(type(t) is term.Param for t in terms) if op.param is not None else 0
        for t in terms:
            if not _placed(t):
                local[t] = put()
            elif type(t) is term.Param and op.param is not None:
                if op.param.name not in storage:
                    storage[op.param.name] = put()
                local[t] = put([_storage(op, out, t, storage[op.param.name], _labels(ids, t), leaves, inside, dim_ids)])
            elif type(t) is term.Input:
                x = inputs[t.index]
                local[t] = slots[x] if not t.one_hot and _bound(ranks, x, t) else put()
            else:
                # A product's individual partials do not sum to its value.
                # Only a complete scalar-map witness above can linearise it.
                local[t] = put([f"{local[u]} {_labels(ids, t)} {_labels(ids, u)} "
                                f"{_instruction(op, definition, ids, frame, t, i, value=True)}"
                                for i, u in enumerate(term.children(t))])
        slots[y] = local[out]
    reply = core.ask(" ".join(("reads.values", str(len(nodes)), *nodes)))
    return frozenset(t.name for t, j in slots.items() if reply[j] == "1")


def _query(graph, cut, real):
    from ..primitives import of

    nodes, slots, ranks = [], {}, {}
    uses, params = defaultdict(list), defaultdict(list)
    storage = defaultdict(list)
    bindings = _boundaries(graph, graph.loss_inputs)
    if bindings is None:
        return Cancelled(frozenset(), frozenset(), frozenset())
    roots, inside = bindings
    unbound, conflicting = _unbound_frames(graph)
    dim_ids = {None: 0}

    def bind(x, value):
        if not _bound(ranks, x, value):
            uses[x].append(None)

    def put(edges):
        j = len(nodes)
        nodes.append(" ".join((str(len(edges)), *edges)) if edges and None not in edges else "0")
        return j

    for t in roots:
        if t.producer is None or t.name in real:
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
        definition = None if primitive.unit_constant or y in conflicting else term_for(primitive, op)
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
        frames = _periods(op, terms, unbound)
        ids = {lab: i for i, lab in enumerate(dict.fromkeys(l for t in terms for l in t.labels), 1)}

        if len(op.inputs) == 1 and op.param is None and (line := _line(out, terms)) is not None:
            x, = op.inputs
            bind(x, out)
            own = _labels(ids, out)
            uses[x].append(None if (id(op), 0) in cut else f"{slots[y]} {own} {own} line {core._fraction(line[0])}")
            continue
        leaves = sum(type(a) is term.Param for a in terms) if shared else 0
        for t in reversed(terms):
            j = slots[y] if t is out else put(local[t])
            placed = _placed(t)
            own = _labels(ids, t)
            if type(t) is term.Param and op.param is not None:
                params[op].append(j)
                if shared and placed:
                    storage[op.param.name][-1] = _storage(op, out, t, j, own, leaves, inside, dim_ids)
            if type(t) is term.Input:
                x = op.inputs[t.index]
                linked.add(t.index)
                bind(x, t)
                edge = f"{j} {own} {own} in" if placed and not t.one_hot and (id(op), t.index) not in cut else None
                uses[x].append(edge)
            for i, a in enumerate(term.children(t)):
                code = _instruction(op, definition, ids, frames, t, i)
                local[a].append(f"{j} {own} {_labels(ids, a)} {code}" if placed else None)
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
    real = real_outputs(graph, reverse=True)
    if not real:
        return Cancelled(frozenset(), frozenset(), frozenset())
    return rule_memo.once(("signed reads", graph, cut), graph, lambda: _query(graph, cut, real))
