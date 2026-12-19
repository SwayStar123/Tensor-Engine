"""Checked FX leaves. Surface clauses propose builder arguments; only a bound
SurfaceMatch reply for *each* build lets a transaction publish the result."""
from __future__ import annotations

import math
import sys
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Callable

from .. import core
from ..errors import FrontendError
from . import term
from .mask import Inverted, probability
from .memo import term_for
from .surface import ROLES, Surface, _signature


@dataclass(frozen=True)
class Literal:
    """One scalar slot in topological order, possibly omitted by a formal option."""
    name: str
    enabled: str = ""
    replaced: str = ""


@dataclass(frozen=True)
class Binding(Surface):
    """Extra surface data until Surface owns the fields. Tensors in graph port order."""
    optional: bool = False
    effect: str = "value"
    rate: str = "p"
    required: tuple = ()
    sizes: tuple = ()             # (formal, builder argument)
    fixed_counts: tuple[str, ...] = ()  # builder takes a literal instead of a Dim when constant
    factors: tuple = ()
    literals: tuple[Literal, ...] = ()
    implicit: tuple[str, ...] = ()  # formal read directly from the term, not passed to its builder
    broadcast: tuple = ()         # (coefficient, carrier)
    pairs: bool = False
    shared: bool = False
    counted: bool = False
    use_at: str = ""
    drop_axis: tuple = ()         # (tensor, index)
    insert: int | None = None
    blocked: tuple = ()           # (position, ratio, channel split flag)
    zero_like: tuple = ()
    even: tuple = ()
    buffer: tuple = ()            # (formal, axis owner, axis, divisor, moving)
    mask: str = ""
    switch: tuple = ()            # (flag, optional input dim, replacement dim)
    rename: tuple = ()

    def resolve(self):
        if self.optional:
            mod, _, name = self.function.rpartition(".")
            return getattr(sys.modules.get(mod), name, None)
        return super().resolve()


def traced(surfaces):
    return tuple(fn for s in surfaces if (fn := s.resolve()) is not None)


def _require(ok, reason):
    if not ok:
        raise FrontendError(reason)


def _atom(x):
    return (type(x).__name__ + ":" + repr(x)).encode().hex()


def _literal(x):
    # A defaulted builder may store the same scalar as an int or a float.
    if type(x) is int or (type(x) is float and math.isfinite(x)):
        return _atom(Fraction(x))
    return _atom(x)


def _eq(actual, expected):
    return f"eq/{_atom(actual)}/{_atom(expected)}"


def _laws(b, guards, readings, mono, power=1):
    """Propose an exact law on the supplied points, never a continuation between them."""
    points = [*b.probe_points, *(pt for _, pt in b.targets)]
    q = math.lcm(*(e.denominator for _, e in mono.powers))
    for gs, observed, point in zip(guards, readings, points, strict=True):
        if readings[0] == 0:
            gs.append(_eq(observed, readings[0]))
            continue
        ratio = Fraction(observed) / Fraction(readings[0])
        factors = []
        for axis, exponent in mono.powers:
            scale = Fraction(point[axis]) / Fraction(points[0][axis])
            if exponent < 0:
                scale = 1 / scale
            factors.append(f"{scale.numerator}:{scale.denominator}:{abs(exponent)*q*power}")
        gs.append(f"law/{max(0, ratio.numerator)}/{ratio.denominator}/{q}/{','.join(factors)}")


def _layout(axes):
    return ",".join(f"{r}:{id(d)}:{n}" for r, d, n in axes)


def _port(key, observed, bound, axes, pairs=False):
    return f"{key}/{_atom(observed)}/{_atom(bound)}/{_layout(axes)}/{int(pairs)}"


def _param(slots):
    return "p" + _atom(slots)


def _source(x):
    if isinstance(x, term.Input):
        return f"i{x.index}"
    if isinstance(x, term.Param):
        return _param(x.slots)
    if isinstance(x, term.Draw):
        return "draw" + _atom(getattr(x.law, "per", None))
    if isinstance(x, term.Buf):
        return f"buf{int(x.moving)}"
    return "-"


def program(out, extent):
    """The interface DAG. Slot references are ordinal, never recovered by tensor equality."""
    indices, rows = {}, []
    for x in term.walk(out, auxiliary=True):
        edges = ",".join(str(indices[a]) for a in term.children(x, auxiliary=True))
        axes = _layout(("feat", l.extent, extent(l)) if isinstance(x, term.Param) and l.sort == term.ENTRIES
                       else (ROLES.get(l.sort, "?"), l.dim, extent(l)) for l in x.labels)
        op = "lit:" + _literal(x.value) if isinstance(x, term.Const) else type(x).__name__
        rows.append(f"{op}/{edges}/{axes}/{_source(x)}")
        indices[x] = len(rows) - 1
    return ";".join(rows)


def _submit(name, ports, output, dag, guards, at="-", uses=0):
    _require(core.available(), f"{name}: {core.UNAVAILABLE.name}")
    request = " ".join(("surface.match", ";".join(ports), output, dag, ";".join(guards), at, str(uses)))
    reply = core.ask(request)
    if reply not in ("bound", "unknown"):
        raise core.CoreError(f"{name}: malformed surface reply {reply!r}")
    _require(reply == "bound", f"{name}: unverified surface binding ({reply})")


def _arguments(s, b, node):
    sig = _signature(node.target)
    builds = []
    for n in b.groups[node.name]:
        bound = sig.bind(*n.args, **n.kwargs)
        bound.apply_defaults()
        builds.append(bound.arguments)
    data = {}
    special = (*s.traced, *s.buffer[:1])
    for i, (name, p) in enumerate(sig.parameters.items()):
        if name in special:
            data[name] = tuple(args[name] for args in builds)
        else:
            data[name] = b.literal(node, None if p.kind == p.KEYWORD_ONLY else i, name, p.default)
    return data


def _buffer(model, record, raw):
    from torch import fx
    from ..frontend import module_buffer
    from ..fx_ops import identity_root, op_key
    root = identity_root(raw)
    while isinstance(root, fx.Node) and op_key(root) in ("reshape", "view"):
        root = identity_root(root.args[0])
    return root.target if module_buffer(model, root) else None, record[root.name].numel()


def _broadcast(b, node, s, args, values, kw, guards):
    """Propose a singleton-removing view; each removed extent is checked in every build."""
    a, v = s.broadcast
    w, x = values[a], values[v]
    lead = len(w.axes) - 1
    for gs in guards:
        gs.extend((_eq(x.axes[lead].dim, w.axes[-1].dim),
                   _eq([z.role for z in x.axes[lead+1:]], ["feat"] * (len(x.axes)-lead-1))))
    raw = args[a][0]
    ws, vs = b.shapes(raw), b.shapes(args[v][0])
    pairs = [i for i in range(lead) if ws[0][i] == 1 and vs[0][i] > 1]
    if pairs:
        for gs, shape in zip(guards, ws, strict=True):
            for i in pairs:
                gs.extend((_eq(shape[i], 1), _eq(x.axes[i].role, "pos")))
        kept = [i for i in range(lead+1) if i not in pairs]
        axes = [w.axes[i] for i in kept]
        t = b.g.reshape(w.tensor, b.feat_dims(axes), node.name + "_broadcast_source")
        t.producer.attrs.update(source_batch_axis=w.storage_axes.index("batch"),
                                physical_shape=tuple(b.physical_shape(raw, w.axes, kept)))
        from ..frontend import Value
        values[a] = Value(t, axes)
        kw["keys"] = b.g.counts.seq
    return pairs


def _render(s, b, node, args, values, guards, kw):
    from ..frontend import Axis
    source = values[s.tensors[0]]
    axes = list(source.axes)
    if s.drop_axis:
        name, j = s.drop_axis
        axes = list(values[name].axes)
        del axes[len(values[j].axes)-1 if isinstance(j, str) else j]
    if s.insert is not None:
        axes.insert(s.insert, Axis("pos"))
    if s.switch:
        flag, group, out = s.switch
        batched = args[flag][0]
        lead = [kw[group]] if batched else []
        for gs in guards:
            gs.append(_eq(list(b.feat_dims(axes)), lead + [axes[-1].dim]))
        axes[len(axes)-1-int(batched):] = [Axis("feat", kw[group]), Axis("feat", kw[out])]
    if s.blocked:
        i, ratio, split = s.blocked
        if axes[i].runtime_position is not None:
            axes[i] = Axis("pos", runtime_position=("floordiv", axes[i].runtime_position, kw[dict(s.sizes)[ratio]]))
        if args[split][0]:
            axes[-1] = Axis("feat", b.dim(*b.sizes(node, -1)))
        kw["out"] = b.feat_dims(axes)
    return axes


def _formals(s, b, args, guards):
    kw = dict(s.fixed)
    for name, vs in args.items():
        if name in (*s.traced, *s.buffer[:1]):
            continue
        if name in dict(s.sizes) and vs[0] is not None:
            dest = dict(s.sizes)[name]
            if name in s.fixed_counts and len(set(vs)) == 1:
                kw[dest] = vs[0]
                for gs, v in zip(guards, vs, strict=True):
                    gs.append(_eq(v, vs[0]))
            else:
                kw[dest] = b.dim(*vs)
                _laws(b, guards, vs, kw[dest].size)
            for gs, v in zip(guards, vs, strict=True):
                gs.extend((_eq(type(v).__name__, "int"), f"pos/{max(0, v)}"))
            continue
        if name in s.factors:
            kw[name], kw["base_" + name] = b.factor(*vs), float(vs[0])
            _laws(b, guards, vs, kw[name])
            continue
        if name == s.rate and s.effect in ("coordinate", "example"):
            continue
        for gs, v in zip(guards, vs, strict=True):
            gs.append(_eq(v, dict(s.required).get(name, vs[0])))
        if name not in (*dict(s.required), *s.implicit, *s.switch[:1], s.mask):
            kw[name] = vs[0]
    if s.literals:
        slots = [_literal(args[slot.name][0]) for slot in s.literals
                 if (not slot.enabled or args[slot.enabled][0])
                 and (not slot.replaced or args[slot.replaced][0] is None)]
        guards[0].append("lit/" + ",".join(slots))
    return kw


def _observations(s, b, node, args, guards):
    values = {}
    for name in s.tensors:
        raw = args[name][0]
        if raw is not None:
            values[name] = b.val(raw)
    for k, gs in enumerate(guards):
        gs.append(_eq(id(b.groups[node.name][k].target), id(s.resolve())))
        for name in (*s.traced, *s.buffer[:1]):
            raw = args[name][k]
            gs.extend((_eq(getattr(raw, "name", raw), getattr(args[name][0], "name", args[name][0])),
                       _eq(raw is None, args[name][0] is None)))
    if s.zero_like:
        name, peer = s.zero_like
        if values[name].kind == "const":
            raw = args[name][0]
            source = b.table_source(raw)
            guards[0].extend((_eq(b.fixed_reads(source, zero=True), True), _eq(b.shapes(raw), b.shapes(args[peer][0]))))
            for gs, record in zip(guards, b.exact_records, strict=True):
                gs.append(_eq(record[source.name].count_nonzero().item(), 0))
            ref = values[peer]
            values[name] = replace(ref, tensor=b.g.zero(ref.tensor, node.name + "_" + name))
    for value in values.values():
        roles = tuple(a.role for a in value.axes)
        guards[0].extend((_eq(value.kind, "float"), _eq(roles[:len(s.leading)], s.leading)))
        if s.pairs:
            guards[0].append(_eq(roles[-2:], ("pos", "pos")))
        if s.insert is not None:
            guards[0].append(_eq(roles[s.insert:], ("feat",) * (len(roles)-s.insert)))
    if s.even:
        name, axis = s.even
        for gs, size in zip(guards, b.sizes(args[name][0], axis), strict=True):
            gs.append(f"even/{size}")
    return values


def _propose(s, primitive, b, node, args, guards, values):
    from ..frontend import Value
    from ..primitives.base import visible_counts, MASKED
    kw = _formals(s, b, args, guards)
    kw["name"] = node.name
    x = values[s.tensors[0]]
    if s.effect == "objective":
        return x, None, [], [], []
    if s.effect in ("coordinate", "example"):
        rates, training = args[s.rate], args["training"]
        y = b.bind_dropout(node, x, rates, training, s.effect)
        for gs, p, train in zip(guards, rates, training, strict=True):
            n, d = p.as_integer_ratio()
            gs.extend((_eq(type(train).__name__, "bool"), _eq(n, abs(n)),
                       f"rate/{abs(n)}/{d}/{int(train)}/{int(y is not x)}"))
        if y is not x:
            odds = [Fraction(p) / (1 - Fraction(p)) for p in rates]
            _laws(b, guards, odds, y.tensor.producer.factor, power=2)
        return y, None, [], [], []
    for dest, name, i in s.axes:
        guards[0].append(_eq(values[name].axes[i].role, "feat"))
        kw[dest] = values[name].axes[i].dim
    owner = None
    if s.param:
        name, dest = s.param
        weight = b.val(args[name][0])
        kw[dest] = False
        if weight is not None:
            guards[0].append(_eq((weight.kind, weight.parameter_map, weight.detached), ("param", None, False)))
            owner = weight.param
            if s.shared:
                owner = b.parameter_owner(owner, b.params[0][owner])
                kw["name"] = b.use_name(owner, node.name)
            b.record_param(owner, b.params[0][owner])
            kw[dest], kw["zero_init"] = owner, b.is_zero(owner)
            for key, i in s.dims:
                kw[key] = b.dim(*b.sizes(args[name][0], i))
    if s.blocked:
        guards[0].extend((_eq(x.axes[s.blocked[0]].role, "pos"), _eq(x.axes[-1].role, "feat")))
    if s.mask:
        raw = args[s.tensors[0]][0]
        shown = b.traced_pair_counts(visible_counts(x.tensor, MASKED), b.sizes(raw, -2), b.sizes(raw, -1))
        kw.update(mask="causal" if args[s.mask][0] else "none", keys=shown.keys, queries=shown.queries)
    axes = _render(s, b, node, args, values, guards, kw)
    counts, buffers = [], []
    if owner:
        raw, placed = (args[s.use_at][0], values[s.use_at].axes) if s.use_at else (node, axes)
        counts = b.use_counts(raw.name, tuple(i for i, a in enumerate(placed) if a.role == "feat"))
        uses = b.factor(*counts)
        _laws(b, guards, counts, uses)
        if s.counted:
            kw.update(uses=uses, base_uses=counts[0])
    pairs = _broadcast(b, node, s, args, values, kw, guards) if s.broadcast else []
    if s.buffer:
        name, peer, i, divisor, moving = s.buffer
        buf = args[name][0]
        if buf is not None:
            buffers = [_buffer(m, r, a) for m, r, a in zip(b.models, b.records, args[name], strict=True)]
            sizes = b.sizes(args[peer][0], i)
            for gs, (target, n), size, shape in zip(guards, buffers, sizes, b.shapes(buf), strict=True):
                gs.append(_eq(shape, (1,) * (len(shape) - 1) + (n,)))
                gs.extend((_eq(target, buffers[0][0]), _eq(type(target).__name__, "str"), _eq(n * divisor, size)))
            kw["buffer"] = buffers[0][0]
            if moving:
                kw["selection_bias"] = True
    for slot in s.literals:
        if slot.replaced and args[slot.replaced][0] is not None:
            kw.pop(slot.name, None)
    kw.update((dict(s.rename).get(name, name), v.tensor) for name, v in values.items())
    y = getattr(b.g, primitive.kind)(**kw)
    if buffers and not moving:
        b.attach_family(y.producer, values[peer], args[peer][0], kw["buffer"])
    if owner and not s.counted:
        y.producer.attrs["uses"] = uses
    if s.broadcast:
        carrier = values[s.broadcast[1]]
        order = tuple(k for r in ("batch", "pos", "feat") for k, a in enumerate(carrier.axes) if a.role == r)
        if order != tuple(range(len(order))):
            y.producer.attrs["values_order"] = order
    return Value(y, axes), owner, counts, buffers, pairs


def _bind(s, primitive, b, node, args, guards, values, result, owner, counts, buffers, pairs):
    x = values[s.tensors[0]]
    identity = result is x
    op = result.tensor.producer
    if identity:
        out = term.Input(term.laid_out(x.tensor, term.features(x.tensor.dims)), 0)
        inputs = (x.tensor,)
        guards[0].append("pass")
    else:
        out = term_for(primitive, op).out
        inputs = op.inputs
    guards[0].append(_eq(len(inputs), len(values)))
    nodes = term.walk(out, auxiliary=True)
    leaves = {_source(t): t for t in nodes}
    active = not identity and s.effect in ("coordinate", "example")
    draw_key = "draw" + _atom(s.effect)
    guards[0].append("draw/" + (draw_key if active else ""))
    if active:
        law = leaves[draw_key].law
        rate = float(args[s.rate][0])
        guards[0].extend((_eq(id(type(law)), id(Inverted)), _eq(law.attention_layout, False),
                          _eq(id(law.factor), id(op if op.factor.powers else None)),
                          _eq(law.rate, rate if op.factor.powers else probability(rate, 1.0))))
    # Bind only axes in this call. Do not invert the graph-wide Dim table per op.
    sizes = {b.dims[args[name]]: args[name] for name, _ in s.sizes if args[name] in b.dims}

    def record_sizes(raw, dims, skip=()):
        columns = zip(*b.shapes(raw), strict=True)
        kept = (col for i, col in enumerate(columns) if i not in skip)
        for d, col in zip(dims, kept, strict=True):
            if d is not None:
                guards[0].append(_eq(id(d), id(b.dims.get(col))))
                sizes[d] = col

    skips = {s.broadcast[0]: pairs} if s.broadcast else {}
    for name, value in values.items():
        record_sizes(args[name][0], (a.dim for a in value.axes), skips.get(name, ()))
    record_sizes(node, (a.dim for a in result.axes))
    if owner:
        record_sizes(args[s.param[0]][0], op.param.shape)

    for k, (gs, record) in enumerate(zip(guards, b.records, strict=True)):
        ports, extents = [], {}

        def extent(label):
            if isinstance(label.extent, term.Dim):
                return sizes[label.extent][k]
            if label.dim is not None:
                return sizes[label.dim][k]
            return extents.get(label, 0)

        def axes_of(value, raw, skip=()):
            shape = [n for j, n in enumerate(record[raw.name].shape) if j not in skip]
            return [(a.role, a.dim, n) for a, n in zip(value.axes, shape, strict=True)]

        def expose(key, observed, bound, axes, pair=False):
            labels = out.labels if key == "out" else leaves[key].labels
            placed = axes[:1] + axes[-2:] + axes[1:-2] if pair else axes
            for label, (_, _, n) in zip(labels, placed):
                extents.setdefault(label, n)
            return _port(key, observed, bound, axes, pair)

        for j, (name, value) in enumerate(values.items()):
            axes = axes_of(value, args[name][0], skips.get(name, ()))
            ports.append(expose(f"i{j}", id(value.tensor), id(inputs[j]), axes, s.pairs))
        axes = axes_of(result, node)
        output = expose("out", id(result.tensor), id(x.tensor if identity else op.output), axes, s.pairs)
        if active:
            draw = axes if s.effect == "coordinate" else axes[:1]
            ports.append(expose(draw_key, node.name, op.output.name, draw))
        if owner:
            p = op.param
            slots = tuple((side, j) for side in ("group_dims", "out_dims", "in_dims")
                          for j in range(len(getattr(p, side))))
            shape = record[args[s.param[0]][0].name].shape
            gs.append(_eq(tuple(shape), tuple(b.params[k][owner].shape)))
            stored = [("feat", d, n) for d, n in zip(p.shape, shape, strict=True)]
            ports.append(expose(_param(slots), owner, p.name, stored))
        if buffers:
            target, n = buffers[k]
            key = f"buf{int(s.buffer[-1])}"
            label, = leaves[key].labels
            ports.append(expose(key, target, op.attrs.get("buffer"), [(ROLES[label.sort], label.dim, n)]))
        at = f"i{list(values).index(s.use_at)}" if s.use_at else "out"
        _submit(node.name, ports, output, program(out, extent), gs, at if counts else "-", counts[k] if counts else 0)


def trace(primitive, surfaces, builder, node, transaction: Callable[[], AbstractContextManager]):
    """The transaction covers builder side effects too (uses, pair reads, owners and staged laws)."""
    from ..objectives import Objective
    _require(core.available(), f"{node.name}: {core.UNAVAILABLE.name}")
    s, = (s for s in surfaces if s.resolve() is node.target)
    with transaction():
        _require(len(builder.models) == len(builder.records) == len(builder.groups[node.name]) > 0,
                 f"{node.name}: incomplete observations")
        try:
            args = _arguments(s, builder, node)
            guards = [[] for _ in builder.records]
            values = _observations(s, builder, node, args, guards)
            proposal = _propose(s, primitive, builder, node, args, guards, values)
            _bind(s, primitive, builder, node, args, guards, values, *proposal)
            y = proposal[0]
            if s.effect == "objective":
                builder.g.loss(y.tensor, Objective("cross_entropy", "sum" if y.tensor.dims else None, "mean", "mean"))
                builder.traced.objective_tensors[node.name] = y.tensor.name
                if (roles := y.loss_roles()) is not None:
                    builder.traced.loss_roles[node.name] = roles
            return y
        except (KeyError, AttributeError, IndexError, TypeError, ValueError, ArithmeticError) as error:
            _require(False, f"{node.name}: unsupported surface binding: {error}")
