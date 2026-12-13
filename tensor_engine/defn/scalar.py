"""The scalar projection of a definition. The codec supplies the DAG and rounds row measurements
in the kernel dtype. Signs, floors and divisor decisions live in Core/Scalar and Core/ScalarTerm."""
from __future__ import annotations

import math
from collections import Counter
from numbers import Real
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .. import core
from ..errors import DerivationError
from ..activations import ACTIVATIONS
from . import contractions, term


# A replacement executor under an old registry key does not inherit the original function's guarantees.
_KERNELS = {name: act.torch for name, act in ACTIVATIONS.items()}


def machine_epsilon(ctx):
    """The machine epsilon literal, resolved at execution, not at trace."""
    import torch
    return torch.finfo(ctx.dtype).eps


def _function(t):
    name = t.fn.partition("@")[0]
    if name in _KERNELS and ACTIVATIONS[name].torch is not _KERNELS[name]:
        return "?"
    return core._name(name)


@dataclass(frozen=True)
class Facts:
    safe: bool = False
    floor: bool | core.Unknown | None = None
    dominated: bool = False
    rms: bool = False
    keeps: bool | None = None
    lower: str | None = None
    upper: str | None = None
    bounds: tuple[int, int] | None = None


def _list(items):
    items = list(items)
    return " ".join(map(str, (len(items), *items)))


def _number(x):
    return core._fraction(Fraction(x))


def program(op, defn, floors=None, ceilings=None, precision="exact", shapes=()):
    """Reuse the wire DAG while the graph is immutable, never across derivations."""
    from ..primitives.base import scoped_memo
    memo = scoped_memo("scalar programs")
    key = op, defn.out, tuple(floors or ()), tuple(ceilings or ()), precision, shapes
    if key not in memo:
        nodes = term.walk(defn.out)
        memo[key] = _encode(op, nodes, floors, ceilings, precision, shapes)
    return memo[key]


def _encode(op, nodes, floors, ceilings, precision, shapes):
    from ..primitives import of
    from ..primitives.base import every_entry, unknown_value
    from .mask import Inverted
    index = {x: j for j, x in enumerate(nodes)}
    slots = {s: a for t in nodes if isinstance(t, term.Rec) for s, a in zip(t.at, t.args)}
    labels = {lab: i for i, lab in enumerate(dict.fromkeys(l for t in nodes for l in t.labels))}

    def axis(lab):
        return labels.setdefault(lab, len(labels))

    tables = {}

    def coordinate(x):
        if isinstance(x, term.Label):
            return axis(x), 0
        if isinstance(x, tuple) and len(x) == 3 and x[0] == "table" and isinstance(x[2], term.Label):
            return axis(x[2]), tables.setdefault(tuple(x[1]), len(tables) + 1)
        return None

    def converted(x):
        if precision == "exact":
            return x
        import torch
        formats = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        dtype = next(t for t in formats if str(t) == f"torch.{precision}")
        return torch.as_tensor(float(x) if isinstance(x, Real) else x, dtype=dtype).tolist()

    def literal(x):
        value = converted(x)
        return _number(value) if math.isfinite(value) else None

    def extent(l):
        if isinstance(l.extent, int):
            return l.extent
        return l.dim.extent if l.dim else None

    def positive_extent(lab, n):
        if n is not None:
            return n > 0
        if lab.dim is not None or lab.sort in (term.ENTRIES, term.KEY):
            return True
        if lab.extent in ("infer", "unplaced") or isinstance(lab.extent, term.Label):
            return False
        from ..index_maps import at_least
        return at_least(lab.extent, 1)

    def signed(value):
        def numeric(v):
            return isinstance(v, Real) and math.isfinite(v)

        if not every_entry(value, numeric):
            return "_ 0 0"
        value = converted(value)
        if not every_entry(value, math.isfinite):
            return "_ 0 0"
        lower = ("positive" if every_entry(value, lambda v: v > 0) else
                 "negative" if every_entry(value, lambda v: v < 0) else
                 "nonnegative" if every_entry(value, lambda v: v >= 0) else "_")
        return f"{lower} {int(every_entry(value, lambda v: v <= 0))} 0"

    def prefix_source(t):
        # The inclusive prefix contains the diagonal; a product keeps its payload's zero there.
        if not isinstance(t, term.Red) or t.how != "prod" or len(t.over) != 1 or t.groups != 1:
            return None
        match t.arg:
            case term.Co(fn="where", args=(term.Pred(pred=("<=", i, j)), payload, term.Const(value=1))):
                if (i,) == t.over and i in payload.labels and j in t.labels and j.extent == i:
                    return payload
        return None

    from .movement import count_mask, winner_source
    from ..primitives.base import unmasked
    copies = {}
    counts = set()
    rows = {}
    # Positive entries of a finite, unmasked exponential row stay positive when divided
    # by any nonempty sum of their own entries. This witness is not a uniform floor.
    strict = {}
    for node in nodes:
        if source := winner_source(op, node):
            copies[node] = source
        if count_mask(op, node):
            counts.add(node)
        if node is not nodes[-1] and (parts := contractions.normalized(node)):
            source, axis_label, sink = parts
            if (sink is None and isinstance(source, term.Input) and axis_label.sort == term.FEATURE
                    and positive_extent(axis_label, extent(axis_label)) and unmasked(op.inputs[source.index])):
                rows[node] = source
                if precision == "exact":
                    strict[node] = source
        if precision != "exact":
            continue
        match node:
            case term.Co(fn="add", args=(a, term.Const(labels=(), value=eps))) if a in strict:
                value = eps.op.attrs[eps.attribute] if isinstance(eps, term.Numeric) else eps
                if isinstance(value, Real) and math.isfinite(value) and value >= 0:
                    strict[node] = strict[a]
            case term.Red(how="sum", arg=a, over=axes, groups=1) if a in strict:
                if all(positive_extent(l, extent(l)) for l in axes):
                    strict[node] = strict[a]
            case term.Co(fn="div", args=(a, b)) if a in strict and strict.get(b) is strict[a]:
                rows[node] = strict[node] = strict[a]

    def instruction(t):
        if t in copies:
            return "copy"
        if t in counts:
            return "leaf positive 0 0"
        if t in rows:
            return "row"
        if isinstance(t, term.Input):
            k = t.index
            producer = op.inputs[k].producer
            bounds = of(producer).value_bounds(producer) if producer and floors else None
            interval = "0" if bounds is None else f"1 {int(bounds[0])} {int(bounds[1])}"
            lower = floors[k] if floors else None
            return f"in {k} {lower or '_'} {int(bool(ceilings and ceilings[k]))} {interval}"
        if isinstance(t, term.Param):
            fixed = not op.param.zero_init and unknown_value(op) is None
            view = op.attrs.get("parameter_map")
            direction = None if view is None else view.sign
            lower = "nonnegative" if direction == 1 else "_"
            return f"param {len(op.inputs)} {int(fixed)} {lower} {int(direction == -1)} 0"
        if isinstance(t, term.Const):
            if isinstance(t.value, term.CountRatio):
                return "leaf positive 0 0"
            if isinstance(t.value, term.Numeric) and precision == "exact":
                return "leaf " + signed(t.value.op.attrs[t.value.attribute])
            if t.value is machine_epsilon:
                return "eps"
            if not isinstance(t.value, Real):
                value = signed(t.value)
                if value == "nonnegative 1 0":
                    return "const " + _number(0)
                return "leaf " + value
            value = t.value
            if math.isinf(value) and value < 0:
                return "mask"
            q = literal(value)
            return "const " + q if q is not None else "?"
        if isinstance(t, term.Pred) and len(t.pred) == 3 and t.pred[0] in ("=", "<="):
            l, r = map(coordinate, t.pred[1:])
            if l and r:
                return f"rel {t.pred[0]} {l[0]} {r[0]} {l[1]} {r[1]}"
        if isinstance(t, term.Fac):
            return "leaf " + signed(op.attrs.get("base_factor", 1.))
        if isinstance(t, term.Draw) and isinstance(t.law, Inverted):
            return "leaf nonnegative 0 0"
        if isinstance(t, term.Pred) and t.pred[0] == "size":
            lab = t.pred[1]
            # A nonempty modular read cannot index an empty source.
            indexed = any(isinstance(n, term.Move) and isinstance(n.ix, term.Mod) and n.ix.axis == lab
                          and isinstance(n.ix.extent, term.Label) and n.ix.extent.dim is not None for n in nodes)
            if indexed or positive_extent(lab, extent(lab)):
                return "leaf positive 0 0"
        if isinstance(t, (term.Buf, term.Pred)):
            return "leaf _ 0 0"
        if isinstance(t, term.Co):
            if t.fn == "clamp":
                q = literal(t.attr)
                return "clamp " + q if q is not None else "?"
            if t.fn == "mul" and len(t.args) == 2:
                a, b = t.args
                if (isinstance(a, term.Input) and isinstance(b, term.Input) and a.labels == b.labels
                        and op.inputs[a.index] is op.inputs[b.index]):
                    return "square"
            return "co " + _function(t)
        if isinstance(t, term.Red):
            sizes = [extent(lab) for lab in t.over]
            # A tape supplies a count even where a symbolic position extent can vanish.
            if shapes and isinstance(t.arg, term.Input):
                shape = shapes[t.arg.index]
                axes = _row_axes(t.arg.labels, t.over, len(shape), bool(t.axes))
                if axes is not None:
                    sizes = [shape[i] for i in axes]
            nonempty = (prefix_source(t) is not None
                        or all(positive_extent(lab, n) for lab, n in zip(t.over, sizes)))
            local = all(lab.sort == term.FEATURE for lab in t.over)
            one = prefix_source(t) is None and None not in sizes and math.prod(sizes) == t.groups
            return f"red {t.how} {_list(map(axis, t.over))} {int(local)} {int(one)} {t.groups} {int(nonempty)}"
        if isinstance(t, term.Sel):
            if t.finite:
                return f"finite {axis(t.along)}"
            # Variable selections run only at validated positive counts.
            count = t.executed_k if isinstance(t.executed_k, int) else 1
            return f"sel {axis(t.along)} {max(0, count)}"
        if isinstance(t, term.Ein):
            return "ein"
        if isinstance(t, term.Rec):
            return "loop"
        if isinstance(t, term.Slot):
            return "alias" if t in slots else "state"
        if isinstance(t, term.Stop):
            return "stop"
        if isinstance(t, term.Fold):
            return "fold"
        if isinstance(t, term.Move) and isinstance(t.ix, term.Cat):
            return "cat"
        if isinstance(t, term.Move) and isinstance(t.ix, (term.Gat, term.Mod, term.Drop)):
            return "copy"
        if isinstance(t, term.Move) and isinstance(t.ix, term.Radix):
            return "radix"
        if isinstance(t, term.Move) and (isinstance(t.ix, term.Bc) or
                                         isinstance(t.ix, term.Aff) and not t.ix.fill):
            return "patch"
        if isinstance(t, term.Move) and isinstance(t.ix, term.Aff):
            if all(isinstance(n, int) and n <= 0 for n in (t.ix.lo, t.ix.hi)):
                return "copy"
            return "fill"
        return "?"

    def args(t):
        if t in copies:
            return (copies[t],)
        if t in counts:
            return ()
        if t in rows:
            return (rows[t],)
        if source := prefix_source(t):
            return (source,)
        if isinstance(t, term.Fold):
            return t.step, t.stream
        if t in slots:
            return (slots[t],)
        if isinstance(t, term.Rec):
            return t.next, t.out
        return t.operands

    wire = _list(f"{instruction(t)} {_list(index[a] for a in args(t))}" for t in nodes)
    axes = " ".join(_list(map(axis, t.labels)) for t in nodes)
    return nodes, f"{len(op.inputs)} {len(labels)} {wire} {axes}", labels


@lru_cache(maxsize=16384)
def _reply(request):
    safe, floor, dominated, rms, keeps, lower, upper, *bounds = core.ask(request).split()
    return Facts(safe == "1", None if floor == "_" else floor == "1", dominated == "1", rms == "1", keeps == "1",
                 None if lower == "_" else lower, "nonpositive" if upper == "1" else None,
                 None if bounds == ["_"] else tuple(map(int, bounds)))


def require_scalar():
    """A missing decision cannot certify a live path or an eps-free normalisation."""
    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: structural zeros and norm floors require scalar analysis")


def _top(*args):
    return Facts(floor=core.UNKNOWN)


@core.verified(_top)
def scalar(op, defn, floors=None, ceilings=None, zeros=(), precision="exact"):
    nodes, wire, _ = program(op, defn, floors, ceilings, precision)
    return _reply(f"scalar {precision} {_list(map(int, zeros))} {wire} {_visibility(op, nodes)} 0 0")


def _operands(out):
    """The ports of a product at one physical coordinate. Never identify two gathered entries."""
    if isinstance(out, term.Co) and out.fn == "mul" and all(
            isinstance(a, term.Input) and a.labels == out.labels for a in out.args):
        return tuple(a.index for a in out.args)
    return ()


def powers(inputs):
    """Counts of repeated tensor leaves, sharing the graph rather than expanding the product."""
    from ..primitives import of
    from ..primitives.base import scoped_memo, term_for
    if not core.available():
        return None
    seen = scoped_memo("pointwise powers")
    stack = list(inputs)
    while stack:
        x = stack[-1]
        if x in seen:
            stack.pop()
            continue
        op = x.producer
        slots = _operands(term_for(of(op), op).out) if op is not None else ()
        if not slots:
            seen[x] = Counter({x: 1})
        elif pending := [op.inputs[i] for i in slots if op.inputs[i] not in seen]:
            stack.extend(pending)
        else:
            seen[x] = sum((seen[op.inputs[i]] for i in slots), Counter())
    counts = sum((seen[x] for x in inputs), Counter())
    repeated, even = core.ask("scalar.powers " + _list(counts.values()))
    return repeated == "1", even == "1"


def lower(op, defn, floors, precision="exact"):
    row = contractions.scaled_sum(defn.out)
    if row and precision == "exact" and core.available():
        from ..exponents import ONE
        red = row[0]
        if red.how == "sum" and all(l.dim is not None for l in red.over):
            count = sum((l.terms for l in red.over), ONE)
            fixed = op.factor is not None
            stable = fixed and (-count).le(op.factor)
            positive = op.attrs.get("base_factor", 1.0) > 0
            source = floors[red.arg.index] or "_"
            nn, pos = core.ask(f"scalar.scaled {source} 0 0 {int(fixed)} {int(positive)} {int(stable)}")
            return "positive" if pos == "1" else "nonnegative" if nn == "1" else None
    bound = scalar(op, defn, floors, None, (), precision).lower
    if bound is None and (slots := _operands(defn.out)):
        facts = powers([op.inputs[i] for i in slots])
        if facts is not None and facts[1]:
            return "nonnegative"
    return bound


def _visibility(op, nodes):
    from ..primitives.base import visible_keys
    shown = visible_keys(op.inputs[0]) if any(isinstance(t, term.Red) and t.how == "max" for t in nodes) else None
    masked = shown is not None and shown.hidden == "-inf"
    key_rows = all(l.sort == term.KEY for t in nodes if isinstance(t, term.Red) and t.how == "max" for l in t.over)
    empty = shown is not None and (not key_rows or shown.empty or shown.pairs is None)
    return f"{int(masked)} {int(empty)}"


def _rows(request, a, b, statistic):
    import torch

    raw = torch.stack((a, b), -1).reshape(-1, 2)
    finite = raw.isfinite().all(-1)
    pairs, inverse = torch.unique(raw[finite], dim=0, return_inverse=True)

    def evidence(x, y):
        pair = f"1 {_number(x)} {_number(y)}"
        return f"0 {pair}" if statistic else f"{pair} 0"

    bits = core.ask(request + _list(["0 0", *(evidence(*pair) for pair in pairs.tolist())]))
    result = torch.tensor([b == "1" for b in bits], device=a.device)
    index = torch.zeros_like(finite, dtype=torch.long)
    index[finite] = inverse + 1
    return result[index].reshape(a.shape)


def _row_axes(labels, over, rank, explicit=False):
    """A row probe may omit positions before a feature suffix, never an explicitly numbered axis."""
    if len(labels) == rank and term.UNPLACED not in labels:
        return tuple(labels.index(lab) for lab in over)
    if explicit:
        return None
    suffix = tuple(reversed(labels))
    axes = tuple(suffix.index(lab) for lab in over)
    if not axes or max(axes) >= rank or any(lab.sort != term.FEATURE for lab in suffix[:max(axes) + 1]):
        return None
    return tuple(rank - 1 - i for i in axes)


def _measure(request, nodes, step):
    import torch

    from ..torch_ops import per_group
    from .run import _Interpreter, _aligned, _axis, _spread
    for idx, t in enumerate(nodes):
        if isinstance(t, term.Red) and t.how == "max" and t.first is None:
            # The maximum witnesses a finite key. Unknown logits are finite; -inf is structural.
            data = [x.masked_fill(x.isnan(), 0) for x in step.constants]
            labels = next(n.labels for n in nodes if isinstance(n, term.Input))
            if isinstance(t.arg, term.Input) and t.groups == 1 and all(l.sort == term.FEATURE for l in t.over):
                row = data[t.arg.index]
                axes = _row_axes(t.arg.labels, t.over, row.ndim, bool(t.axes))
                if not axes or any(row.shape[i] == 0 for i in axes):
                    return False
                maxima = row.amax(axes, keepdim=True)
                return _rows(f"{request}{idx} ", maxima, maxima, False)
            # A row probe may omit the trailing feature axes, never the query or key.
            pad = max(0, len(labels) - data[0].ndim) if any(l.sort == term.KEY for l in labels) else 0
            if pad and any(l.sort != term.FEATURE for l in labels[-pad:]):
                return False
            data[0] = data[0].reshape(*data[0].shape, *((1,) * pad))
            interp = _Interpreter(step.op, data, None, step.ctx)
            for x in nodes:
                if isinstance(x, term.Input):
                    interp.value(x)
            maxima = interp.value(t)
            layout = _spread(data[0], labels)
            axes = [(next((l for l in t.labels if l.extent == lab), lab), n) for lab, n in layout.axes]
            rows = _aligned(maxima, axes)
            if pad:
                rows = rows.reshape(rows.shape[:-pad])
            evidence = _rows(f"{request}{idx} ", rows, rows, False)
            if group := contractions.grouped_row(nodes[-1]):
                # The dense table reduction multiplies by zero outside each group, including NaN times zero.
                return evidence.all(_axis(layout, group[0]), keepdim=True).expand_as(evidence)
            return evidence
        if isinstance(t, term.Sel) and not t.finite:
            # Bound the selected scores by the whole unbiased row. Mixed signs leave the sum unknown.
            scores = next((x for x in nodes if isinstance(x, term.Input) and x.index == 0), None)
            if scores is None or t.along not in scores.labels:
                return False
            row = step.constants[0].to(getattr(step.ctx, "dtype", step.constants[0].dtype))
            axes = _row_axes(scores.labels, (t.along,), row.ndim)
            if axes is None:
                return False
            axis, = axes
            return _rows(f"{request}{nodes.index(scores)} ", row.amin(axis), row.amax(axis), False)
        if not (isinstance(t, term.Red) and isinstance(t.arg, term.Co) and t.arg.fn == "sq"):
            continue
        x = t.arg.args[0]
        source = contractions.centred_source(t)
        centre = source is not None
        if not centre:
            source = x
        if not isinstance(source, term.Input):
            return False
        row = step.constants[source.index].to(step.ctx.dtype)
        axes = _row_axes(source.labels, t.over, row.ndim, bool(t.axes))
        if axes is None:
            return False
        split = None if t.groups == 1 else (next(i for i, lab in zip(axes, t.over) if lab.sort == term.FEATURE),
                                           t.groups)

        def measure(group, dims):
            ms = group.square().mean(dims, keepdim=True)
            data = group - group.mean(dims, keepdim=True) if centre else group
            stat = data.square().mean(dims, keepdim=True)
            return _rows(f"{request}{idx} ", stat, ms * torch.finfo(group.dtype).eps, True).expand_as(group)

        return per_group(row, axes, split, measure)
    return _reply(request + "0 0").safe


def _window_guard(op, logits, axis, step):
    """A window normalization has a finite witness in a whole unmasked part or a measured slot."""
    from ..primitives.base import unmasked
    if step is None:
        parts = logits.args if isinstance(logits, term.Move) and isinstance(logits.ix, term.Cat) else (logits,)
        for part in parts:
            finite = True
            for t in term.walk(part):
                if isinstance(t, term.Input):
                    finite &= unmasked(op.inputs[t.index])
                elif isinstance(t, term.Move):
                    finite &= not isinstance(t.ix, term.Aff) or math.isfinite(t.ix.fill)
                elif not (isinstance(t, term.Param) or isinstance(t, term.Co) and t.fn == "add"):
                    finite = False
            if finite:
                return True
        return False

    from .run import _Interpreter, _axis
    data = [x.masked_fill(x.isnan(), 0) for x in step.constants]
    w = None if step.w_shape is None else data[0].new_zeros(step.w_shape)
    if w is None and op.param is not None:
        return False
    value = _Interpreter(op, data, w, step.ctx).value(logits)
    return value.tensor.isfinite().any(_axis(value, axis))


def divisor(op, defn, z, step):
    from ..primitives.base import entry_floor
    if step is None:
        require_scalar()
    if not core.available():
        return False
    out = defn.out
    if (isinstance(out, term.Red) and out.how == "sum" and isinstance(out.arg, term.Co)
            and out.arg.fn == "mul" and contractions.window(*out.arg.args)):
        scores, axis, _ = contractions.normalized(out.arg.args[0])
        if out.over == (axis,):
            return _window_guard(op, scores, axis, step)
    ctx = step.ctx if step else None
    precision = str(getattr(ctx, "dtype", "exact")).split(".")[-1]
    shapes = tuple(map(tuple, step.shapes)) if step is not None else ()
    nodes, wire, _ = program(op, defn, precision=precision, shapes=shapes)
    signs = any(isinstance(t, term.Sel) or isinstance(t, term.Co) and t.fn == "sqrt" and
                isinstance(t.args[0], term.Input) for t in nodes)
    if signs:
        _, wire, _ = program(op, defn, [entry_floor(t, precision) for t in op.inputs],
                             precision=precision, shapes=shapes)
    request = f"scalar {precision} {_list(map(lambda v: int(bool(v)), z))} {wire} "
    request += _visibility(op, nodes) + " "
    global_facts = _reply(request + "0 0")
    if step is None or global_facts.floor:
        return global_facts.safe
    return _measure(request, nodes, step)


@dataclass(frozen=True)
class Jet:
    zero: bool
    changes: bool
    dead: tuple[bool, ...]


@lru_cache(maxsize=16384)
def _jet(request):
    zero, changes, *dead = (b == "1" for b in core.ask(request))
    return Jet(zero, changes, tuple(dead))


def jet(op, defn, z, pz, d=(), z1=(), dp=False):
    """The first differential and finite step, conditional on both divisor guards."""
    start = [*z, *([bool(pz)] if op.param else [])]
    require_scalar()
    finish = [*z1, *([bool(pz) and not dp] if op.param else [])] if z1 else start
    moved = [*d, *([dp] if op.param else [])] if d else [False] * len(start)
    _, wire, _ = program(op, defn)
    flags = " ".join(_list(map(int, row)) for row in (start, finish, moved))
    return _jet(f"scalar.jet {flags} {wire}")


def uniform(defn, values):
    from ..uniform_value import Uniform
    if not core.available():
        return None
    t = defn.out
    if isinstance(t, term.Co) and t.fn in ("add", "sub", "mul"):
        import operator
        fn = getattr(operator, t.fn)
        a, b = t.args
        if isinstance(a, term.Input) and isinstance(b, term.Const) and not b.labels and isinstance(b.value, Real):
            v = values[a.index]
            if v is not None and math.isfinite(b.value):
                return v.through(lambda x: fn(x, b.value), fn(v.exact, Fraction(b.value)))
    if isinstance(t, term.Co) and len(t.args) == 1 and isinstance(t.args[0], term.Input):
        v = values[t.args[0].index]
        if v is not None:
            points = _list(_number(x) for x, _ in v.points())
            reply = core.ask(f"scalar.flat {_function(t)} {points}")
            if reply != "_":
                exact, *executed = reply.split()
                return Uniform(Fraction(exact), tuple(float(Fraction(x)) for x in executed))
    return None
