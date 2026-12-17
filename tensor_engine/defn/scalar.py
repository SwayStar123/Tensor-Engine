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
from ..activations import ACTIVATIONS
from . import contractions, term
from .memo import dependent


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


def _extent(lab):
    if isinstance(lab.extent, int):
        return lab.extent
    return lab.dim.extent if lab.dim else None


def _nonempty(lab) -> bool:
    """Whether a reduced label has a positive extent at every build (the core's sums assume a nonempty support)."""
    n = _extent(lab)
    if n is not None:
        return n > 0
    if lab.dim is not None or lab.sort in (term.ENTRIES, term.KEY):
        return True
    if lab.extent in ("infer", "unplaced") or isinstance(lab.extent, term.Label):
        return False
    from ..index_maps import at_least
    return at_least(lab.extent, 1)


def program(op, defn, floors=None, ceilings=None, precision="exact"):
    """Reuse the wire DAG while the graph is immutable, never across derivations."""
    return _encode(op, defn.out, tuple(floors or ()), tuple(ceilings or ()), precision)


def _dtype(precision: str):
    """The kernel dtype named ``precision``."""
    import torch
    return next(t for t in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                if str(t) == f"torch.{precision}")


@dependent
def _encode(op, out, floors, ceilings, precision):
    from ..primitives import of
    from ..primitives.base import unknown_value
    nodes = term.walk(out)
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

    def literal(x):
        if precision != "exact":
            import torch
            x = float(torch.tensor(float(x), dtype=_dtype(precision)))
        return _number(x) if math.isfinite(x) else None

    def table(value, fixed=True):
        """A table's wire: its entries' sign as executed; a non-finite one is no leaf. ``fixed``: the same in both
        executions a change compares (else a buffer updated between steps)."""
        sign = "0 0 0 0"
        if not callable(value):
            import torch
            x = torch.as_tensor(value, dtype=torch.float64)
            if precision != "exact":
                x = x.to(_dtype(precision)).double()
            if not x.isfinite().all():
                return "?"
            if x.numel():
                lo, hi = x.min().item(), x.max().item()
                sign = f"{int(lo >= 0)} {int(hi <= 0)} {int(lo > 0)} {int(hi < 0)}"
        return f"leaf {sign} {int(fixed)}"

    def instruction(t):
        if isinstance(t, term.Input):
            k = t.index
            producer = op.inputs[k].producer
            bounds = of(producer).value_bounds(producer) if producer and floors else None
            interval = "0" if bounds is None else f"1 {int(bounds[0])} {int(bounds[1])}"
            lower = floors[k] if floors else None
            return f"in {k} {lower or '_'} {int(bool(ceilings and ceilings[k]))} {interval}"
        if isinstance(t, term.Param):
            if floors and (mapping := op.attrs.get("parameter_map")) is not None:
                return f"leaf {int(mapping.sign == 1)} {int(mapping.sign == -1)} 0 0 0"
            fixed = not op.param.zero_init and unknown_value(op) is None
            return f"param {len(op.inputs)} {int(fixed)}"
        if isinstance(t, term.Const):
            if t.value is machine_epsilon:
                return "eps"
            if not isinstance(t.value, Real):
                return table(t.value)
            value = t.value
            if math.isinf(value) and value < 0:
                return "mask"
            q = literal(value)
            return "const " + q if q is not None else "?"
        if isinstance(t, term.Pred) and len(t.pred) == 3 and t.pred[0] in ("=", "<="):
            l, r = map(coordinate, t.pred[1:])
            if l and r:
                return f"rel {t.pred[0]} {l[0]} {r[0]} {l[1]} {r[1]}"
        if isinstance(t, term.Buf):
            if t.recorded is not None:
                if t.moving:
                    raise ValueError(f"{op!r}: a recorded buffer cannot move between steps (its values bound it)")
                return table(t.recorded)
            sign = {"positive": "1 0 1 0", "nonnegative": "1 0 0 0", None: "0 0 0 0"}[t.floor]
            return f"leaf {sign} {int(not t.moving)}"
        if isinstance(t, (term.Fac, term.Pred)):
            return "leaf 0 0 0 0 1"
        if isinstance(t, term.Draw):
            from .mask import Inverted
            return "leaf 1 0 0 0 1" if floors and isinstance(t.law, Inverted) else "draw"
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
            sizes = [_extent(lab) for lab in t.over]
            nonempty = all(map(_nonempty, t.over))
            local = all(lab.sort == term.FEATURE for lab in t.over)
            one = None not in sizes and math.prod(sizes) == t.groups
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
        return "?"

    def args(t):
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


def _top(*args):
    return Facts(floor=core.UNKNOWN)


@core.verified(_top)
def scalar(op, defn, floors=None, ceilings=None, zeros=(), precision="exact"):
    return _scalar(op, defn, tuple(floors or ()), tuple(ceilings or ()), tuple(zeros), precision)


@dependent
def _scalar(op, defn, floors, ceilings, zeros, precision):
    nodes, wire, _ = _encode(op, defn.out, floors, ceilings, precision)
    return _reply(f"scalar {precision} {_list(map(int, zeros))} {wire} {_visibility(op, nodes)} 0 0")


def _port(arg, out):
    """(the input an operand reads, None where at the output's coordinate or else the operand's labels), None where it
    is more than an input, singleton-broadcast or dropped."""
    leaf = arg
    while isinstance(leaf, term.Move) and isinstance(leaf.ix, (term.Bc, term.Drop)):
        leaf, = leaf.args
    if not isinstance(leaf, term.Input):
        return None
    return leaf.index, None if arg is leaf and arg.labels == out.labels else arg.labels


def _operands(out):
    """The ports of a product with the labels of each broadcast one (None: read at the output's coordinate). Never
    identify two gathered entries."""
    if isinstance(out, term.Co) and out.fn == "mul":
        ports = tuple(_port(a, out) for a in out.args)
        if None not in ports:
            return ports
    return ()


def powers(inputs):
    """Counts of repeated tensor leaves, sharing the graph rather than expanding the product."""
    from ..primitives import of
    from ..primitives.base import scoped_memo, term_for
    if not core.available():
        return None
    seen = scoped_memo("pointwise powers")        # by tensor name
    stack = list(inputs)
    while stack:
        x = stack[-1]
        if x.name in seen:
            stack.pop()
            continue
        op = x.producer
        defn = None if op is None else term_for(of(op), op)
        slots = () if defn is None else _operands(defn.out)
        if not slots:
            seen[x.name] = Counter({x.name: 1})
        elif pending := [op.inputs[i] for i, _ in slots if op.inputs[i].name not in seen]:
            stack.extend(pending)
        else:    # a broadcast factor is another coordinate's entry: never one with the same tensor read in place;
            # keyed by its tensor and final labels, so a repeat through nested broadcasts still merges
            seen[x.name] = sum((seen[op.inputs[i].name] if labels is None else
                                Counter({(k[0] if isinstance(k, tuple) else k, labels): n for k, n in seen[op.inputs[i].name].items()})
                                for i, labels in slots), Counter())
    counts = sum((seen[x.name] for x in inputs), Counter())
    repeated, even = core.ask("scalar.powers " + _list(counts.values()))
    return repeated == "1", even == "1"


def lower(op, defn, floors, precision="exact"):
    from .bounds import scaled
    if precision == "exact" and (result := scaled(op, defn.out, tuple(floors))):
        return result.lower
    bound = scalar(op, defn, floors, None, (), precision).lower
    if bound is None and (slots := _operands(defn.out)):
        facts = powers([op.inputs[i] for i, _ in slots])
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
    from .run import _Interpreter, _aligned, _spread
    for idx, t in enumerate(nodes):
        if isinstance(t, term.Red) and t.how == "max":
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
            return _rows(f"{request}{idx} ", rows, rows, False)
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


def divisor(op, defn, z, step):
    if not core.available():
        return False
    precision = str(getattr(step.ctx, "dtype", "exact")).split(".")[-1] if step else "exact"
    nodes, request, global_facts = _guard(op, defn, tuple(map(bool, z)), precision)
    if step is None or global_facts.floor:
        return global_facts.safe
    return _measure(request, nodes, step)


@dependent
def _guarded(op, defn, precision):
    """The program the divisor guard reads (with input floors where a selection or root reads signs) and its key
    visibility."""
    from ..primitives.base import entry_floor
    nodes, wire, _ = program(op, defn, precision=precision)
    signs = any(isinstance(t, term.Sel) or isinstance(t, term.Co) and t.fn == "sqrt" and
                isinstance(t.args[0], term.Input) for t in nodes)
    if signs:
        _, wire, _ = program(op, defn, [entry_floor(t, precision) for t in op.inputs], precision=precision)
    return nodes, wire, _visibility(op, nodes)


@dependent
def _guard(op, defn, z, precision):
    nodes, wire, visibility = _guarded(op, defn, precision)
    request = f"scalar {precision} {_list(map(int, z))} {wire} {visibility} "
    return nodes, request, _reply(request + "0 0")


def guarded(op, defn) -> str:
    """The op's exact program, key visibility and labelling: a certificate op line's `prog` (`Core/ScalarApi.lean`
    `guarded`)."""
    _, wire, visibility = _guarded(op, defn, "exact")
    return f"{wire} {visibility} {_labelling(op, defn)}"


def _labelling(op, defn) -> str:
    """Its feature labels, its selections keeping the whole axis (node numbers) and, per input, the label at each
    logical axis (`Scalar.Labelling`); none for an input read through storage or packed labels (`reads.slots`)."""
    from .reads import feature_labels
    nodes, _, ids = program(op, defn)     # numbered as `_guarded`'s wire: by first occurrence in node order
    features = _list(i for lab, i in ids.items() if lab.sort == term.FEATURE)
    whole = _list(j for j, t in enumerate(nodes) if isinstance(t, term.Sel) and t.every)
    leaves = {t.index: t for t in nodes if isinstance(t, term.Input)}
    axes = [feature_labels(op.inputs[k], leaves[k].labels)
            if k in leaves and not any(l.sort == term.STORAGE or l.packed for l in leaves[k].labels) else []
            for k in range(len(op.inputs))]
    return " ".join([features, whole, *(_list(ids[lab] for lab in ax) for ax in axes)])


@dataclass(frozen=True)
class Jet:
    zero: bool
    changes: bool
    still: bool     # nothing it reads moves: no change, whatever its divisors (`Sample.still_sound`)
    dead: tuple[bool, ...]


@lru_cache(maxsize=16384)
def _jet(request):
    zero, changes, still, *dead = (b == "1" for b in core.ask(request))
    return Jet(zero, changes, still, tuple(dead))


def jet(op, defn, z, pz, d=(), z1=(), dp=False):
    """The first differential and finite step, conditional on both divisor guards but for ``still``."""
    return _step(op, defn, tuple(z), pz, tuple(d), tuple(z1), dp)


@dependent
def _step(op, defn, z, pz, d, z1, dp):
    start = [*z, *([bool(pz)] if op.param else [])]
    finish = [*z1, *([bool(pz) and not dp] if op.param else [])] if z1 else start
    moved = [*d, *([dp] if op.param else [])] if d else [False] * len(start)
    _, wire, _ = program(op, defn)
    flags = " ".join(_list(map(int, row)) for row in (start, finish, moved))
    return _jet(f"scalar.jet {flags} {wire}")


def _never(*args):
    return False, False


@core.verified(_never)
def affine(op, defn):
    """(affine in the inputs at a fixed parameter, its input Jacobian reading no labelled constant), from
    `Core/ScalarAffine.lean`; a lookup's input is its one-hot encoding."""
    return _affine(op, defn)


@dependent
def _affine(op, defn):
    _, wire, _ = program(op, defn)
    return _bits(f"scalar.affine {wire}")


@lru_cache(maxsize=16384)
def _bits(request):
    affine, plain = core.ask(request)
    return affine == "1", plain == "1"


def uniform(defn, values):
    from ..uniform_value import Uniform
    if not core.available():
        return None
    t = defn.out
    if isinstance(t, term.Co) and len(t.args) == 1 and isinstance(t.args[0], term.Input):
        v = values[t.args[0].index]
        if v is not None:
            points = _list(_number(x) for x, _ in v.points())
            reply = core.ask(f"scalar.flat {_function(t)} {points}")
            if reply != "_":
                exact, *executed = reply.split()
                return Uniform(Fraction(exact), tuple(float(Fraction(x)) for x in executed))
    return None
