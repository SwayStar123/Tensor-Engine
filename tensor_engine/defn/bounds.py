"""Exact scaled sums and activation facts. The scalar DAG handles general arithmetic and dtype-specific floors."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from numbers import Real

import numpy as np

from .. import core
from ..activations import ACTIVATIONS
from ..graph import total_size
from . import term
from .memo import dependent, fact, table, term_for
from .scalar import _function, _list, _nonempty, _number


@dataclass(frozen=True)
class CountRatio:
    """Correct a nominal reciprocal count to the executed one (positive at every build)."""
    dims: tuple

    def __call__(self, ctx):
        return total_size(self.dims).value(ctx.ratios) / ctx.numel(self.dims)


@dataclass(frozen=True)
class Scaled:
    lower: str | None = None
    upper: str | None = None
    known: bool = False
    strict: bool = False


@lru_cache(maxsize=4096)
def _ask(wire):
    return core.ask("scalar.bounds " + wire)


@fact
def _spine(y):
    """Input or sum, fixed table, divide flag and summed dimensions. Broadcast singleton axes do not change a sum."""
    correction = None
    match y:
        case term.Co(fn="mul", args=(body, term.Const(labels=(), value=CountRatio(dims)))):
            correction, y = dims, body
    match y:
        case term.Co(fn="mul", args=(x, term.Fac()) | (term.Fac(), x)):
            pass
        case _:
            return None
    while isinstance(x, term.Move) and isinstance(x.ix, term.Bc):
        x, = x.args
    match x:
        case term.Red(how="sum", arg=term.Input(index=i), groups=1, over=axes):
            dims = tuple(a.dim for a in axes)
            if None not in dims and all(map(_nonempty, axes)) and (correction is None or correction == dims):
                return i, 1, False, dims
        case term.Input(index=i) if correction is None:
            return i, 1, False, ()
        case term.Co(fn="mul" | "div" as fn, args=(term.Input(index=i), table)) if correction is None:
            if isinstance(table, term.Const):
                return i, table.value, fn == "div", ()
            if isinstance(table, term.Buf):
                return i, table.recorded, fn == "div", ()
    return None


def _extrema(table):
    if isinstance(table, Real):
        return table, table, abs(table)
    if table is None or callable(table):
        return None
    import torch
    x = torch.as_tensor(table, dtype=torch.float64)
    if x.numel():
        return x.min().item(), x.max().item(), x.abs().min().item()


@dependent
def scaled(op, out, floors=(), ceilings=()):
    parts = _spine(out)
    if parts is None:
        return None
    i, table, divide, dims = parts
    base = op.attrs.get("base_factor", 1.)
    stats = _extrema(table)
    if not core.available() or stats is None or not all(map(math.isfinite, (base, *stats))):
        return Scaled()
    lower = floors[i] if floors else None
    upper = bool(ceilings and ceilings[i])
    growth = lower == "positive" and op.factor is not None and core.le(-total_size(dims), op.factor)
    return _multiplier(base, stats, divide, lower, upper, growth, dims)


def _multiplier(base, stats, divide, lower, upper, growth, dims):
    numbers = " ".join(map(_number, (base, *stats)))
    nn, pos, np, known, strict = _ask(f"mul {numbers} {int(divide)} {lower or '_'} {int(upper)} 0 {int(growth)}")
    return Scaled("positive" if pos == "1" else "nonnegative" if nn == "1" else None,
                  "nonpositive" if np == "1" else None, known == "1", strict == "1" and not dims)


def known_scalar(value):
    """The multiplier test with no table."""
    return (core.available() and isinstance(value, Real) and math.isfinite(value)
            and _multiplier(value, (1, 1, 1), False, None, False, False, ()).known)


def fixed_gain(op):
    """A known, nonzero constant at init, including an explicit traced initialiser."""
    from ..primitives.base import parameter_law
    return (not op.value_mapped and parameter_law(op) == "const"
            and (op.param.init_law is None or known_scalar(op.param.init_constant)))


def known_scale(op, out=None):
    from ..primitives import of
    result = scaled(op, term_for(of(op), op).out if out is None else out)
    return result is not None and result.known


def image(out):
    from .structure import activation
    a = activation(out)
    return a if a is not None and _function(out) != "?" else None


def noncancelling(op, out):
    from ..primitives import of
    from ..primitives.base import entry_floor
    if not core.available():
        return False
    if a := image(out):
        return _ask(f"strict {int(a.strictly_positive)} {int(entry_floor(op.output) == 'positive')}") == "1"
    result = scaled(op, out)
    if result is None or not result.strict:
        return False
    producer = op.inputs[_spine(out)[0]].producer
    return producer is not None and of(producer).noncancelling(producer)


def centred_mean(out):
    a = image(out)
    if a is not None and a.scale == "homogeneous" and core.available():
        # Elementwise kernels may return a rank-zero array; pass its scalar to the exact encoder.
        positive, negative = (np.asarray(a.numpy(x)).item() for x in (1., -1.))
        if _ask(f"mean {_number(positive)} {_number(negative)}") == "1":
            return "claims.ACT_HOMOGENEOUS_MEAN"
    return None


def conditional_mean(op, out, given):
    from ..primitives.base import centred_write, conditional_mean as mean
    if not core.available():
        return None
    if a := image(out):
        # Reflection on a fresh symmetric write: E[f(x) | given] = (f(x) + f(-x)) / 2.
        if a.reflection is not None and centred_write(op.inputs[out.args[0].index], *given) is not None:
            return Fraction(_ask(f"shift 1 {_number(a.reflection)} 0 1"))
    match out:
        case term.Co(fn="add", args=(term.Input(index=i), term.Const(labels=(), value=Real() as c))):
            found = mean(op.inputs[i], *given)
            if found is not None and math.isfinite(c):
                return Fraction(_ask(f"shift 0 {_number(found)} {_number(c)}"))
    return None


def variant(op, out):
    from ..primitives.act import input_regime, SUBGAUSSIAN_LAW, NONPOSITIVE_RANGE
    from .structure import activation
    if a := activation(out):
        fn = out.fn.partition("@")[0]
        regime = input_regime(fn, op.inputs[out.args[0].index]) if a.on_range is not None else None
        return fn + {SUBGAUSSIAN_LAW: " (subgaussian)", NONPOSITIVE_RANGE: " (nonpositive)"}.get(regime, "")
    match out:
        case term.Red(how=how, over=(axis,), arg=term.Co(fn="where", args=(
                term.Pred(pred=("<=", src, row)), term.Input(), term.Const()))) if src == axis and row.extent == axis:
            return how
    return None


def own_sum(t):
    """The mass, its reduction, and any extra term (not part of the simplex)."""
    if not isinstance(t, term.Co) or t.fn != "div" or len(t.args) != 2 or t.attr is not None:
        return None
    mass, total = t.args
    extra = None
    if isinstance(total, term.Co) and total.fn == "add" and len(total.args) == 2:
        total, extra = total.args
        if isinstance(extra, term.Red):
            total, extra = extra, total
    if (isinstance(total, term.Red) and total.arg is mass and total.how == "sum"
            and total.groups == 1 and total.first is None and total.over):
        return mass, total, extra
    return None


def _exponent(mass):
    if isinstance(mass, term.Co) and mass.fn == "exp" and len(mass.args) == 1 and mass.attr is None:
        return mass.args[0]
    return None


def _translations(x):
    """Propose additive ports; the character on the valued wire certifies the difference."""
    if isinstance(x, term.Co) and x.attr is None and len(x.args) == 2:
        if x.fn in ("sub", "add"):
            yield x.args
        if x.fn == "add":
            yield x.args[::-1]


def _edge(x):
    """One logit edge, either adding a row or transporting an earlier translation."""
    from .canonical import number
    if not isinstance(x, term.Co) or x.attr is not None or len(x.args) != 2:
        return None
    for a, b in _translations(x):
        row = b.arg if isinstance(b, term.Stop) else b
        if isinstance(row, term.Red) and row.arg is a:
            return a, b
    children = [a for a in x.args if number(a) is None]
    if len(children) == 1 and children[0].labels == x.labels:
        return children[0], None
    return None


def _translation(z, axes):
    """Only propose cuts. shift_sound checks each local wire; rewrite_row consumes the composed row path."""
    from .canonical import rebuild
    from .correspondence import _local
    known = table((_translation, axes))
    path = []
    x = z
    while x not in known:
        edge = _edge(x)
        if edge is None:
            known[x] = None if isinstance(x, term.Co) and any(isinstance(a, term.Stop) for a in x.args) else x
            break
        a, b = edge
        path.append((x, a, b))
        x = a
    for x, a, b in reversed(path):
        stripped = known[a]
        if stripped is None or b is None and stripped is a:
            known[x] = stripped if stripped is None else x
            continue
        if b is not None and (a.labels != x.labels or not set(b.labels) <= set(a.labels).difference(axes)):
            known[x] = None
            continue
        action = _character(_local(x, {a: term.Input(a.labels, 0)}), axes)
        if action is None or not all(c.kind in ("shifted", "invariant") for c in (action.value, action.held)):
            known[x] = None
            continue
        # A further recentering must remove the previous shift. Otherwise even bounded logits can overflow.
        if b is not None and stripped is not a and action.value != core.Shift("invariant"):
            known[x] = None
            continue
        known[x] = stripped if b is not None else rebuild(x, {a: stripped})
    return known[z]


def _declared(x):
    """A cut cannot erase contradictory statistic metadata absent from the valued wire."""
    from .normalise import statistic
    from .correspondence import labelled
    if isinstance(x, term.Red):
        return labelled(x) and (x.statistic is None or x.statistic == statistic(replace(x, statistic=None)))
    return not isinstance(x, term.Co) or x.attr is None


def _port(labels):
    from ..graph import Tensor
    return Tensor("logit", tuple(l.dim for l in labels if l.sort == term.FEATURE))


def _character(out, axes):
    """The input is a local logit port, not necessarily a graph input."""
    from .correspondence import labelled
    from ..graph import Op
    from .reads import SORTS
    if (out is None or any(l.sort not in SORTS or l.packed or l.sort == term.FEATURE and l.dim is None
                           for l in out.labels)
            or not all(labelled(x) and _declared(x) for x in term.walk(out))):
        return None
    slot = _port(out.labels)
    return core.row_facts(Op("", (slot,), slot), term.Defn(out), 0, axes).get(out)


def _certificate(out, axes):
    result = _character(out, axes)
    return (result is not None and result.simplex == axes
            and result.value == result.held == core.Shift("invariant"))


@dataclass(frozen=True)
class Ratio:
    logits: term.Term
    axes: tuple
    sink: term.Param | None = None


@fact
def ratio(t):
    """Read the simplex on a local port. Check the original region and the map outside a proposed translation."""
    from .correspondence import _local
    if not core.available() or not (parts := own_sum(t)):
        return None
    mass, total, extra = parts
    z = _exponent(mass)
    if z is None or not z.labels == mass.labels == t.labels:
        return None
    if extra is not None:
        return _extra_slot(t, z, total, extra)
    axes = total.over
    if not _certificate(_local(t, {z: term.Input(z.labels, 0)}), axes):
        return None
    logits = _translation(z, axes)
    return Ratio(logits, axes) if logits is not None else None


def _offset_step(x):
    """Check one edge of an erased expression, with already defined operands as free real ports."""
    from ..graph import Op
    from .canonical import rebuild
    from .scalar import scalar
    # No erased literal arithmetic without a floating-intermediate witness.
    if not isinstance(x, (term.Stop, term.Red, term.Co)) or not _declared(x):
        return False
    ports = {}
    for arg in x.operands:
        if arg not in ports:
            ports[arg] = term.Input(arg.labels, len(ports))
    node = rebuild(x, ports) if ports else x
    op = Op("", tuple(_port(a.labels) for a in ports), _port(node.labels))
    definition = term.Defn(node)
    facts = core.row_facts(op, definition)
    if not facts:
        return False
    # Stay inside the operand envelope or a certified bounded image. Unrestricted arithmetic can overflow.
    if isinstance(x, term.Red):
        return x.how in ("mean", "max")
    if isinstance(x, term.Stop) or x.fn in ("max", "min"):
        return True
    span = facts[node]
    return span.lo is not None and span.hi is not None and scalar(op, definition).safe


@fact
def _offset_reads(root):
    """The frontier at key tensors and parameters. A shared row need not know which logits consume it."""
    known = table(_offset_reads)
    stack = [(root, False)]
    while stack:
        x, done = stack.pop()
        if x in known:
            continue
        if isinstance(x, term.Param) or any(l.sort == term.KEY for l in x.labels):
            known[x] = {x}
        elif done:
            reads = set().union(*(known[a] for a in x.operands))
            known[x] = reads if len(reads) <= 2 and _offset_step(x) else {None}
        else:
            stack.append((x, True))
            stack.extend((a, False) for a in x.operands)
    return known[root]


def _extra_slot(t, z, total, extra):
    """Cut the same offset from both masses. It need not be a maximum, nor a particular spelling."""
    from .correspondence import _local
    from ..graph import Op, Param
    if len(total.over) != 1 or total.over[0].sort != term.KEY:
        return None
    for logits, offset in _translations(z):
        if logits.labels != t.labels or not set(offset.labels) <= set(t.labels).difference(total.over):
            continue
        for sink, other in _translations(_exponent(extra)):
            if (other is not offset or not isinstance(sink, term.Param) or sink.differential is not None
                    or not set(sink.labels) <= set(t.labels).difference(total.over)):
                continue
            slot = _port(logits.labels)
            param = Param("extra", _port(sink.labels).dims, zero_init=True)
            if not _offset_reads(offset) <= {logits, sink}:
                continue
            ports = {logits: term.Input(logits.labels, 0), sink: sink, offset: term.Input(offset.labels, 1)}
            context = _local(t, ports)
            if context is None or not all(map(_declared, term.walk(context))):
                continue
            op = Op("", (slot, _port(offset.labels)), slot, param)
            facts = core.row_facts(op, term.Defn(context), 1, ())
            if not facts:
                continue
            keys, added, out = facts[ports[total.arg]], facts[ports[extra]], facts[context]
            # rewrite_row with empty axes on the offset port: arbitrary live or held row paths cancel.
            if (keys.lo == added.lo == (0, True) and keys.value == added.value
                    and keys.value.kind == "scaled" and out.value == out.held == core.Shift("invariant")):
                return Ratio(logits, total.over, sink)
    return None


def _events(out):
    """Hazards on every derivative path: `term.walk`'s terms plus a max's first-winner term, a cancelling shift's
    excepted (`ratio`)."""
    seen, todo = set(), [out]
    while todo:
        t = todo.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        row = ratio(t)
        if row:
            todo.append(row.logits)
            if row.sink is not None:
                todo.append(row.sink)
        else:
            todo.extend(term.children(t))
        if isinstance(t, term.Red) and t.first is not None:
            todo.append(t.first)
        if isinstance(t, term.Sel):
            yield f"sel {int(t.every)}"
        if isinstance(t, term.Red) and t.how == "max":
            # Eligibility can only remove competitors; don't assume any mask is full.
            sizes = [a.extent for a in t.over]
            yield f"max 1 {math.prod(sizes)}" if all(isinstance(n, int) for n in sizes) else "max 0"
        if isinstance(t, term.Co):
            if t.fn == "clamp":
                yield "clamp"
            elif t.fn.partition("@")[0] in ACTIVATIONS:
                a = ACTIVATIONS[t.fn]
                yield f"image {len(a.flat)} {len(a.breakpoints)}"


@fact
def hazards(out):
    if not core.available():
        return True, True
    dead, kink = _ask("hazards " + _list(_events(out)))
    return dead == "1", kink == "1"
