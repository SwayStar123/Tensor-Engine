"""Structural properties of a term and its linearisation."""
from __future__ import annotations

from fractions import Fraction
from numbers import Integral

import numpy as np

from .. import provenance
from ..activations import ACTIVATIONS
from ..exponents import ONE
from ..primitives import base
from . import diff
from .memo import fact
from .term import (BATCH, FEATURE, Aff, Bc, Co, Const, Drop, Ein, Fold, Gat, Input, Move, Param, Radix, Rec, Red, Stop,
                   walk)


def _is(t, *fns):
    return isinstance(t, Co) and t.fn in fns


def activation(out):
    if isinstance(out, Co) and len(out.args) == 1 and isinstance(out.args[0], Input):
        if out.fn.partition("@")[0] in ACTIVATIONS:
            return ACTIVATIONS[out.fn]
    return None


@fact
def scalar(out):
    if act := activation(out):
        return act.breakpoints
    for t in walk(out):
        if t.labels != out.labels or not (isinstance(t, (Input, Stop)) or _is(t, "mul", "add", "sub", "neg", "sq")):
            return None
    return ()


def jet(out, xs):
    if act := activation(out):
        return xs[out.args[0].index].composed(act.taylor)
    if scalar(out) is None:
        return None
    values = {}
    for t in walk(out):
        if isinstance(t, Input):
            values[t] = xs[t.index]
        elif isinstance(t, Stop):
            values[t] = values[t.arg].detached()
        else:
            x, *rest = (values[a] for a in t.args)
            if t.fn in ("mul", "sq"):
                values[t] = x * (rest[0] if rest else x)
            elif t.fn == "neg":
                values[t] = x.scaled(-1)
            else:
                values[t] = x + (rest[0] if t.fn == "add" else rest[0].scaled(-1))
    return values[out]


def _degree(out, env):
    """0 independent, 1 homogeneous linear, 2 unknown. For a scan prove a state invariant from the zero start."""
    for t in walk(out, bodies=False):
        if t in env:
            continue
        ds = [env[a] for a in t.operands]
        d = 2 if any(ds) else 0
        if isinstance(t, Ein) or _is(t, "mul"):
            d = min(2, sum(ds))
        elif _is(t, "add", "sub", "identity", "neg") or isinstance(t, Move) and not getattr(t.ix, "fill", 0):
            if len(set(ds)) == 1:
                d = ds[0]
        elif _is(t, "where") and not ds[0] and isinstance(t.args[1], Const) and t.args[1].value == 0:
            d = ds[2]
        elif _is(t, "div") and ds[1] == 0:
            d = ds[0]
        elif isinstance(t, Red) and t.how in ("mean", "sum") or isinstance(t, (Fold, Stop)):
            d = ds[0]
        elif isinstance(t, Rec):
            slots = dict(zip(t.at, ds))
            for state in (0, 1):
                body = {**slots, t.state: state}
                if _degree(t.next, body) == state:
                    d = _degree(t.out, body)
                    break
        env[t] = d
    return env[out]


@fact
def linear_inputs(out):
    leaves = {t: t.index if isinstance(t, Input) else base.PARAM for t in walk(out) if isinstance(t, (Input, Param))}
    return tuple(i for i in sorted(set(leaves.values()), key=lambda i: (i == base.PARAM, i))
                 if _degree(out, {t: int(j == i) for t, j in leaves.items()}) == 1)


@fact
def _inputs(out):
    return sorted({x.index for x in walk(out) if isinstance(x, Input)})


@fact
def multiplicative_inputs(out):
    """A weighted sum carries the values' features. In a scan they are written into the state before readout."""
    for t in reversed(walk(out)):
        if isinstance(t, Rec):
            values = [a for a, slot in zip(t.args, t.at) if slot in walk(t.next) and slot.labels == t.out.labels]
            factors = _inputs(t)
        elif isinstance(t, Ein) and len(t.args) == 2:
            values = [a for a in t.args if all(l in a.labels for l in t.labels if l.sort == FEATURE)]
            factors = _inputs(t)
        else:
            continue
        if len(values) == 1 and isinstance(values[0], Input):
            i = values[0].index
            return tuple((i, j) for j in factors if i != j)
    return ()


@fact
def multiplied(out):
    return tuple(dict.fromkeys(i for t in walk(out) if _is(t, "mul") for a, b in (t.args, t.args[::-1])
                               if isinstance(b, Param) for i in _inputs(a)))


@fact
def _parameter_contraction(out):
    return next((t for t in walk(out) if isinstance(t, Ein) and any(isinstance(a, Param) for a in walk(t))), None)


@fact
def matrix(out):
    """A diagonal filter can contract a tap without writing a new axis."""
    mat = _parameter_contraction(out)
    return mat if mat and {"in", "out"} <= set(roles(out)) else None


@fact
def outer_product(defn):
    """Each factor of a per-use adjoint product holds a disjoint side of the stored matrix."""
    grad = diff.adjoint(defn).get(None)
    if not isinstance(grad, Ein) or len(grad.args) != 2:
        return False
    a, b = (set(t.labels).intersection(grad.labels) for t in grad.args)
    return bool(a and b and a.isdisjoint(b) and a | b == set(grad.labels))


@fact
def roles(out):
    mat = _parameter_contraction(out)
    w = next(t for t in walk(out) if isinstance(t, Param))
    if mat is None:
        return tuple("diag" for _ in w.labels)
    read = {l for a in mat.args if w not in walk(a) for l in a.labels}
    return tuple("in" if l not in mat.labels else "diag" if l in read or slot and slot[0] == "group_dims"
                 else "out" for l, slot in zip(w.labels, w.slots))


def support(op, out):
    if matrix(out):
        known = {"transpose", "factor", "free_axes", "positions", "positions_prefix", "positions_stated",
                 "builder_positions", *base.REFRESHED}
        if len(op.inputs) != 1 or base.per_entry_support(op, known) is None:
            return None
        if any(isinstance(t, Input) and t.one_hot for t in walk(out)):
            return None if transposed(out) else "columns"
        return "full"
    if projection(out):
        return base.per_entry_support(op, {"eps", "norm_kind", "over", "clamp", "default_eps", "constant_gain"})
    return None


@fact
def transposed(out):
    w = next(t for t in walk(out) if isinstance(t, Param))
    return any(slot and slot[0] == "out_dims" and role == "in" for role, slot in zip(roles(out), w.slots))


@fact
def projection(out):
    """Identify the radial subtraction: a value divided by the root of its own reduced square."""
    while _is(out, "mul") and isinstance(out.args[1], (Param, Const)):
        out = out.args[0]
    if not _is(out, "mul", "div"):
        return None
    x, divisor = out.args
    if out.fn == "div" and _is(divisor, "clamp"):
        divisor = divisor.args[0]
    if not (_is(divisor, "sqrt", "sqrt0") if out.fn == "div" else _is(divisor, "rsqrt")):
        return None
    square = divisor.args[0]
    if _is(square, "add") and isinstance(square.args[1], Const):
        square = square.args[0]
    if isinstance(square, Red) and _is(square.arg, "sq") and square.arg.args[0] is x:
        return square
    return None


def own_gains(op, out):
    if activation(out):
        return base.own_first("taken at its slope at 0, an approximation (the slope's mean is not derived)")
    if stat := projection(out):
        exact = (stat.groups == 1 and all(l.sort == FEATURE for l in stat.over)
                 and provenance.grows([l.dim for l in stat.over]) and op.attrs["over"].axes is None)
        return base.OwnGains(lambda xs, y, a: (a.mul(a.div(y, xs[0]), a.sign(a.param(op)) if op.param else a.one),),
                             None if exact else "its statistic does not concentrate (not one over a growing count of "
                                                "its trailing features)")
    return None


def centered(op, defn, xs, grads, g, p, factor, a, sym):
    """J dg + dJ[dx] g. Relative changes of a smooth slope are first order, kink crossings cost a square root."""
    out = defn.out
    act, radial = activation(out), projection(out)
    if not (act or radial or isinstance(out, Ein) and all(isinstance(t, Input) for t in out.args)):
        return [dict.fromkeys(axes, grad) for axes, grad in zip(sym.axes, grads)]
    adjoints = diff.adjoint(defn)

    def variation(i, axis):
        adj = adjoints[i]
        for j in _inputs(adj):
            dev = sym.devs[j].get(axis)
            if dev is None:
                continue
            relative = dev - xs[j]
            if act:
                yield g + relative * (Fraction(1, 2) if act.breakpoints else 1)
            else:
                share = ONE
                if radial and base.floor_bound(op):
                    from .normalise import ROOT
                    from ..rulelang import semantics
                    share = semantics.quantity(ROOT, op, xs) * 2
                yield grads[i] + relative + share
        if sym.param_relative.get(axis) is not None and any(isinstance(t, Param) for t in walk(adj)):
            yield grads[i] + sym.param_relative[axis]
    from .. import copies
    return copies.jacobian(op, xs, grads, p, factor, a, sym, variation)


def plain_sum(out):
    """A sum of inputs over the output's own labels, each broadcast only over batch axes, and nothing else (an input
    broadcast over positions is not carried at the output's positions)."""
    def source(t):
        while isinstance(t, Move) and isinstance(t.ix, (Bc, Drop)) and t.ix.axis.sort == BATCH:
            t, = t.args
        return t
    return _is(out, "add") and all(isinstance(source(a), Input) and a.labels == out.labels for a in out.args)


def splits(op, out):
    """(output axis, input slot, input axis) of the one feature axis of an input that ``out`` splits row-major into
    feature axes of their own dims, not named by a graph attribute: each such output axis reads a digit of that axis's
    coordinate alone."""
    match out:
        case Move(args=(Input(index=slot) as x,), ix=Radix(axes=(axis,), outs=outs, extents=extents)):
            ins = x.labels[len(x.labels) - len(op.inputs[0].dims):]
            ys = out.labels[len(out.labels) - len(op.output.dims):]
            own = all(lab in ys and lab.dim is not None and not lab.attr and e == lab.dim
                      for lab, e in zip(outs, extents))
            if axis in ins and own:
                return tuple((q, slot, ins.index(axis)) for q, lab in enumerate(ys) if lab in outs)
    return ()


def _position_move(ix):
    """The position map a move applies, by kind: `radix` (digits), `drop` (a singleton axis), `crop` (zero fill), `pad`
    (reflect, replicate or wrap, which read an input entry again), `range` (an integer or a slice pick) or `table` (a
    pick list); None for any other."""
    if isinstance(ix, Radix):
        return "radix"
    if isinstance(ix, Drop):
        return "drop"
    if isinstance(ix, Aff) and ix.tap is None and ix.stride == ix.kernel == 1:
        return "crop" if ix.mode == "zeros" else "pad"
    if isinstance(ix, Gat):
        return "range" if isinstance(ix.ids, (Integral, slice)) else "table"
    return None


def position_moves(out):
    """The kinds of position map (`_position_move`) ``out``'s moves apply when ``out`` only moves one input's entries
    (digits, crops, picks, dropped singletons), else None; a pick table may name an entry twice (`repeats_positions`)."""
    kinds = []
    for t in walk(out):
        if isinstance(t, Move) and (kind := _position_move(t.ix)) is not None:
            kinds.append(kind)
        elif not isinstance(t, Input):
            return None
    return tuple(kinds)


def selects(out):
    """``out`` only moves one input's entries (`position_moves`)."""
    return position_moves(out) is not None


def repeats_positions(out):
    """Whether a fixed table of ``out`` may name a position twice: a repeat, or negative and nonnegative indices (which
    may coincide; the extent is not read)."""
    def repeats(ids):
        if isinstance(ids, (Integral, slice)):
            return False
        table = np.asarray(ids)
        return table.dtype != bool and (len(np.unique(table)) < table.size
                                        or bool((table < 0).any() and (table >= 0).any()))
    return any(isinstance(t, Move) and isinstance(t.ix, Gat) and repeats(t.ix.ids) for t in walk(out))


def op_position_moves(op):
    """`position_moves` of the op's own term, None where it has none or reads more than one input."""
    from ..primitives import of
    from .memo import term_for
    defn = term_for(of(op), op)
    return None if defn is None or len(op.inputs) != 1 else position_moves(defn.out)


def op_repeats_positions(op):
    """`repeats_positions` of the op's own term."""
    from ..primitives import of
    from .memo import term_for
    return repeats_positions(term_for(of(op), op).out)
