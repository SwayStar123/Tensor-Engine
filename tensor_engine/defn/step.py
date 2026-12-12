"""First-order statistics of labelled terms.

The primal law supplies a feature row and its Gram; Stat enriches it with absolute, fourth and mixed
moments. A Direction differentiates the same program for each source and for one output cotangent.
Independent directions multiply their use kernels. Repeated sources (a normaliser's statistic, or the
same input in two summands) must be combined before taking moments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property

from ..errors import FirstStepRefused
from ..primitives.base import UnsupportedFirstStepError
from ..step_constants import StepRule
from . import contractions, diff, laws, structure, term as t


@dataclass
class Direction:
    definition: t.Defn
    op: object
    xs: list
    predicted: tuple
    sc: object

    @property
    def out(self):
        return self.definition.out

    @cached_property
    def adjoint(self):
        return diff.adjoint(self.definition)

    def tangent(self, i):
        return diff.tangent(self.definition, i)

    def scalar(self, i):
        """The constant and parameter coefficients of a local multiplier (unit incident direction)."""
        return affine(self.tangent(i), self.op, self.sc.ctx)


def affine(node, op, ctx):
    match node:
        case t.Slot():
            return 1., 0.
        case t.Const(labels=()):
            return node.resolve(ctx), 0.
        case t.Fac():
            return ctx.factor(op), 0.
        case t.Param():
            return 0., 1.
        case t.Co(fn="add" | "sub", args=(x, y)):
            a, b = affine(x, op, ctx)
            c, d = affine(y, op, ctx)
            return (a + c, b + d) if node.fn == "add" else (a - c, b - d)
        case t.Ein(args=(x, y)) | t.Co(fn="mul", args=(x, y)):
            a, b = affine(x, op, ctx)
            c, d = affine(y, op, ctx)
            if b == 0 or d == 0:
                return a * c, b * c + a * d
    raise NotImplementedError("no affine action for this tangent")


def _zero(g):
    return replace(g, rms=0., abs_mean=0., kurt=0.)


def transport(d, x, *, inherit=False):
    """Transport a value along an identity edge and send no cotangent to an absent edge."""
    def backward(g):
        return tuple(g if i in d.adjoint else _zero(g) for i in range(len(d.op.inputs)))
    return StepRule(backward, abs_mean=x.abs, kurt=x.kurt, inherit=inherit, structured=inherit,
                    along=x.along if inherit else None)


def mask(op, condition):
    if any(isinstance(a, t.Sel) for a in t.walk(condition)):
        raise FirstStepRefused(f"first-step coefficients of {op.output.name}: top-k needs the selector-covariance law")
    return StepRule(lambda g: (g,), inherit=True)


def _source(node):
    """The operand before a row's visibility predicate."""
    match node:
        case t.Co(fn="where", args=(t.Pred(), source, t.Const(value=value))) if value == -math.inf:
            return source
    return node


def _window(d, weights, values):
    from .step_window import weighted_window
    from .contractions import normalized
    parts = normalized(weights)
    if parts is None or parts[1].sort != t.ENTRIES or parts[2] is not None:
        return None
    logits, axis, _ = parts
    if isinstance(values, t.Move) and isinstance(values.ix, t.Cat):
        if not isinstance(logits, t.Move) or logits.ix != values.ix:
            return None
        overlap = True
    else:
        overlap = False
    windows = [m for x in (values, logits) for m in t.walk(x) if isinstance(m, t.Move)
               and isinstance(m.ix, t.Aff) and m.ix.tap is not None]
    if len(windows) == 2 and windows[0].ix == windows[1].ix:
        frame = windows[0].ix
        if frame.stride == frame.kernel and (overlap or axis == frame.tap):
            return weighted_window(d, frame, overlap)
    return None


def _ein(d, product):
    from . import step_projection, step_rows, step_weighted
    from .key_sum import over_keys
    a, b = product.args
    if isinstance(b, t.Param):
        if any(slot and slot[0] == "group_dims" for slot in b.slots):
            return None
        if isinstance(a, t.Move) and isinstance(a.ix, t.Aff) and a.ix.reverse:
            return step_projection.causal_window(d.op, d.xs[0], d.sc, a.ix)
        return step_projection.projection(d)
    if isinstance(a, t.Input) and isinstance(b, t.Input):
        if over_keys(product, a, b):
            return step_rows.average(d)
        if any(l.sort == t.KEY and l not in a.labels for l in b.labels) and not any(
                l.sort == t.POSITION for l in b.labels):
            return step_rows.pairs(d)
        return step_weighted.weighted(d, product)
    return None


def _read(d):
    from . import step_moves, step_pointwise, step_projection, step_rows, step_weighted
    out = d.out
    if projection := laws.radial(out):
        return step_projection.radial(d, projection)
    if row := contractions.normalized(out):
        logits, axis, extra = row
        if isinstance(_source(logits), t.Input):
            if axis.sort == t.KEY and (extra is None or isinstance(extra, t.Param)):
                return step_rows.key_rows(d, extra)
            if axis.sort == t.FEATURE and extra is None:
                return step_rows.members(axis, d.xs[logits.index], d.sc)
    if axis := step_moves.rotated_axis(out):
        return step_moves.rotation(d.op, d.sc, axis)
    match out:
        case t.Fold(step=t.Input(index=i)):
            return transport(d, d.xs[i], inherit=True)
        case t.Fold(step=t.Co(fn="add", args=(t.Ein() as left,
                t.Co(fn="mul", args=(t.Fac(), t.Co(fn="mul") as right))))):
            return step_weighted.write(d, left, right)
        case t.Fold(step=t.Co()):
            return step_pointwise.residual(d)
        case t.Stop(arg=t.Input(index=i)):
            return transport(d, d.xs[i])
        case t.Const(like=t.Input(), value=0):
            return StepRule(lambda g: (_zero(g),), abs_mean=0., kurt=0.)
        case t.Co(fn="where", args=(condition, t.Input(), t.Const())):
            return mask(d.op, condition)
        case t.Red(how="sum", arg=t.Co(fn="mul", args=(weights, values))):
            return _window(d, weights, values)
        case t.Co(fn="mul", args=(t.Ein() as product, t.Fac())) | (t.Ein() as product):
            return _ein(d, product)
        case t.Move(ix=t.Cat()):
            return step_moves.concatenate(d.op, d.xs, d.sc, out)
        case t.Input() | t.Move():
            path = t.walk(out)
            if any(isinstance(m, t.Move) and isinstance(m.ix, t.Bc) for m in path):
                return step_moves.broadcast(d)
            return step_moves.gather(d)
        case t.Co():
            return step_pointwise.coordinate(d)
    return None


def rule(definition, op, xs, y, sc):
    result = _read(Direction(definition, op, xs, y, sc))
    if result is None:
        raise NotImplementedError(f"{op.kind}: no first-step rule and no stated exclusion")
    return result
