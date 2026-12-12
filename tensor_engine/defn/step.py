"""First-order statistics of labelled terms.

The primal law supplies a feature row and its Gram; Stat enriches it with absolute, fourth and mixed
moments. A Direction differentiates the same program for each source and for one output cotangent.
Independent directions multiply their use kernels. Repeated sources (a normaliser's statistic, or the
same input in two summands) must be combined before taking moments.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

from ..errors import FirstStepRefused
from ..primitives.base import UnsupportedFirstStepError
from ..step_constants import StepRule
from . import diff, laws, structure, term as t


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


def rule(definition, op, xs, y, sc):
    """Read the derivative on the same labels as the value, with no numerical probe of the kernel."""
    d = Direction(definition, op, xs, y, sc)
    out = d.out
    match out:
        case t.Fold(step=t.Input(index=i)):
            return transport(d, xs[i], inherit=True)
        case t.Stop(arg=t.Input(index=i)):
            return transport(d, xs[i])
        case t.Const(like=t.Input(), value=0):
            return StepRule(lambda g: (_zero(g),), abs_mean=0., kurt=0.)
        case t.Co(fn="where", args=(condition, t.Input(), t.Const())):
            return mask(op, condition)
    from . import step_pointwise, step_projection
    if projection := laws.radial(out):
        return step_projection.radial(d, projection)
    if structure.matrix(out):
        return step_projection.projection(d)
    if isinstance(out, t.Ein) and isinstance(out.args[1], t.Param):
        return step_projection.causal_window(op, xs[0], sc, out.args[0].ix)
    from . import step_weighted
    if isinstance(out, t.Fold):
        if isinstance(out.step.args[0], t.Ein):
            return step_weighted.write(d, out.step.args[0], out.step.args[1].args[1])
        return step_pointwise.residual(d)
    if isinstance(out, t.Co) and isinstance(out.args[0], t.Ein):
        return step_weighted.weighted(d, out.args[0])
    from . import step_moves
    if axis := step_moves.rotated_axis(out):
        return step_moves.rotation(op, sc, axis)
    if isinstance(out, t.Move) and isinstance(out.ix, t.Cat):
        return step_moves.concatenate(op, xs, sc, out)
    if isinstance(out, (t.Move, t.Input)):
        if any(isinstance(m, t.Move) and isinstance(m.ix, t.Bc) for m in t.walk(out)):
            return step_moves.broadcast(d)
        return step_moves.gather(d)
    if result := step_pointwise.coordinate(d):
        return result
    raise NotImplementedError(f"{op.kind}: no first-step rule and no stated exclusion")
