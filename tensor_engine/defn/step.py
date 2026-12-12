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

    def scale(self, index):
        """Coefficient of a contraction, read in the direction of one of its factors."""
        move = self.tangent(index)
        if isinstance(move, t.Ein) and isinstance(move.args[1], t.Fac):
            return self.sc.ctx.factor(self.op)
        if isinstance(self.out, t.Ein):
            return 1.
        raise NotImplementedError("no scalar coefficient of this contraction")

    def summed(self, i):
        """Feature slots eliminated by this adjoint product, not by the primal."""
        return tuple(l.dim for l in contractions.summed(self.adjoint[i]) if l.sort == t.FEATURE)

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
        case t.Co(fn="ones_like"):
            return 1., 0.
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
        case t.Co(fn="where", args=(t.Pred(), source, t.Const(value=value))) if isinstance(value, float) and math.isinf(value) and value < 0:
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
        case t.Input(index=i):
            return transport(d, d.xs[i], inherit=True)
        case t.Move():
            path = t.walk(out)
            if any(isinstance(m, t.Move) and isinstance(m.ix, t.Bc) for m in path):
                return step_moves.broadcast(d)
            return step_moves.gather(d)
        case t.Co():
            return step_pointwise.coordinate(d)
    return None


def excluded(out):
    """Where the propagated law lacks a statistic required by the instruction."""
    nodes = t.walk(out)
    if isinstance(out, t.Rec):
        return ('a causal matrix-state recurrence: its read is a contraction through products of '
                'data-dependent transition matrices (claims.DELTA_RULE_UNROLL), for which the engine has '
                'exponents but no Gaussian second moments of the gradient')
    if any(l.sort == t.ENTRIES for l in out.labels):
        if isinstance(out, t.Fold) and not contractions.fold_sum(out):
            return ('writes an entry of the depth stack, an axis the first-step `Stat` does not carry (see '
                'depth_stack)')
        return ("the stack's entries (one per block) are an axis the first-step `Stat` does not carry: "
                'reads mix them with weights and parameters see batch x seq x entries uses')
    if isinstance(out, t.Ein) and contractions.mixture_axis(out):
        return ("a softmax mixture over the depth stack's entries, an axis the first-step `Stat` does not "
                'carry (see depth_stack), with a zero-initialised pseudo-query')
    if any(isinstance(n, t.Sel) and n.along.sort == t.FEATURE for n in nodes):
        return ('top-k routing sends each expert a data-dependent fraction of the positions, so an '
                "expert's parameters are used at batch x seq x top / experts positions, not the uniform "
                "batch x seq of `StepContext.uses`, and the selected weights depend on the router's "
                'scores')
    if any(isinstance(n, t.Param) and any(slot and slot[0] == "group_dims" for slot in n.slots) for n in nodes):
        return 'a stack of member matrices: its first-step law is not derived'
    for n in nodes:
        if isinstance(n, t.Ein) and any(isinstance(a, t.Pred) for a in n.args):
            if any(isinstance(a, t.Param) for a in n.args):
                return ('its rows are read by unequal numbers of (query, key) pairs, and a random table makes the '
                "scores of a query's row dependent, against the i.i.d. score rows the softmax's law "
                'assumes')
            if any(contractions.normalized(a) for a in n.args):
                return ("a softmax over the groups of a position axis mixes positions: the weights' law over each "
                'group and their covariance across positions are not derived')
    if isinstance(out, t.Co) and out.fn == "div" and contractions.normalized(out) is None:
        if any(contractions.normalized(n) for n in nodes):
            return ("the executed map's moments over the logits' Gaussian law have no closed form or "
                'certified enclosure: their sigma^2 coefficients are exact (results/pro_answers/P472, '
                'refereed) but the proved remainder grows like 2^(4 x iterations), vacuous at any logit '
                'RMS in use; a remainder uniform in the iterations is open (results/pro_prompts/P474)')
    if isinstance(out, t.Red) and isinstance(out.arg, t.Co) and out.arg.fn == "where":
        p = out.arg.args[0]
        if isinstance(p, t.Pred) and p.pred[0] == "<=":
            return 'scan requires first-step gradient statistics along its axis'
    if isinstance(out, (t.Move, t.Input)):
        for n in nodes:
            if isinstance(n, t.Move) and isinstance(n.ix, t.Aff) and n.ix.tap is not None:
                return 'unfold requires first-step gradient statistics'
        if any(isinstance(n, t.Move) and isinstance(n.ix, (t.Mod, t.Aff))
               and n.ix.axis.sort == t.POSITION for n in nodes) and not (isinstance(out, t.Move) and isinstance(out.ix, t.Cat)):
            return 'spatial transform requires first-step gradient statistics'
    if any(isinstance(n, t.Red) for n in nodes) and not laws.radial(out):
        if any(isinstance(n, t.Move) and isinstance(n.ix, t.Aff) and n.ix.tap and n.ix.tap.sort != t.ENTRIES
               for n in nodes) or any(isinstance(n, t.Pred) and n.pred[0] == "and" for n in nodes):
            return 'spatial pooling requires first-step gradient statistics'
    if isinstance(out, t.Move) and any(isinstance(n, t.Move) and isinstance(n.ix, t.Bc)
                                        and n.ix.axis.sort == t.POSITION for n in nodes):
        return 'spatial transform requires first-step gradient statistics'
    if any(isinstance(n, t.Pred) and n.pred[0] == "=" and isinstance(n.pred[-1], tuple)
           and n.pred[-1][0] == "floor32" for n in nodes):
        return 'spatial transform requires first-step gradient statistics'
    if isinstance(out, t.Co) and out.fn == "mul":
        for node in nodes:
            if isinstance(node, (t.Ein, t.Red)) and any(
                    l.sort == t.POSITION for l in contractions.summed(node)) and isinstance(out.args[1], t.Fac):
                return 'position reduction requires first-step gradient statistics'
    return None


def rule(definition, op, xs, y, sc):
    """Read the derivative on the same labels as the value, with no numerical probe of the kernel."""
    out = definition.out
    if reason := excluded(out):
        raise UnsupportedFirstStepError(op.kind, op, reason)
    if isinstance(out, t.Co) and out.fn == "mul" and any(
            isinstance(a, t.Red) and a.how == "sum" and isinstance(a.arg, t.Input) for a in t.walk(out)):
        raise FirstStepRefused(f"{op.output.name}: feature reduction requires coordinate covariance statistics")
    return _read(Direction(definition, op, xs, y, sc)) or _missing(op)


def _missing(op):
    raise NotImplementedError(f"{op.kind}: no first-step rule and no stated exclusion")


def profile(out):
    """A diagonal multiplier carries scales. A gather, matrix or projection maps them in its adjoint."""
    from . import step_moves
    from .key_sum import over_keys
    if isinstance(out, t.Input) or laws.radial(out) or structure.matrix(out) or step_moves.rotated_axis(out):
        return "maps"
    if isinstance(out, t.Ein) and over_keys(out, *out.args):
        return "maps"
    if isinstance(out, t.Move):
        if isinstance(out.ix, t.Cat):
            return "maps"
        if all(isinstance(n.ix, (t.Radix, t.Gat, t.Aff)) for n in t.walk(out) if isinstance(n, t.Move)):
            return "maps"
        return None
    if isinstance(out, t.Fold) and not any(isinstance(n, t.Ein) for n in t.walk(out)):
        return "carries"
    if isinstance(out, t.Co) and all(
            not isinstance(n, (t.Ein, t.Red, t.Stop, t.Sel)) and not (isinstance(n, t.Co) and n.fn == "where")
            for n in t.walk(out)):
        return "carries"
    return None
