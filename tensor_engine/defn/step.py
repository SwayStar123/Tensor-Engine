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
from . import contractions, diff, laws, movement, structure, term as t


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
        def affine(node, read):
            match node:
                case t.Slot() | t.Co(fn="ones_like"):
                    return 1., 0.
                case t.Const(labels=()):
                    return node.resolve(self.sc.ctx), 0.
                case t.Fac():
                    return self.sc.ctx.factor(self.op), 0.
                case t.Param():
                    return 0., 1.
                case t.Co(fn="add" | "sub", args=(x, y)):
                    (a, b), (c, e) = read(x), read(y)
                    return (a + c, b + e) if node.fn == "add" else (a - c, b - e)
                case t.Ein(args=(x, y)) | t.Co(fn="mul", args=(x, y)):
                    (a, b), (c, e) = read(x), read(y)
                    if (not b or not e) and not contractions.summed(node):
                        return a * c, b * c + a * e
            raise NotImplementedError("no affine action for this tangent")
        return laws.Law.project(self.tangent(i), affine)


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
        case t.Co(fn="where", args=(t.Pred(), source, t.Const(value=value))) if contractions.masked(value):
            return source
    return node


def _ein(d, product):
    from . import step_projection, step_rows, step_weighted
    from .key_sum import over_keys
    a, b = product.args
    if isinstance(b, t.Param):
        if isinstance(a, t.Move) and isinstance(a.ix, t.Aff) and a.ix.reverse:
            return step_projection.causal_window(d.op, d.xs[0], d.sc, a.ix)
        return step_projection.projection(d)
    if isinstance(a, t.Input) and isinstance(b, t.Input):
        if over_keys(product, a, b):
            return step_rows.average(d)
        if contractions.pairwise(product):
            return step_rows.pairs(d)
        return step_weighted.weighted(d, product)
    return None


def _read(d):
    from . import fold, step_moves, step_pointwise, step_projection, step_rows, step_weighted
    from .transport import parts
    out = d.out
    if projection := laws.radial(out):
        return step_projection.radial(d, projection)
    if row := contractions.row(out):
        axis, logits, extra = row
        if isinstance(source := _source(logits), t.Input):
            if axis.sort == t.KEY and (extra is None or isinstance(extra, t.Param)):
                return step_rows.key_rows(d, extra)
            if axis.sort == t.FEATURE and extra is None:
                return step_rows.members(axis, d.xs[source.index], d.sc)
    if axis := step_moves.rotated_axis(out):
        return step_moves.rotation(d.op, d.sc, axis)
    match out:
        case t.Fold(step=t.Input(index=i)):
            return transport(d, d.xs[i], inherit=True)
        case t.Fold() if (mixed := parts(out)):
            _, matrix, gate, branch = mixed
            return step_weighted.write(d, matrix, gate, branch)
        case t.Fold() if (write := fold.write(out)):
            return step_pointwise.residual(d, *write)
        case t.Stop(arg=t.Input(index=i)):
            return transport(d, d.xs[i])
        case t.Const(like=t.Input(), value=0):
            return StepRule(lambda g: (_zero(g),), abs_mean=0., kurt=0.)
        case t.Co(fn="where", args=(condition, t.Input(), t.Const())):
            return mask(d.op, condition)
        case t.Red(how="sum", arg=t.Co(fn="mul", args=(weights, values))):
            from .step_window import weighted_window
            window = contractions.window(weights, values)
            return weighted_window(d, *window) if window else None
        case t.Co(fn="mul", args=(t.Ein() as product, t.Fac())) | (t.Ein() as product):
            return _ein(d, product)
        case t.Move(ix=t.Cat()):
            return step_moves.concatenate(d.op, d.xs, d.sc, out)
        case t.Input(index=i):
            return transport(d, d.xs[i], inherit=True)
        case t.Move():
            if (pairs := movement.copies(out)) is not None:
                return step_moves.broadcast(d, pairs)
            if movement.view(d.op, out):
                return step_moves.gather(d)
        case t.Co():
            return step_pointwise.coordinate(d)
    return None


def excluded(out):
    """Where the propagated law lacks a statistic required by the instruction."""
    from .pointwise import peer_source
    nodes = t.walk(out)
    if any(peer_source(n) for n in nodes):
        return "a singleton expanded to a peer: its adjoint sums signals over copies with no joint gradient law"
    if isinstance(out, t.Rec):
        return ('a causal matrix-state recurrence: its read is a contraction through products of '
                'data-dependent transition matrices (claims.DELTA_RULE_UNROLL), for which the engine has '
                'exponents but no Gaussian second moments of the gradient')
    if any(l.sort == t.ENTRIES for l in out.labels):
        if isinstance(out, t.Fold) and out.stream is not out.step:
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
    if any(isinstance(n, t.Ein) and any(isinstance(a, t.Pred) for a in n.args)
           and any(isinstance(a, t.Param) for a in n.args) for n in nodes):
        return ("its rows are read by unequal numbers of (query, key) pairs, and a random table makes the "
                "scores of a query's row dependent, against the i.i.d. score rows the softmax's law assumes")
    if (row := contractions.row(out)) and row[0].sort == t.POSITION:
        return ("a softmax over the groups of a position axis mixes positions: the weights' law over each "
                "group and their covariance across positions are not derived")
    if contractions.balancing(out):
        return ("the executed map's moments over the logits' Gaussian law have no closed form or "
                'certified enclosure: their sigma^2 coefficients are exact (results/pro_answers/P472, '
                'refereed) but the proved remainder grows like 2^(4 x iterations), vacuous at any logit '
                'RMS in use; a remainder uniform in the iterations is open (results/pro_prompts/P474)')
    if contractions.triangle(out):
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
    if (reduction := contractions.scaled_sum(out)) and all(l.sort == t.FEATURE for l in reduction[0].over):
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
