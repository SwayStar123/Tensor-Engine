"""Bilinear sums: a shared feature axis has two different adjoints, determined by the free labels."""
from .. import provenance
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, CONTRACT_FORWARD_MOMENTS,
                           CONTRACT_FORWARD_PRODUCT_LAW, PRODUCT_CHANGE_MOMENTS, VALUES_GRADIENT_INDEPENDENCE)
from ..exponents import ONE
from ..graph import Dim
from ..primitives.base import SCALE, coherent_sum
from . import contractions, term
from .rules import Transfer, summary
from .program import Reading, require
from ..rulelang import (COHERENT_SIZE, DX, INIT_COHERENT, K, NOTHING, X, Absent, Attr, Cat, Change, DeviatingAlong, Flag,
                        Deviation, FixedSums, If, Input, Item, Let, OnCopies, Ref, Str, Sub, Sum, SumGains, Under, Var,
                        activation_gain, aligned_gain, claim, common_part, present, str_eq, trained_common)

VALUES, OVER = Input(1), Var("over_size")
AXIS = "copy_axis"                  # the summed dim, when it is one (`Mix.mix`)
# the coordinates the weights' gradient sums over: the values' other dims, and the keys for pair values
REST = Sub(Item("size", "values"), OVER)
SUMMED = If(Absent(Attr("keys")), REST, Sum(REST, Attr("keys")))
# a sum of n terms, changes aligned with what they mix (activation_alignment), times the multiplier
GAIN = Sum(activation_gain(OVER), K)
# the product's change (claims.MUL_DELTA), summed; its part through the values' change alone
CHANGE = Sum(present("MUL_DELTA", a=X, da=DX, b=VALUES, db=Change(1)), Ref("gain"))
VALUES_CHANGE = Sum(present("MUL_DELTA", a=X, b=VALUES, db=Change(1)), Ref("gain"))


def annihilated(seen):
    """The change when the weights' sums over the summed dim stay fixed and the values are copies along it: the weights'
    change acts on the values' deviation ``seen`` only (claims.FIXED_SUM_ANNIHILATION)."""
    return Cat(VALUES_CHANGE, Sum(present("FIXED_SUM_ANNIHILATION", change=DX, deviation=seen), Ref("gain")))


def _upstream(self, op, d, optimizer):
    # what `copy_backward`'s read "seen only up to a rescaling" rests on (a floored norm's)
    from ..onset import invariances
    found = provenance.cached(("invariances",), d.graph, lambda: invariances(d.graph))
    scaled = not op.attrs.get("targets") and SCALE in found.kinds[op.output.name]
    return tuple(found.relies[op.output.name]) if scaled else ()


def _mixed(self, op, assumptions=None):
    from ..primitives.mix import ORTHOGONAL_TERMS
    return self.default_stated(op) + ((ORTHOGONAL_TERMS,) if not coherent_sum(op, assumptions, OVER) else ())


def mixture(w, x):
    aligned = claim("WEIGHTED_SUM_COHERENT", size=COHERENT_SIZE, weight=w.value, x=x.value, factor=K)
    value = If(INIT_COHERENT, Sum(aligned, SumGains(Sub(OVER, COHERENT_SIZE), "independent")),
               claim("WEIGHTED_SUM_ORTHOGONAL", size=OVER, weight=w.value, x=x.value, factor=K))
    # Fixed mass annihilates a change of weights on the common part, but not the deviation.
    change = Let("gain", GAIN, If(FixedSums(0, AXIS),
                 If(str_eq(Str("channel"), "deviation"),
                    If(DeviatingAlong(AXIS), annihilated(x.change), CHANGE),
                    If(OnCopies(1, AXIS), annihilated(Deviation(1, AXIS, NOTHING)), CHANGE)), CHANGE))

    def pull(g):
        mean = Sum(x.value, common_part(SUMMED, Str("gradient_coherence")))
        dw = claim("COEFFICIENT_GRADIENT", grad=g, count=SUMMED, mean=mean, noise=x.value, factor=K)
        yield from w.pull(Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), dw, SUMMED))
        dx = claim("WEIGHTED_SUM_VJP", grad=g, weight=w.value, factor=K)
        targets = Var("targets_size")
        yield from x.pull(Under((VALUES_GRADIENT_INDEPENDENCE,),
                                Sum(dx, aligned_gain(targets, Str("gradient_coherence"))), targets))
    return Transfer(value, change, pull, (PRODUCT_CHANGE_MOMENTS,), stated=_mixed, upstream=_upstream)


def _independent(self, op, assumptions=None):
    coherent = op.inputs[0] is op.inputs[1] or coherent_sum(op, assumptions, OVER)
    return self.default_stated(op) + (() if coherent else (CONTRACT_FORWARD_PRODUCT_LAW, CONTRACT_FORWARD_MOMENTS))


def scores(q, k):
    from ..primitives import softmax
    args = dict(a=q.value, b=k.value, size=OVER, factor=K)
    diagonal = claim("CONTRACT_SELF_DIAGONAL", **args)
    shared = claim("CONTRACT_SELF_DIAGONAL", **{**args, "size": COHERENT_SIZE})
    value = If(Flag("same_inputs"), diagonal,
               If(INIT_COHERENT, Sum(shared, SumGains(Sub(OVER, COHERENT_SIZE), "independent")),
                  claim("CONTRACT_INIT_FORWARD", **args)))
    change = Sum(present("MUL_DELTA", a=q.value, da=q.change, b=k.value, db=k.change), activation_gain(OVER), K)

    def pull(g):
        for operand, law, other, count in ((q, "CONTRACT_BACKWARD_KEYS", k, softmax.VISIBLE),
                                           (k, "CONTRACT_BACKWARD_QUERIES", q, softmax.ATTENDING)):
            mean = Sum(other.value, trained_common(count, Str("value_independence")))
            yield from operand.pull(claim(law, grad=g, factor=K, count=count, noise=other.value, mean=mean))
    return Transfer(value, change, pull, (PRODUCT_CHANGE_MOMENTS,), stated=_independent)


def contraction(t, dot, visit):
    a, b = dot.args
    over = contractions.summed(dot)
    if not over or not all(l.sort == term.FEATURE and l in a.labels and l in b.labels for l in over):
        return None
    dims = tuple(l.dim for l in over)
    scaled = t is not dot
    if contractions.pairwise(dot):
        if len(a.labels) < 2 or len(b.labels) < 2:
            return None
        query, key = a.labels[1], b.labels[1]
        free = a.labels[2:-len(over)]
        if (query.sort != term.POSITION or key.sort != term.KEY or a.labels != (term.B, query, *free, *over)
                or b.labels != (term.B, key, *free, *over) or dot.labels != (term.B, query, key, *free)):
            return None
        return Reading(t, (visit(a), visit(b)),
                       lambda g, n, k, q, v: g.contract(q, v, dims, n, scale=k if scaled else ONE),
                       summary(scores, 2), domain=lambda op: (
                           op.attrs["over"] == dims and query.count == op.attrs["queries"]
                           and key.count == op.attrs["keys"]))
    first = a.labels.index(over[0])
    lead, targets = a.labels[:first], a.labels[first + len(over):]
    if (a.labels != (*lead, *over, *targets) or any(l.sort == term.FEATURE for l in lead)
            or not all(l.sort == term.FEATURE for l in targets)):
        return None
    keys = tuple(l for l in b.labels if l.sort == term.KEY and l not in lead)
    rest = tuple(l for l in dot.labels if l not in (*lead, *keys, *targets))
    order = (*lead, *keys, *over, *rest)
    if (len(keys) > 1 or keys and targets or dot.labels != (*lead, *keys, *targets, *rest)
            or len(order) != len(b.labels) or set(order) != set(b.labels)
            or not all(l.sort == term.FEATURE for l in rest)):
        return None
    permutation = tuple(b.labels.index(l) for l in order)
    visible = keys[0].count if keys else None

    def applies(op):
        attrs = op.attrs
        return (attrs["over"] == dims and attrs["targets"] == tuple(l.dim for l in targets)
                and attrs.get("keys") == visible and (not keys or visible is not None)
                and attrs.get("slots") == ("weights", "values")
                and attrs.get("copy_axis") == (dims[0] if len(dims) == 1 else None)
                and tuple(attrs.get("values_order") or range(len(order))) == permutation)

    def build(g, name, factor, weights, values):
        require(order == b.labels and (not keys or visible is not None), t,
                "a verified placement of each mixed value axis")
        return g.mix(weights, values, dims, name, scale=factor if scaled else ONE, keys=visible)
    return Reading(t, (visit(a), visit(b)), build, summary(mixture, 2), domain=applies)


def _spread(self, op, assumptions=None):
    from .. import rules
    from ..primitives.pool import SIZE
    from ..rulelang import semantics
    return self.default_stated(op) + (
        () if assumptions is None else rules.value_change_stated(semantics.quantity(SIZE, op), assumptions))


def pool(x, z):
    from ..assumptions import SPREAD_POOLING
    from ..primitives.pool import SIZE, WEIGHT
    from ..rulelang import COHERENT_AVERAGE, UPDATE, Do, Prune, Regime, Require, Term, averaged_product_delta

    def moved(v):
        return present("BLOCK_SOFTMAX_DERIVATIVE", v=v, size=SIZE)

    common = If(COHERENT_AVERAGE, common_part(SIZE, "aligned"), common_part(SIZE, Str("value_independence")))
    mean = claim("CONVEX_MEAN_PLUS_NOISE", size=SIZE, noise=x.value, mean=Sum(x.value, common))
    value = Do(Regime(1, "logits"), Do(If(Flag("owns_param"), Regime(None, "positional bias"), NOTHING), Prune(mean)))
    average = averaged_product_delta(WEIGHT, Cat(moved(z.change), moved(UPDATE)), x.value, x.change, SIZE)
    change = Do(Require(z.change, "logits' change of {kind} {name} must be O(1)"),
                Do(Require(UPDATE, "positional bias's change of {kind} {name} must be O(1)"), average))

    def pull(g):
        yield from x.pull(Sum(g, WEIGHT))
        yield from z.pull(Term(claim("BLOCK_SOFTMAX_DERIVATIVE", v=Sum(g, x.value), size=SIZE), 0, 1))
    bias = Term(claim("BLOCK_SOFTMAX_DERIVATIVE", v=x.value, size=SIZE), 0, 1)
    return Transfer(value, change, pull, (SPREAD_POOLING, PRODUCT_CHANGE_MOMENTS), bias, _spread)


def _halves(node, fill):
    """Previous first half followed by current second half, with neutral padding."""
    match node:
        case term.Move(args=(term.Move(ix=shift, args=(
                term.Move(ix=term.Gat(axis=side, out=None, ids=0), args=(both,)),)),
                term.Move(ix=term.Gat(axis=other, out=None, ids=1), args=(again,)))) if both is again and side == other:
            match both:
                case term.Move(ix=term.Radix(axes=(full,), outs=(half, channel), extents=(2, "infer")), args=(x,)) if (
                        half == side and full == x.labels[-1] and channel == node.labels[-1]
                        and shift == term.Aff(x.labels[1], x.labels[1], lo=1, hi=-1, fill=fill)
                        and node.ix == term.Cat(node.labels[2], (x.labels[2], x.labels[2]))):
                    return x
    return None


def window(t, visit):
    weights, v = t.arg.args
    parts = contractions.window(weights, v)
    require(parts, t, "the same block windows for the weights and values")
    frame, overlap = parts
    logits = contractions.normalized(weights)[0]
    if overlap:
        v, logits = _halves(v, 0.), _halves(logits, float("-inf"))
    bias = None
    match logits:
        case term.Co(fn="add", args=(source, term.Param() as w)):
            logits, bias = source, w
    block = frame.kernel
    require(isinstance(block, Dim) and isinstance(v, term.Move) and isinstance(logits, term.Move)
            and logits.ix == frame == v.ix
            and frame == term.Aff(term.P, frame.window, frame.tap, stride=block, kernel=block)
            and v.labels == logits.labels and v.labels[2] == frame.tap
            and frame.tap.extent == block and frame.tap.count == block.size
            and v.args[0].labels == logits.args[0].labels
            and (bias is None or bias.labels == v.labels[-len(bias.labels):]), t,
            "a shared entry axis and bias over the same block")
    x, z = v.args[0], logits.args[0]

    def applies(op):
        return (op.attrs["block"] == block and op.attrs["overlap"] == overlap
                and (op.param is None) == (bias is None)
                and (bias is None or bias.slots == tuple(("out_dims", i) for i in range(len(op.param.out_dims)))))

    def build(g, name, factor, values, scores):
        from .program import dims
        return g.pool(values, scores, block, name, overlap=overlap, bias=name if bias else False, out=dims(t))
    return Reading(t, (visit(x), visit(z)), build, summary(pool, 2), bias, domain=applies)
