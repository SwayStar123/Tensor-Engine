"""A contraction over visible keys, with distinct counts in its two adjoints."""
from .. import rules
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES,
                           PRODUCT_CHANGE_MOMENTS, SCORE_REMAINDER, SPREAD_ATTENTION, UNCORRELATED_SUMMED_COORDINATES,
                           VALUES_GRADIENT_INDEPENDENCE)
from ..graph import total_size
from ..overlap import row_logits
from ..primitives import softmax
from ..primitives.base import pairwise_contractions
from ..rulelang import (COHERENT_AVERAGE, Absent, If, Input, Prune, Scale, Str, Sub, Sum, Under, Var,
                        averaged_product_delta, claim, common_part, init_under, trained_common)
from . import term
from .rules import Transfer


def over_keys(out, p, v, *, secondary=False):
    """p[b,q,k,h] v[b,k,h,d] -> y[b,q,h,d], with h and d possibly empty."""
    if len(p.labels) < 3:
        return False
    b, q, k, *heads = p.labels
    return ((b.sort, q.sort, k.sort) == (term.BATCH, term.POSITION, term.KEY)
            and v.labels[:2 + len(heads)] == (b, k, *heads) and out.labels == (b, q, *v.labels[2:])
            and all(l.sort == term.FEATURE or secondary and l.sort == term.POSITION and l in heads
                    for l in v.labels[2:]))


def grows_apart(grows, fixed) -> bool:
    """Some ray grows the size ``grows`` while ``fixed`` stays fixed along it: an axis ``fixed`` lacks, or a pair it
    grows along one of and shrinks along the other at its fixed product (heads at a fixed head_dim = width / heads),
    the edges of the cone ``fixed`` is fixed on. Sizes only: a factor between the contraction and the softmax (a scale,
    a per-head gain, a softcap) has entries on one scale exponent; their spread across heads is what
    `HEAD_AVERAGED_SCORES` assumes."""
    axes = set(grows.axes) | set(fixed.axes)
    edges = [{axis: 1} for axis in axes if fixed.get(axis) == 0]
    edges += [{a: -fixed.get(b), b: fixed.get(a)} for a in axes for b in axes if fixed.get(a) > 0 > fixed.get(b)]
    return any(grows.at(edge) > 0 for edge in edges)


SUMMED = Sub(Var("output_size"), Var("input_size"))     # the output has the values' dims: those the probabilities lack
VALUES_COMMON = common_part(softmax.VISIBLE, Str("value_independence"))     # the values' common part over the keys
OVERLAP_COMMON = Scale("EQUICORRELATED_SUM", "effective", Var("across_effective_count"), term=0)


def score_sizes(op, slot=0):
    """(scores, contracted sizes, retained size) when the scores are contractions behind a softmax, else None."""
    normaliser = softmax.softmax_of(op.inputs[slot])
    if normaliser is None:
        scores = row_logits(op.inputs[slot])
        if scores is None:
            return None
    else:
        scores, = normaliser.inputs
    contractions = pairwise_contractions(scores)
    if not contractions:
        return None
    return scores, [total_size(c.attrs["over"]) for c in contractions], total_size(scores.dims)


def score_stated(self, op, assumptions=None):
    sizes = score_sizes(op)
    # a retained (head) axis grows at a fixed contracted size; the statement is needed if any contraction behind
    # the scores needs it
    heads = sizes is not None and any(grows_apart(sizes[2], contracted) for contracted in sizes[1])
    values = () if assumptions is None else rules.value_change_stated(op.attrs["keys"], assumptions)
    # the overlap read's claim regime (claims.ATTENTION_SCORE_SCALE_MOMENT)
    overlap = assumptions is not None and assumptions.overlap_of(op.output.name) is not None
    return (self.assumes + ((HEAD_AVERAGED_SCORES,) if heads else ()) + values
            + ((SCORE_REMAINDER, GAUSSIAN_SCORE_MOMENT_REGIME) if overlap else ()))


def key_sum(p, v):
    """Conditionally common part plus noise. With shared sources, read the overlap or the coherent bound."""
    keys, queries = softmax.VISIBLE, softmax.ATTENDING
    shared = If(Absent(Var("across_overlap")), common_part(keys, "aligned"),
                claim("ATTENTION_SCORE_SCALE_MOMENT", common=OVERLAP_COMMON,
                      logits=Input(2), overlap=Var("across_overlap")))
    mean = Sum(v.value, If(COHERENT_AVERAGE, shared, VALUES_COMMON))
    value = Prune(claim("ATTEND_MEAN_PLUS_NOISE", size=keys, weight=p.value, noise=v.value, mean=mean))
    change = averaged_product_delta(p.value, p.change, v.value, v.change, keys)

    def pull(g):
        dp = claim("ATTEND_BACKWARD_PROBS", grad=g, count=SUMMED, noise=v.value,
                   mean=Sum(v.value, common_part(SUMMED, Str("gradient_coherence"))))
        dv = claim("ATTEND_BACKWARD_VALUES", weight=p.value, count=queries, noise=g,
                   mean=Sum(g, trained_common(queries, Str("value_independence"))))
        yield from p.pull(init_under((UNCORRELATED_SUMMED_COORDINATES,),
                                     Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), dp, SUMMED), SUMMED))
        yield from v.pull(Under((VALUES_GRADIENT_INDEPENDENCE,), dv, queries))
    return Transfer(value, change, pull, (SPREAD_ATTENTION, PRODUCT_CHANGE_MOMENTS), stated=score_stated, reads_logits=True)


def diagnostics(op, slot):
    from ..assumptions import ALIGNED_HEAD_CHANGE
    from ..primitives.base import RegimeRead
    sizes = score_sizes(op, slot)
    if sizes is None or not any(grows_apart(c, sizes[2]) for c in sizes[1]):
        return ()
    return (RegimeRead(None, "head-specific score part", False, assumes=(ALIGNED_HEAD_CHANGE,),
                       ratio_of=sizes[0], diagnostic=True),)


def averaging(op, out):
    """The energy and conditional-law claims require a unit-mass softmax on a prefix."""
    from ..claims import ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT
    from ..primitives.base import Averaging
    p = out.args[0]      # p[b,q,k,...] (`over_keys`)
    probs = op.inputs[p.index]
    normalizer = softmax.softmax_of(probs)
    if normalizer is None or not softmax.plain_rows(normalizer.inputs[0]):
        return None
    return Averaging(op.output.name, p.labels[2].count, probs.dims, ATTENTION_VALUE_WEIGHT_GRADIENT,
                     ATTENTION_AVERAGE_ENERGY, "attended_input_correlation", "attention_conditional_law",
                     "probabilities", "keys")
