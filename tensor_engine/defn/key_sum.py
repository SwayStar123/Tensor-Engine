"""A contraction over visible keys, with distinct counts in its two adjoints."""
from .. import rules
from ..assumptions import (GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES,
                           SCORE_REMAINDER, VALUES_GRADIENT_INDEPENDENCE)
from ..graph import total_size
from ..primitives import softmax
from ..primitives.base import pairwise_contractions
from ..rulelang import (COHERENT_AVERAGE, Absent, If, Input, Prune, Scale, Str, Sum, Under, Var,
                        averaged_product_delta, claim, common_part, trained_common)
from . import contractions, term


def over_keys(out, p, v):
    """Ordered ports for the row-law and overlap readers."""
    ports = contractions.roles(out)
    if ports is None or not ports.attends or ports.left is not p or ports.right is not v:
        return False
    # The moment reader can reindex the position Gram as a key Gram only when no position remains.
    return ports.ordered_weights(out) and not any(l.sort == term.POSITION for l in v.labels)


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


OVERLAP_COMMON = Scale("EQUICORRELATED_SUM", "effective", Var("across_effective_count"), term=0)


def score_sizes(op, slot=0):
    """(scores, contracted sizes, retained size) when the scores are contractions behind a softmax, else None."""
    normaliser = softmax.softmax_of(op.inputs[slot])
    if normaliser is None:
        return None
    scores = normaliser.inputs[0]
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
    overlap = assumptions is not None and op.output.name in dict(assumptions.across_overlaps or ())
    return (self.assumes + ((HEAD_AVERAGED_SCORES,) if heads else ()) + values
            + ((SCORE_REMAINDER, GAUSSIAN_SCORE_MOMENT_REGIME) if overlap else ()))


def average(p, v, keys):
    """Conditionally common part plus noise. With shared sources, read the overlap or the coherent bound."""
    shared = If(Absent(Var("across_overlap")), common_part(keys, "aligned"),
                claim("ATTENTION_SCORE_SCALE_MOMENT", common=OVERLAP_COMMON,
                      logits=Input(2), overlap=Var("across_overlap")))
    mean = Sum(v.value, If(COHERENT_AVERAGE, shared, common_part(keys, Str("value_independence"))))
    value = Prune(claim("ATTEND_MEAN_PLUS_NOISE", size=keys, weight=p.value, noise=v.value, mean=mean))
    return value, averaged_product_delta(p.value, p.change, v.value, v.change, keys)


def query_sum(g, weight, queries):
    dv = claim("ATTEND_BACKWARD_VALUES", weight=weight, count=queries, noise=g,
               mean=Sum(g, trained_common(queries, Str("value_independence"))))
    return Under((VALUES_GRADIENT_INDEPENDENCE,), dv, queries)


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
    ports = contractions.roles(out)
    p = ports.left
    probs = op.inputs[p.index]
    normalizer = softmax.softmax_of(probs)
    if normalizer is None or not softmax.plain_rows(normalizer.inputs[0]):
        return None
    return Averaging(op.output.name, ports.key.count, probs.dims, ATTENTION_VALUE_WEIGHT_GRADIENT,
                     ATTENTION_AVERAGE_ENERGY, "attended_input_correlation", "attention_conditional_law",
                     "probabilities", "keys")
