"""A contraction over visible keys, with distinct counts in its two adjoints."""
from dataclasses import dataclass

from .. import rules
from ..assumptions import GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES, SCORE_REMAINDER
from ..graph import total_size
from ..primitives import softmax
from ..primitives.base import pairwise_contractions
from . import contractions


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


def score_sizes(op, slot):
    """(scores, contracted sizes, retained size) when the scores are contractions behind a softmax, else None."""
    normaliser = softmax.softmax_of(op.inputs[slot])
    if normaliser is None:
        return None
    scores = normaliser.inputs[0]
    from ..primitives import of
    sources = pairwise_contractions(scores)
    if not sources:
        return None
    return scores, [block.length for c in sources for block in of(c).forward_sums(c)], total_size(scores.dims)


@dataclass(frozen=True)
class RowPremises(contractions.Premises):
    growing_heads: tuple = (HEAD_AVERAGED_SCORES,)
    overlap: tuple = (SCORE_REMAINDER, GAUSSIAN_SCORE_MOMENT_REGIME)

    def __call__(self, primitive, op, assumptions=None):
        from .memo import term_for
        ports = contractions.roles(term_for(primitive, op).out)
        sizes = score_sizes(op, ports.left.index)
        # Some retained axis grows at a fixed contracted size behind the scores.
        heads = sizes is not None and any(grows_apart(sizes[2], contracted) for contracted in sizes[1])
        values = () if assumptions is None else rules.value_change_stated(ports.key.count, assumptions)
        overlap = assumptions is not None and op.output.name in dict(assumptions.across_overlaps or ())
        return primitive.assumes + (self.growing_heads if heads else ()) + values + (self.overlap if overlap else ())


score_stated = RowPremises()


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
