"""A contraction over visible keys, with distinct counts in its two adjoints."""
from dataclasses import dataclass, replace

from .. import rules
from ..assumptions import GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES, SCORE_REMAINDER
from ..graph import total_size
from ..primitives import softmax
from ..primitives.base import pairwise_contractions
from . import contractions, term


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


def row_source(weights):
    """The score edge of a unit-mass row, not an arbitrary score-producing input."""
    from ..primitives import of
    from .memo import term_for
    from .queries import row_input
    op = weights.producer
    if op is not None and (d := term_for(of(op), op)):
        return row_input(op, d)
    return None


@dataclass(frozen=True)
class UnknownRow:
    """Keep disclosures for possible score inputs, without granting a unit-mass law."""
    inputs: tuple


def score_sizes(op, slot):
    """Return None only outside the score law; a failed row check is not negative evidence."""
    from ..primitives import of
    from .memo import term_for
    from .keys import keys
    from .rows import candidate
    weights = op.inputs[slot]
    scores = row_source(weights)
    if scores is None:
        parent = weights.producer
        if parent is None:
            return None
        definition = term_for(of(parent), parent)
        if definition is not None:
            if not candidate(definition.out):
                return None
            # The key projection marks a denominator with an extra, discarded slot.
            view = keys(parent, definition)
            if view.kind == "weights" and view.read:
                return None
        return UnknownRow(tuple(parent.inputs))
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
        from .. import core
        out = term_for(primitive, op).out
        dot = contractions.binary_product(out)
        ports = contractions.roles(dot) if dot is not None else None
        if not ports or not ports.row_action() or not isinstance(ports.left, term.Input):
            from .program import require
            require(False, out, "the labelled row and value edges of a key sum")
        sizes = score_sizes(op, ports.left.index)
        # Some retained axis grows at a fixed contracted size behind the scores.
        heads = not core.available() or isinstance(sizes, UnknownRow) or (sizes is not None and any(
            grows_apart(sizes[2], contracted) for contracted in sizes[1]))
        values = ()
        if assumptions is not None:
            local = replace(assumptions, activation_alignment=rules.activation_alignment(op, assumptions))
            values = rules.value_change_stated(ports.key.count, local)
        overlap = assumptions is not None and op.output.name in dict(assumptions.across_overlaps or ())
        return primitive.assumes + (self.growing_heads if heads else ()) + values + (self.overlap if overlap else ())


score_stated = RowPremises()


def diagnostics(op, slot):
    from ..assumptions import ALIGNED_HEAD_CHANGE
    from ..primitives.base import RegimeRead
    sizes = score_sizes(op, slot)
    if isinstance(sizes, UnknownRow):
        sources = sizes.inputs
    elif sizes is not None and any(grows_apart(c, sizes[2]) for c in sizes[1]):
        sources = (sizes[0],)
    else:
        return ()
    return tuple(RegimeRead(None, "head-specific score part", False, assumes=(ALIGNED_HEAD_CHANGE,),
                            ratio_of=score, diagnostic=True) for score in sources)


def averaging(op, out):
    """The energy and conditional-law claims require a unit-mass softmax on a prefix."""
    from ..claims import ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT
    from ..primitives.base import Averaging
    from ..exponents import ONE
    dot = contractions.binary_product(out)
    if dot is None or op.has_factor and op.factor != ONE:
        return None
    ports = contractions.row_ports(dot)
    if ports is None or not isinstance(ports.left, term.Input):
        return None
    p = ports.left
    probs = op.inputs[p.index]
    scores = row_source(probs)
    if scores is None or not softmax.plain_rows(scores):
        return None
    return Averaging(op.output.name, ports.key.count, probs.dims, ATTENTION_VALUE_WEIGHT_GRADIENT,
                     ATTENTION_AVERAGE_ENERGY, "attended_input_correlation", "attention_conditional_law",
                     "probabilities", "keys")
