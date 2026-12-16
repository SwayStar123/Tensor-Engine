"""Where a term's inputs meet (`Primitive.dependence`), decided in the verified core (`Core/Meets.lean`,
`reads.meets`): every pair a coordinatewise function, a product or an opaque node combines, whether all meet by sums,
and the sum at its root over a label. That sum averages over a selection's k, over the label of weights a softmax
normalised (`weights_logits`), or over the count its rules declare averaged (`Primitive.coherence_count_dims`); else it
is a sum, whose count over positions provenance still reads. Without the core (`_every_pair`) every pair meets by a
product and any such sum is read with nothing given."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .. import core
from ..graph import AVERAGED
from . import term
from .contractions import summed
from .reads import _unplaced, ask, encoding

POSITIONS = (term.POSITION, term.KEY, term.ENTRIES)


@dataclass(frozen=True)
class Total:
    """A sum over ``label`` at ``node`` of products of ``terms`` (input indices); ``vectors``: the terms carrying a
    feature label another lacks."""
    node: term.Term
    label: term.Label
    terms: tuple[int, ...]
    vectors: tuple[int, ...]


@dataclass(frozen=True)
class Meets:
    pairs: tuple[tuple[int, int], ...]
    sum: bool
    total: Total | None
    decided: bool = True


def _every_pair(op, defn) -> Meets:
    every = tuple(range(len(op.inputs)))
    return Meets(tuple(combinations(every, 2)), False, _syntactic(defn.out, every), decided=False)


def _syntactic(root: term.Term, every: tuple[int, ...]) -> Total | None:
    """A recurrence's, a selection's or a product's sum over a label not a feature's, anywhere, over every input."""
    nodes = term.walk(root)
    found = ([(x, lab) for x in nodes if isinstance(x, term.Rec) for lab in x.labels if lab.sort == term.POSITION]
             + [(x, x.along) for x in nodes if isinstance(x, term.Sel)]
             + [(x, lab) for x in nodes if isinstance(x, term.Ein) for lab in summed(x) if lab.sort != term.FEATURE])
    return Total(*found[0], every, every) if found else None


@core.verified(_every_pair)
def meets(op, defn: term.Defn) -> Meets:
    if _unplaced(defn):
        return _every_pair(op, defn)
    text, labels = encoding(op, defn, "reads.meets")
    tokens = iter(ask(text).split())

    def ints():
        return tuple(sorted(int(next(tokens)) for _ in range(int(next(tokens)))))
    pairs = tuple(sorted((int(next(tokens)), int(next(tokens))) for _ in range(int(next(tokens)))))
    only_sums = next(tokens) == "1"
    node = next(tokens)
    if node == "_":
        return Meets(pairs, only_sums, None)
    label = labels[int(next(tokens))]
    terms = ints()
    return Meets(pairs, only_sums, Total(term.walk(defn.out)[int(node)], label, terms, ints()))


def _averaged(op, defn: term.Defn, total: Total, normalised: tuple[int, ...]):
    """The count ``total`` averages over; None: a sum."""
    from ..primitives import of
    if isinstance(total.node, term.Rec):
        declared = of(op).coherence_count_dims(op) if total.node is defn.out else ()
        return next((d.size for d in declared if d.name == AVERAGED), None)
    sel = next((x for x in term.walk(total.node) if isinstance(x, term.Sel) and x.along == total.label), None)
    if sel is not None:
        return sel.k
    return total.label.terms if normalised and total.label.sort in POSITIONS else None


def _logits(op, total: Total, normalised: tuple[int, ...]):
    """Normalised weights' logits (`weights_logits`); else, for a rule reading them (`RuleSet.reads_logits`), the
    weights themselves (the terms carrying no feature label), read at their own scale."""
    from ..primitives import of
    from ..primitives.base import weights_logits
    if normalised:
        return weights_logits(op.inputs[normalised[0]])
    rule_set = of(op).rule_set
    weights = [i for i in total.terms if i not in total.vectors] or list(total.terms)
    return op.inputs[weights[0]] if rule_set is not None and rule_set.reads_logits else None


def dependence(op, defn: term.Defn):
    """Its pairs and whether only by sums. Over an average: its count, read given the input its terms share unless over
    a growing number of positions. Over positions, averaged or not (an unnormalised sum's count is `positions`, nothing
    given or carried): its terms meet across them, as does an input that is the same tensor as one of them, its vectors
    are the terms a shared mean makes coherent, and its weights carry their logits (`_logits`), through which an
    average's `RuleSet.carries_across` rule carries the meeting. Without the core: nothing given, every pair across,
    every input a vector, nothing carried."""
    from .. import provenance
    from ..primitives import of
    from ..primitives.base import Dependence, weights_logits
    found = meets(op, defn)
    total = found.total
    if total is None:
        return Dependence(found.pairs, sum=found.sum)
    normalised = tuple(i for i in total.terms if weights_logits(op.inputs[i]) is not None)
    over_positions = total.label.sort in POSITIONS
    logits = _logits(op, total, normalised) if over_positions else None
    count = _averaged(op, defn, total, normalised)
    if count is None and not over_positions:
        return Dependence(found.pairs, sum=found.sum)
    summed = dict(averaged=count) if count is not None else dict(
        positions=total.node.memory if isinstance(total.node, term.Rec) else total.label.terms)
    shared = dict(**summed, sum=found.sum, logits=logits)
    if not found.decided:
        return Dependence(found.pairs, **shared, across=tuple(combinations(total.terms, 2)), means=total.terms)
    if not over_positions:
        return Dependence(found.pairs, **shared, given_input=True)
    across = tuple(dict.fromkeys(tuple(combinations(total.terms, 2)) + tuple(
        (min(i, j), max(i, j)) for j in total.terms for i in range(len(op.inputs))
        if i not in total.terms and op.inputs[i] is op.inputs[j])))
    if count is None:
        return Dependence(found.pairs, **shared, across=across, means=total.vectors)
    rule_set = of(op).rule_set
    return Dependence(found.pairs, **shared, given_input=not provenance.count_grows(count), across=across,
                      means=total.vectors, across_moment=rule_set is not None and rule_set.carries_across)
