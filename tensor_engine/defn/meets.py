"""What a term reads as independent (`Primitive.dependence`), from where its inputs meet, decided in the verified core
(`Core/Meets.lean`, `reads.meets`): pairs a coordinatewise function or a product combines (a contraction over a feature
label both vary along is the contraction's, which provenance reads), whether they meet only by sums, and the average
whose terms are products of inputs along a summed label (a key, selected members, a recurrence's memory). Without the
core every pair meets by a product and nothing is averaged."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .. import core
from . import term
from .reads import _unplaced, ask, encoding

POSITIONS = (term.POSITION, term.KEY, term.ENTRIES)


@dataclass(frozen=True)
class Average:
    """A sum over ``label`` at ``node`` of products of ``terms`` (input indices) varying along it; ``vectors``: the
    terms carrying a feature label another lacks (the rest: weights and gates)."""
    node: term.Term
    label: term.Label
    terms: tuple[int, ...]
    vectors: tuple[int, ...]


@dataclass(frozen=True)
class Meets:
    pairs: tuple[tuple[int, int], ...]
    sum: bool
    average: Average | None


def _every_pair(op, defn) -> Meets:
    return Meets(tuple(combinations(range(len(op.inputs)), 2)), False, None)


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
    return Meets(pairs, only_sums, Average(term.walk(defn.out)[int(node)], label, terms, ints()))


def _count(average: Average):
    """The terms its sum adds: a recurrence's memory its rules read, a selection's k, else its label's."""
    at = average.node
    if isinstance(at, term.Rec):
        return at.memory if at.effective is None else at.effective
    sel = next((x for x in term.walk(at) if isinstance(x, term.Sel) and x.along == average.label), None)
    return average.label.terms if sel is None else sel.k


def dependence(op, defn: term.Defn):
    """Its pairs and whether only by sums; its average's count, read given the input its terms share unless over a
    growing number of positions; over positions, its terms meet across them, as does an input that is the same tensor
    as one of them, and its vector terms are those a shared mean makes coherent; normalised weights
    (`term.Input.convex`) carry their logits, read across positions where its average is along their label."""
    from .. import provenance
    from ..primitives.base import Dependence, weights_logits
    found = meets(op, defn)
    weights = [x.index for x in term.walk(defn.out) if isinstance(x, term.Input) and x.convex is not None]
    logits = None if not weights else weights_logits(op.inputs[weights[0]]) or op.inputs[weights[0]]
    a = found.average
    if a is None:
        return Dependence(found.pairs, sum=found.sum, logits=logits)
    count = _count(a)
    if a.label.sort not in POSITIONS:
        return Dependence(found.pairs, averaged=count, sum=found.sum, given_input=True, logits=logits)
    across = tuple(combinations(a.terms, 2)) + tuple(
        (min(i, j), max(i, j)) for j in a.terms for i in range(len(op.inputs))
        if i not in a.terms and op.inputs[i] is op.inputs[j])
    return Dependence(found.pairs, averaged=count, sum=found.sum, given_input=not provenance.count_grows(count),
                      across=tuple(dict.fromkeys(across)), logits=logits,
                      across_moment=logits is not None and any(x.convex == a.label for x in term.walk(a.node)
                                                               if isinstance(x, term.Input)),
                      means=a.vectors)
