"""What a primitive's term says of its sums (D2): each named contraction, reduction and recurrence adds its summed
labels' terms per output entry (`Primitive.forward_sums`). A label a `Sel` masks counts its selected entries; a
one-hot operand's label selects one term, no sum."""
from __future__ import annotations

from ..exponents import ONE, Mono
from ..primitives.base import ForwardSum
from . import term


def _support(t: term.Term) -> dict:
    """The labels along which ``t`` is nonzero at a `Sel`'s k entries only: a product with the mask, a quotient of
    one."""
    if isinstance(t, term.Sel):
        return {t.along: t.k}
    if isinstance(t, term.Co) and t.fn == "mul":
        return {lab: k for a in t.args for lab, k in _support(a).items()}
    if isinstance(t, term.Co) and t.fn == "div":
        return _support(t.args[0])
    return {}


def _length(labels, operands) -> Mono:
    supports = {lab: k for a in operands for lab, k in _support(a).items()}
    n = ONE
    for lab in labels:
        n = n + supports.get(lab, lab.terms)
    return n


def forward_sums(defn: term.Defn) -> tuple[ForwardSum, ...]:
    sums = []
    for t in term.walk(defn.out):
        if not isinstance(t, (term.Ein, term.Red, term.Rec)) or t.name is None:
            continue
        if isinstance(t, term.Ein):
            summed = tuple(dict.fromkeys(lab for a in t.args for lab in a.labels if lab not in t.labels))
            if not any(isinstance(a, term.Input) and a.one_hot and set(summed) & set(a.labels) for a in t.args):
                sums.append(ForwardSum(t.name, _length(summed, t.args), False))
        elif isinstance(t, term.Red):
            sums.append(ForwardSum(t.name, _length(t.over, (t.arg,)), False))
        else:
            sums.append(ForwardSum(t.name, t.memory, False))
    return tuple(sums)



def sum_names(defn: term.Defn, formed, trained: bool) -> frozenset[tuple[str, bool]]:
    """`Primitive.sum_rule`'s structure: the sums its term names, each with whether it is a forward one; a gradient's
    only where it reaches an input whose gradient is formed (``formed(index)``) or a trained parameter."""
    nodes = term.walk(defn.out)
    live = {}
    reaches = _live(live, formed, trained)
    for t in nodes:         # a recurrence's slots: its operands', its state any operand's
        if isinstance(t, term.Rec):
            live |= {id(s): reaches(a) for s, a in zip(t.at, t.args)}
            live[id(t.state)] = any(map(reaches, t.args))
    names = {(s.what, True) for s in forward_sums(defn)}
    for t in nodes:
        if isinstance(t, term.Rec):
            names |= {(t.grad, False)} if t.grad and any(map(reaches, t.args)) else set()
        else:
            names |= {(g, False) for a, g in zip(t.operands, getattr(t, "grads", ())) if g and reaches(a)}
    return frozenset(names)


def _live(live: dict, formed, trained: bool):
    def reaches(t: term.Term) -> bool:
        if id(t) not in live:
            live[id(t)] = (formed(t.index) if isinstance(t, term.Input) else trained if isinstance(t, term.Param)
                           else any(map(reaches, t.operands)))
        return live[id(t)]
    return reaches
