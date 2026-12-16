"""Sum sites bound by a term and its pullback. A sum is identified by its instruction, not its display name."""
from __future__ import annotations

from dataclasses import dataclass

from ..assumptions import Coherence
from ..exponents import ONE, Mono
from . import counts, diff
from .contractions import summed
from .term import BATCH, POSITION, Bc, Co, Const, Defn, Label, Move, Rec, Red, Sel, Term


def _positive(t):
    if isinstance(t, Sel):
        return True
    if isinstance(t, Co):
        return t.fn in ("sq", "abs", "exp") or t.fn == "mul" and all(map(_positive, t.args))
    return False


def coherence(t):
    """Terms of one sign have the aligned upper reading. Other laws need a premise."""
    return Coherence.ALIGNED if isinstance(t, Red) and _positive(t.arg) else None


def _statistic(t):
    """A statistic broadcast through a unary chain or an additive constant."""
    while isinstance(t, Co):
        if len(t.args) == 1 or t.fn == "add" and isinstance(t.args[1], Const):
            t = t.args[0]
        else:
            break
    return t if isinstance(t, Red) else None


def _order(root):
    """List outer contractions before their factors, and statistics in evaluation order."""
    seen, stack = set(), [(root, False)]
    while stack:
        t, done = stack.pop()
        if done:
            yield t
        elif t not in seen:
            seen.add(t)
            if isinstance(t, Red):
                stack.append((t, True))
            else:
                yield t
            stack.extend((a, False) for a in t.operands)
            if isinstance(t, Rec):
                stack.extend(((t.next, False), (t.out, False)))


@dataclass(frozen=True)
class Gradient:
    port: int | None
    target: Term
    over: tuple[Label, ...]
    length: Mono | None
    statistic: Red | None = None

    @property
    def peer(self):
        ix = self.target.ix if isinstance(self.target, Move) else None
        return isinstance(ix, Bc) and ix.extent == ix.axis

    @property
    def what(self):
        if self.peer:
            return f"broadcast gradient of input {self.port}"
        if isinstance(self.target, Rec):
            return "state gradient"
        if self.statistic:
            x = self.statistic.arg
            if isinstance(x, Co) and x.fn == "sq":
                return "radial gradient"
            return f"{self.statistic.name or self.statistic.how} gradient"
        return " x ".join(l.name for l in self.over) + " gradient"


def gradients(defn: Defn, formed, trained):
    """The cotangent contractions on live paths. A parameter's hard per-step uses come from the graph."""
    adjoints = diff.adjoint(defn)
    seen = set()
    for i, adj in adjoints.items():
        if i is None:
            if trained:
                yield Gradient(None, adj, (), None)
            continue
        if not formed(i):
            continue
        copies = {}
        for t in _order(adj):
            if t in seen:
                continue
            seen.add(t)
            if isinstance(t, Rec) and t.reverse:
                yield Gradient(i, t, (), t.memory)
            if isinstance(t, diff.Transpose) and isinstance(t.source, Move):
                ix = t.source.ix
                if isinstance(ix, Bc) and ix.axis == ix.extent:
                    copies[ix.axis] = t.source
            if not isinstance(t, diff.Differential):
                continue
            labels = summed(t)
            stat = _statistic(t.like)
            if stat and stat.groups != 1 and set(labels) == set(stat.over) - set(stat.labels):
                # The repeated group's copies are summed by Red's transpose.
                yield Gradient(i, t.like, stat.over, counts.length(stat), stat)
            elif labels:
                yield Gradient(i, t.like, labels, counts.length(t), stat)
        if copies:
            lengths = [lab.count for lab in copies]
            length = None if None in lengths else sum(lengths, ONE)
            yield Gradient(i, next(iter(copies.values())), tuple(copies), length)


def sites(primitive, op, d, defn, formed):
    """Pair every forward instruction with its declaration; do not merge sites with the same name."""
    declared = dict(counts.inventory(op, defn, primitive.count_dims(op)))
    forward = [(t, declared[t]) for t in _order(defn.out) if t in declared]
    backward = gradients(defn, lambda i: formed(op, d, i), op.param is not None and op.param.trainable)
    # List direct contractions, then statistics in the same order as their forward sites, then weights.
    order = {t: j for j, (t, _) in enumerate(forward)}
    # Peer expansions are charged once in Primitive.accumulations, including on otherwise sum-free terms.
    local = (g for g in backward if not g.peer)
    return forward, sorted(local, key=lambda g: (g.port is None, order.get(g.statistic, -1)))


def slot_count(stat):
    return sum((l.terms for l in stat.over if l.sort in (POSITION, BATCH)), ONE)
