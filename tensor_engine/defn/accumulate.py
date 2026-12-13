"""Sum sites bound by a term and its pullback. A sum is identified by its instruction, not its display name."""
from __future__ import annotations

from dataclasses import dataclass

from ..assumptions import Coherence
from ..exponents import ONE, Mono
from ..graph import Dim
from . import counts, diff
from .contractions import grouped_row, mixture_axis, normalized, pairwise, scaled_sum, summed
from .term import (BATCH, ENTRIES, FEATURE, KEY, POSITION, Aff, Bc, Cat, Co, Const, Defn, Ein, Fac, Fold, Input,
                   Label, Move, Rec, Red, Sel, Term, walk)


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
        return (self.port is not None and isinstance(self.target, Move) and isinstance(self.target.ix, Bc)
                and self.target.ix.extent == self.target.ix.axis)

    @property
    def what(self):
        if self.peer:
            return f"broadcast gradient of input {self.port}"
        if self.port is None and self.length is None:
            return "weight gradient"
        if normalized(self.target):
            return "mixing-weight gradient"
        if self.port is None and any(l.sort == ENTRIES for l in self.over) and not self.statistic:
            return "query gradient"
        if isinstance(self.target, Fold):
            return "stack gradient"
        if isinstance(self.target, Move):
            if isinstance(self.target.ix, Bc):
                return "copies gradient"
            if isinstance(self.target.ix, Aff):
                return "window gradient"
        if isinstance(self.target, Rec):
            return "state gradient"
        if self.statistic:
            x = self.statistic.arg
            if isinstance(x, Co) and x.fn == "sq":
                return ("key " if any(l.sort == ENTRIES for l in self.statistic.labels) else "") + "radial gradient"
            if isinstance(x, Co) and x.fn == "exp":
                return "weighted gradient"
            return f"{self.statistic.name or self.statistic.how} gradient"
        return " x ".join(l.name for l in self.over) + " gradient"


def _normalizers(out):
    """The common shift cancels. In a diagonal read the alias reduction is the same weighted sum."""
    totals, shifts, aliases = {}, set(), set()
    for t in walk(out):
        if parts := normalized(t):
            e, total = t.args
            shifts.add((e.args[0], e.args[0].args[1]))
            totals[t] = total if parts[2] is None else total.args[0]
        if parts := grouped_row(t):
            axis, masked, _ = parts
            if axis.count == ONE:
                aliases.add((masked, (t.args[1].pred[2],)))
    return totals, shifts, aliases


def _append(t):
    return (isinstance(t, Fold) and isinstance(t.step, Move) and isinstance(t.step.ix, Cat)
            and t.step.ix.out.sort == ENTRIES and t.stream in t.step.args)


def _copies(t):
    return (isinstance(t, Move) and isinstance(t.ix, Bc) and t.ix.axis.sort == FEATURE
            and t.ix.extent != 1 and t.ix.axis != t.ix.extent)


def repeated_features(out):
    """A chain of feature expansions has one transpose sum over their Cartesian product."""
    return tuple(t for t in walk(out) if _copies(t))


def gradients(defn: Defn, formed, trained):
    """The cotangent contractions on live paths. A parameter's hard per-step uses come from the graph."""
    adjoints = diff.adjoint(defn)
    totals, shifts, aliases = _normalizers(defn.out)
    grouped = set()
    seen = set()
    for t in walk(defn.out):
        if _append(t) and isinstance(t.stream, Input) and formed(t.stream.index):
            yield Gradient(t.stream.index, t, (), t.count)
    for i, adj in adjoints.items():
        if not (trained if i is None else formed(i)):
            continue
        copies = {}
        for t in _order(adj):
            if t in seen:
                continue
            seen.add(t)
            if isinstance(t, diff.Differential):
                if t.source in totals and t.like is t.source.args[1]:
                    stat = totals[t.source]
                    yield Gradient(i, t.like, stat.over, counts.length(stat), stat)
                    continue
                if (t.source, t.like) in shifts or (t.source, summed(t)) in aliases:
                    continue
                if i is None and t.like not in totals:
                    # The parameter first contracts over source entries, then over its hard uses.
                    if not (isinstance(t.source, Ein) and any(l.sort == ENTRIES for l in summed(t))
                            and isinstance(t.like, Move)):
                        continue
            elif i is None:
                continue
            if isinstance(t, Rec) and t.reverse:
                yield Gradient(i, t, (), t.memory)
            if isinstance(t, diff.Transpose) and isinstance(t.source, Move):
                ix = t.source.ix
                if isinstance(ix, Bc) and ix.axis == ix.extent:
                    copies[ix.axis] = t.source
                if (isinstance(ix, Aff) and ix.tap is not None and isinstance(ix.kernel, Dim)
                        and ix.stride != ix.kernel):
                    yield Gradient(i, t.source, (ix.tap,), ix.tap.terms)
            if not isinstance(t, diff.Differential):
                continue
            labels = summed(t)
            stat = _statistic(t.like)
            if stat and stat.groups != 1 and set(labels) == set(stat.over) - set(stat.labels):
                # The repeated group's copies are summed by Red's transpose.
                if stat not in grouped:
                    grouped.add(stat)
                    yield Gradient(i, t.like, stat.over, counts.length(stat), stat)
            elif labels:
                yield Gradient(i, t.like, labels, counts.length(t), stat)
        if i is None:
            yield Gradient(None, adj, (), None)
        if copies:
            lengths = [lab.count for lab in copies]
            length = None if None in lengths else sum(lengths, ONE)
            yield Gradient(i, next(iter(copies.values())), tuple(copies), length)


def product(t, out):
    """A term scale can be subtracted only when every factor is accounted for."""
    if isinstance(t, Red):
        reduction = scaled_sum(out)
        return (t.arg,) if reduction and reduction[0] is t else ()
    if isinstance(out, Co) and out.fn == "mul" and isinstance(out.args[1], Fac):
        out = out.args[0]
    if t is not out or not isinstance(t, Ein):
        return ()
    args = t.args
    if all(isinstance(a, (Input, Const)) for a in args):
        return tuple(a for a in args if isinstance(a, Input))
    return ()


def pair_name(site, output):
    """A retained key label gives a pair. Contracting it instead gives a weighted value."""
    if any(l.sort == KEY for l in output.labels):
        return "query gradient" if any(l.sort == KEY for l in site.over) else "key gradient"
    if any(l.sort == KEY for l in site.target.labels):
        return "value gradient" if any(l.sort == POSITION for l in site.over) else "probability gradient"
    return site.what


def sites(primitive, op, d, defn, formed):
    """Pair every forward instruction with its declaration; do not merge sites with the same name."""
    declared = dict(counts.inventory(op, defn, primitive.count_dims(op), primitive))
    forward = [(t, declared[t]) for t in _order(defn.out) if t in declared]
    # A position pair or mixture reads both sides' cotangents, including graph inputs with a gradient reading.
    paired = {a.index for t in declared
              if mixture_axis(t) or isinstance(t, Ein) and len(t.args) == 2 and pairwise(t)
              for a in walk(t) if isinstance(a, Input)}

    def live(i):
        if i in paired and d.grad.get(op.output.name) is not None:
            return d.grad.get(op.inputs[i].name) is not None
        return formed(op, d, i)
    backward = list(gradients(defn, live, op.param is not None and op.param.trainable))
    if not forward and len(op.inputs) == 1 and d.grad.get(op.output.name) is not None:
        expansions = repeated_features(defn.out)
        if expansions:
            axes = tuple(t.ix.axis for t in expansions)
            backward.append(Gradient(0, expansions[0], axes, sum((l.terms for l in axes), ONE)))
    # Direct contractions, then statistics in reverse evaluation order, then weights.
    order = {t: j for j, t in enumerate(reversed(declared))}
    # Peer expansions are charged once in Primitive.accumulations, including on otherwise sum-free terms.
    local = (g for g in backward if not g.peer)
    return forward, sorted(local, key=lambda g: (g.length is None, g.port is None and not g.statistic,
                                                 order.get(g.statistic, -1)))


def slot_count(stat):
    return sum((l.terms for l in stat.over if l.sort in (POSITION, BATCH)), ONE)
