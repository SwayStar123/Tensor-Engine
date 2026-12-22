"""Sum sites bound by a term and its pullback. A sum is identified by its instruction, not its display name."""
from __future__ import annotations

from dataclasses import dataclass

from ..assumptions import Coherence
from ..exponents import ONE, Mono
from . import counts, diff
from .contractions import fold_sum, summed
from .term import (BATCH, POSITION, Aff, Bc, Co, Const, Defn, Drop, Ein, Fac, Fold, Input, Label, Mod, Move, Param,
                   Radix, Rec, Red, Sel, Slot, Stop, Term, walk)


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
    """A statistic broadcast through a unary chain, or plus terms constant along its summed labels."""
    if isinstance(t, Red):
        return t
    if isinstance(t, Co) and len(t.args) == 1:
        return _statistic(t.args[0])
    if isinstance(t, Co) and t.fn == "add":
        stats = [(s, a) for a in t.args if (s := _statistic(a)) is not None]
        if len(stats) == 1 and not any(set(a.labels) & set(stats[0][0].over) for a in t.args if a is not stats[0][1]):
            return stats[0][0]
    return None


def _entry(t, leaf):
    """The scale of one entry of a product of leaves (``leaf``: an `Input`'s, `Param`'s, `Fac`'s or the cotangent
    `Slot`'s); None outside that form."""
    if isinstance(t, (Input, Param, Fac, Slot)):
        return leaf(t)
    if isinstance(t, Const):
        return t.scale if callable(t.value) else None if isinstance(t.value, (int, float)) and not t.value else ONE
    if isinstance(t, Sel) or isinstance(t, Co) and t.fn == "ones_like":
        return ONE
    if isinstance(t, (Stop, Move)) and len(t.operands) == 1:
        return _entry(t.operands[0], leaf)
    if isinstance(t, diff.Transpose) and isinstance(t.source, Move) and isinstance(t.source.ix, Radix):     # a regroup
        return _entry(t.grad, leaf)
    if isinstance(t, Co) and t.fn in ("mul", "div") or isinstance(t, Ein) and not summed(t):     # a product
        parts = [_entry(a, leaf) for a in t.operands]
        if None not in parts:
            return parts[0] - parts[1] if isinstance(t, Co) and t.fn == "div" else sum(parts, ONE)
    return None


def _value(t, site, scale, leaf):
    """The scale of ``site``'s value inside ``t`` of scale ``scale``, through products with leaves; else None."""
    if t is site:
        return scale
    if isinstance(t, Move) and len(t.args) == 1 or isinstance(t, Co) and t.fn == "neg":
        return _value(t.operands[0], site, scale, leaf)
    if isinstance(t, Co) and t.fn in ("mul", "div"):
        inner = [a for a in t.args if site in walk(a, bodies=False)]
        if len(inner) == 1 and (t.fn == "mul" or inner[0] is t.args[0]):
            others = [_entry(a, leaf) for a in t.args if a is not inner[0]]
            if None not in others:
                rest = sum(others, ONE)
                return _value(inner[0], site, scale - rest if t.fn == "mul" else scale + rest, leaf)
    return None


def product_gain(root: Term, site: Term, out: Mono, leaf) -> Mono | None:
    """A linear sum's |result| / |term| read off the scale ``out`` of ``root`` and its leaves' (``leaf``): a
    contraction of leaf products, a sum or mean of one, or a transpose summing copies of one, ``root`` being it times
    leaves; None for any other term."""
    divisor = ONE
    if isinstance(site, Red) and site.how in ("sum", "mean"):
        summand = _entry(site.arg, leaf)
        if site.how == "mean":
            divisor = counts.length(site, masked=False)
    elif isinstance(site, Ein):
        parts = [_entry(a, leaf) for a in site.args]
        summand = None if None in parts else sum(parts, ONE)
    elif isinstance(site, diff.Transpose):
        summand = _entry(site.grad, leaf)
    else:
        return None
    value = _value(root, site, out, leaf)
    if summand is None or value is None:
        return None
    return value + divisor - summand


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
    sum: Term | None = None         # the cotangent contraction, inside its port's adjoint ``root``
    root: Term | None = None
    sole: bool = False              # the only input the adjoint reaches

    @property
    def peer(self):
        ix = self.target.ix if isinstance(self.target, Move) else None
        return isinstance(ix, Bc) and ix.extent == ix.axis

    @property
    def what(self):
        if self.peer:
            return f"broadcast gradient of input {self.port}"
        if isinstance(self.target, Move):
            return "copies gradient"
        if isinstance(self.target, Rec):
            return "state gradient"
        if isinstance(self.target, Fold):
            return f"{self.target.name or 'stream'} gradient"
        if self.statistic:
            x = self.statistic.arg
            if isinstance(x, Co) and x.fn == "sq":
                return "radial gradient"
            return f"{self.statistic.name or self.statistic.how} gradient"
        return "input gradient" if self.sole else f"input {self.port} gradient"


def gradients(defn: Defn, formed, trained):
    """The cotangent contractions on live paths. A parameter's hard per-step uses come from the graph."""
    adjoints = diff.adjoint(defn)
    seen = set()
    for i, adj in adjoints.items():
        if i is None:
            if trained:
                yield Gradient(None, diff.parameter_adjoint(defn), (), None)
            continue
        if not formed(i):
            continue
        for f in walk(defn.out):
            # a stream the steps pass on (a stack): an entry's gradient sums the reads of the later steps
            if (isinstance(f, Fold) and isinstance(f.stream, Input) and f.stream.index == i and not fold_sum(f)
                    and f.stream in walk(f.step)):
                yield Gradient(i, f, (), f.count)
        peers, copies = {}, {}
        for t in _order(adj):
            if t in seen:
                continue
            seen.add(t)
            if isinstance(t, Rec) and t.reverse:
                yield Gradient(i, t, (), t.memory)
            if isinstance(t, diff.Transpose) and isinstance(t.source, Move):
                ix = t.source.ix
                if isinstance(ix, Bc) and ix.extent != 1:       # the transpose sums the copies
                    (peers if ix.axis == ix.extent else copies)[ix.axis] = t
            if not isinstance(t, diff.Differential):
                continue
            labels = summed(t)
            stat = _statistic(t.like)
            if stat and stat.groups != 1 and set(labels) == set(stat.over) - set(stat.labels):
                # The repeated group's copies are summed by Red's transpose.
                yield Gradient(i, t.like, stat.over, counts.length(stat), stat)
            elif labels:
                yield Gradient(i, t.like, labels, counts.length(t), stat, t, adj, len(adjoints.keys() - {None}) == 1)
        for group in (peers, copies):
            if group:
                lengths = [lab.count if lab.count is not None or lab.dim is None else lab.dim.size for lab in group]
                length = None if None in lengths else sum(lengths, ONE)
                transposes = set(group.values())
                first = next(iter(group.values()))
                yield Gradient(i, first.source, tuple(group), length,
                               sum=first if len(transposes) == 1 else None, root=adj)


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


# Dense products, statistics and their expansions: every use's term is read at each parameter entry. `Slot` is the
# output cotangent the adjoint is seeded with.
_DENSE = (Slot, diff.Differential, Input, Const, Fac, Param, Co, Red, Stop, diff.Transpose)


def _tie(c):
    """A measure-zero tie test the pullback inserts (`diff.partial`: sqrt0, prod), not a mask."""
    return isinstance(c, Co) and c.fn == "equal" and any(isinstance(a, Const) and not a.labels for a in c.args)


def _partial_read(t):
    """Why ``t`` reads some uses' terms only, or None."""
    if isinstance(t, Input) and t.one_hot:
        return "a one-hot lookup"
    if isinstance(t, Const) and t.labels:
        return "a mask table"
    if isinstance(t, Co) and t.fn == "where" and not _tie(t.args[0]):
        if any(isinstance(c, Input) or isinstance(c, Const) and c.labels for c in walk(t.args[0])):
            return "a data-dependent mask"
    if isinstance(t, Move):
        ix = t.ix
        if isinstance(ix, Aff) and (ix.tap is not None or ix.kernel != 1):
            return "a tap window (one entry read from many windows)"
        if isinstance(ix, Mod) and ix.extent not in (None, ix.axis, ix.axis.dim):
            return "a tiling (an extent other than the axis's)"
        if not isinstance(ix, (Aff, Radix, Bc, Drop, Mod)):
            return f"a {type(ix).__name__} index map (a gather or join)"
        return None
    if not isinstance(t, _DENSE):
        return f"a {type(t).__name__}"
    return None


def unmodeled(adjoint):
    """Why a parameter's adjoint reads only some uses' terms, which `weight_gradient`'s share ONE does not count;
    None: it reads them all."""
    return next(filter(None, map(_partial_read, walk(adjoint))), None)


def slot_count(stat):
    return sum((l.terms for l in stat.over if l.sort in (POSITION, BATCH)), ONE)
