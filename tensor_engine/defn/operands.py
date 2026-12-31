"""How a term's output reads its inputs: whose feature coordinates it carries (`carried`), which pairs meet in one
entry (`meetings`)."""
from __future__ import annotations

from itertools import combinations

from .diff import tangent
from .term import FEATURE, Co, Ein, Fold, Input, Move, Rec, Red, Stop, walk


def _inputs(t, memo) -> frozenset:
    if id(t) not in memo:
        memo[id(t)] = (frozenset((t.index,)) if isinstance(t, Input)
                       else frozenset().union(*(_inputs(x, memo) for x in _read(t))))
    return memo[id(t)]


def _read(t) -> tuple:
    """The terms ``t``'s value reads: its operands and a masked max's eligibility."""
    return (*t.operands, *((t.first,) if isinstance(t, Red) and t.first is not None else ()))


def _statistic(t, memo) -> bool:
    """Every input ``t`` reads is read through a sum or mean (a normaliser's statistic)."""
    if id(t) not in memo:
        memo[id(t)] = (not isinstance(t, Input) and (isinstance(t, Red) and t.how in ("sum", "mean")
                                                     or all(_statistic(x, memo) for x in _read(t))))
    return memo[id(t)]


def _linear(t, inputs, stats) -> bool:
    """``t`` is linear in its one input-reached operand, entry by entry: a move, or a scaling by an input-free factor or
    by a normaliser's statistic."""
    if isinstance(t, (Move, Stop, Fold)) or isinstance(t, Co) and t.fn in ("neg", "identity"):
        return True
    reached = [k for k, x in enumerate(t.operands) if _inputs(x, inputs)]
    scaled = [k for k in reached if not _statistic(t.operands[k], stats)]
    return len(scaled) == 1 and (isinstance(t, Ein) and len(reached) == 1 or isinstance(t, Co) and (
        t.fn == "mul" or t.fn == "div" and scaled == [0]))


def _additive(t) -> bool:
    return isinstance(t, Co) and t.fn in ("add", "sub") or isinstance(t, Red) and t.how in ("sum", "mean") and (
        t.first is None)


def _same_sum(statistic, other, inputs, stats, placed) -> bool:
    """``statistic`` reads its inputs only through ``other``, or through what ``other`` is a one-operand linear map
    of, its entries summed there (none only ``placed`` side by side)."""
    def over(t, node, memo) -> bool:
        if id(t) not in memo:
            memo[id(t)] = t is node or not _inputs(t, inputs) or not isinstance(t, Input) and all(
                over(x, node, memo) for x in _read(t))
        return memo[id(t)]

    while not over(statistic, other, {}):
        if not _linear(other, inputs, stats):
            return False
        reads = [x for x in _read(other) if _inputs(x, inputs)     # a joined block is kept, a scaling factor not
                 and not (isinstance(other, (Co, Ein)) and _statistic(x, stats))]
        if len(reads) != 1:      # several operands joined: none of them is the whole of ``other``
            return False
        other = reads[0]
    return not placed.get(id(other))


def meetings(defn) -> tuple[tuple[tuple[int, int], ...], bool]:
    """The input pairs meeting in one entry, and whether every one of them is only added: met at an addition or a sum
    and kept a sum by every node above (an addition, a linear node, or a scaling by a normaliser's statistic of the
    same sum; a scaling by any other statistic is a product). Entries a move places side by side meet at the first node
    above that is not linear or that sums a label."""
    inputs, stats = {}, {}
    added, mixed, placed = {}, {}, {}
    for t in walk(defn.out, bodies=False, auxiliary=True):
        kids = _read(t)
        reached = [_inputs(x, inputs) for x in kids]
        a = [set(added.get(id(x), ())) for x in kids]
        m = set().union(*(mixed.get(id(x), ()) for x in kids))
        side = set().union(*(placed.get(id(x), ()) for x in kids))
        new = {(min(i, j), max(i, j)) for r, q in combinations(reached, 2) for i in r for j in q if i != j}
        linear = _linear(t, inputs, stats)
        contracts = linear and isinstance(t, Ein) and any(lab not in t.labels for x in kids for lab in x.labels)
        additive = _additive(t) or contracts
        if isinstance(t, Move):
            side |= new - set().union(*a) - m
            new = set()
        elif contracts or not linear:
            new |= side
            side = set()
        if isinstance(t, Co) and t.fn in ("mul", "div") and len(kids) == 2:
            for k, x in enumerate(kids):     # a normaliser's statistic of a sum the other operand carries
                if _statistic(x, stats) and not _statistic(kids[1 - k], stats):
                    if _same_sum(x, kids[1 - k], inputs, stats, placed):
                        m -= mixed.get(id(x), set()) & a[1 - k]
                    else:
                        m |= new
                    m |= a[k] - a[1 - k]
                    a[k] = set()
        keep = additive or linear
        sums = set().union(*a)
        if not keep:
            m |= sums
            sums = set()
        m |= new - sums if not additive else set()
        sums |= new - m if additive else set()
        added[id(t)], mixed[id(t)], placed[id(t)] = sums - m, m, side
    a, m = added[id(defn.out)], mixed[id(defn.out)]
    return tuple(sorted(a | m)), bool(a) and not m


def _counts(t) -> dict:
    dims = [lab.dim for lab in t.labels if lab.sort == FEATURE and lab.dim is not None]
    return {d: dims.count(d) for d in dims}


def _mixing(out) -> set:
    """Dims an input names on more labels than the output (an (n, n) mixing's): not a coordinate space."""
    top = _counts(out)
    return {d for t in walk(out) if isinstance(t, Input) for d, n in _counts(t).items() if n > max(1, top.get(d, 0))}


class _Carry:
    """The feature labels of one input that reach each node as its own coordinates (None: lost)."""

    def __init__(self, index, weight, mixing):
        self.index, self.weight, self.mixing, self.inputs, self.seen = index, weight, mixing, {}, {}

    def reached(self, t) -> bool:
        return bool(_inputs(t, self.inputs))

    def exclusive(self, node, j) -> set:
        theirs = {lab for i, x in enumerate(node.operands) if i != j and self.reached(x) for lab in x.labels}
        return {lab for lab in node.operands[j].labels
                if lab in node.labels and lab not in theirs and lab.dim not in self.mixing}

    def weighted(self, node, k) -> bool:
        """Operand ``k`` is what a mixing node's other operands weight: it alone names an output feature or, none
        naming one, it alone names an output label."""
        mine = {j: self.exclusive(node, j) for j, x in enumerate(node.operands) if self.reached(x)}
        features = {j for j, labs in mine.items() if any(lab.sort == FEATURE for lab in labs)}
        return k in features if features else [j for j, labs in mine.items() if labs] == [k]

    def keeps(self, node, k, own):
        arg, out = node.operands[k], set(node.labels)
        if node is self.weight:
            return None
        if isinstance(node, Move):        # a regroup or window: labels it makes from own ones are own
            return own & out | (out - set(arg.labels) if (set(arg.labels) - out) & own else set())
        if isinstance(node, Red):
            return None if set(node.over) & own else own & out
        if isinstance(node, (Ein, Rec)):
            summed = {lab for x in node.operands for lab in x.labels} - out
            mixes = isinstance(node, Rec) or summed and any(self.reached(x) for j, x in enumerate(node.operands)
                                                            if j != k)
            if mixes:
                return own & out if self.weighted(node, k) else None
            return None if summed & own else own & out
        if isinstance(node, Co) and node.fn in ("mul", "div") and any(
                lab.sort == FEATURE and lab.dim not in self.mixing and lab not in arg.labels for lab in node.labels):
            return None       # broadcast over a coordinate: a weight
        return own & out

    def step(self, t, k, own):
        kept = None if own is None else self.keeps(t, k, set(own))
        return None if kept is None else frozenset(kept)

    def __call__(self, t) -> set:
        """The own label sets the input's occurrences under ``t`` bring to it."""
        if id(t) not in self.seen:
            if isinstance(t, Input):
                found = {frozenset(lab for lab in t.labels if lab.sort == FEATURE)} if t.index == self.index else set()
            else:
                found = {self.step(t, k, own) for k, x in enumerate(t.operands) for own in self(x)}
            self.seen[id(t)] = found
        return self.seen[id(t)]


def carried(op, defn, normalisation) -> tuple:
    """The inputs whose feature coordinates the output carries (none of a term with an exponential row the core did not
    analyse, as without the core: its weights are not told from values): read with a first-order change of value along a path
    that sums none of their own coordinates (a mixing's weighted operand excepted), broadcasts them over no other
    coordinate and is not an exponential normalisation's weight (its scores: ``normalisation``'s, where no quotient
    is found)."""
    from .rows import candidate, row
    found = row(op, defn)
    if found is None and normalisation is None and candidate(defn.out):
        return ()
    weight = found.quotient[0] if found is not None and found.quotient else None
    scores = () if weight is not None or normalisation is None else normalisation[1]
    mixing = _mixing(defn.out)
    return tuple(x for i, x in enumerate(op.inputs)
                 if i not in scores and tangent(defn, i, values=True) is not None
                 and any(own is not None for own in _Carry(i, weight, mixing)(defn.out)))
