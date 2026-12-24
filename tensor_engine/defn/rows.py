"""Exponential rows: support, score reads, and the inputs cut off by a constant weight."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

from .. import core
from . import bounds, term
from .canonical import number, rebuild
from .contractions import contracts, has_exponential
from .memo import dependent, term_for
from .scalar import _extent, _list, divisor, program


@dataclass(frozen=True)
class Row:
    axis: term.Label
    inputs: tuple
    flat: tuple
    direct: int | None
    ordered: bool
    quotient: tuple | None    # (weight, summed exponential, denominator): the weight is their quotient


def _bare(n):
    """``n`` through single-operand views and stops (they move or freeze entries, never rescale them)."""
    while isinstance(n, term.Move | term.Stop) and len(term.children(n)) == 1:
        n = term.children(n)[0]
    return n


def _summing(n) -> bool:
    return isinstance(n, term.Red) and n.how in ("sum", "mean") or isinstance(n, term.Ein) and contracts(n)


class _Reading:
    """Structural keys and product factors over an op's term and, one level up, its inputs' producers' terms. Keys
    ignore labels and read inputs by tensor: a false match only sends one more term to the core."""

    def __init__(self, op, out):
        self.op, self.intern, self.key, self.held, self.made, self.factors = op, {}, {}, [], {}, {}
        self.numbers = set()
        self._read(out, op.inputs)

    def _id(self, local, args=()):
        return self.intern.setdefault((local, args), len(self.intern))

    def _read(self, out, tensors):
        for n in term.walk(out, auxiliary=True):
            if id(n) in self.key:
                continue
            self.held.append(n)     # ids stay unique while held
            args = tuple(self.key[id(a)] for a in term.children(n, auxiliary=True))
            match n:
                case term.Move() | term.Stop() if len(args) == 1:
                    self.key[id(n)] = args[0]
                case term.Input():
                    self.key[id(n)] = self._id(("input", id(tensors[n.index]), n.one_hot))
                case term.Co():
                    self.key[id(n)] = self._id(("co", n.fn, repr(n.attr)), args)
                case term.Red():
                    self.key[id(n)] = self._id(("red", n.how), args)
                case term.Param() | term.Buf() | term.Draw() | term.Fac():
                    self.key[id(n)] = self._id(("held", id(n)), args)
                case term.Const() if (q := number(n)) is not None:
                    self.key[id(n)] = self._id(("number", q))
                    self.numbers.add(self.key[id(n)])
                case _:
                    self.key[id(n)] = self._id((type(n).__name__,), args)

    def made_by(self, n):
        """The term of the op producing input ``n``, read in its own inputs' tensors (None: no such term)."""
        n = _bare(n)
        if not isinstance(n, term.Input) or (p := self.op.inputs[n.index].producer) is None:
            return None
        if p not in self.made:
            from ..primitives import of
            d = term_for(of(p), p)
            self.made[p] = None if d is None else d.out
            if d is not None:
                self._read(d.out, p.inputs)
        return self.made[p]

    def aliases(self, n) -> set:
        """``n``'s key and, for an op input, its producer's output key."""
        return {self.key[id(n)]} | ({self.key[id(m)]} if (m := self.made_by(n)) is not None else set())

    def reductions(self, n):
        """The sums, means and contractions inside ``n``, and inside the producer of an input there."""
        for x in term.walk(n, auxiliary=True):
            if _summing(x):
                yield x
            elif (m := self.made_by(x)) is not None:
                yield from (y for y in term.walk(m, auxiliary=True) if _summing(y))

    def product(self, n) -> Counter:
        """``n`` as a multiset of factors, read as the core reads a product: mul, an entrywise Ein, div, reciprocal,
        pow(., -1), and exp(a - log d) as exp(a) * d^-1. A factor is ("f", key) or ("inv", node)."""
        if id(n) in self.factors:
            return self.factors[id(n)]
        b = _bare(n)
        found = Counter({("f", self.key[id(n)]): 1})
        if isinstance(b, term.Ein) and not contracts(b):
            found = sum((self.product(a) for a in b.args), Counter())
        elif isinstance(b, term.Co):
            match b.fn, b.args:
                case "mul", (x, y):
                    found = self.product(x) + self.product(y)
                case "div", (x, y):
                    found = self.product(x) + Counter({("inv", y): 1})
                case "reciprocal", (y,):
                    found = Counter({("inv", y): 1})
                case "pow", (y, q) if number(q) == -1:
                    found = Counter({("inv", y): 1})
                case "exp", (diff,) if (isinstance(diff := _bare(diff), term.Co) and diff.fn == "sub"
                                        and isinstance(log := _bare(diff.args[1]), term.Co) and log.fn == "log"):
                    exp = self._id(("co", "exp", repr(None)), (self.key[id(diff.args[0])],))
                    found = Counter({("f", exp): 1, ("inv", log.args[0]): 1})
        self.factors[id(n)] = found
        return found

    def keys(self, product: Counter) -> Counter:
        return Counter({(k[0], k[1] if k[0] == "f" else self.key[id(k[1])]): c for k, c in product.items()})

    def normalises(self, n) -> bool:
        """Whether product ``n`` holds x * (sum x)^-1: an inverse of an argument reaching a reduction whose summand is
        another factor (or its producer's output), or whose summand's non-constant factors all are."""
        whole = self.product(n)
        for inv in (k[1] for k in whole if k[0] == "inv"):
            others = self.keys(whole - Counter({("inv", inv): 1}))
            for r in self.reductions(inv):
                summands = (r.arg,) if isinstance(r, term.Red) else r.args
                factors = self.keys(sum((self.product(s) for s in summands), Counter()))
                factors = Counter({k: c for k, c in factors.items() if k[1] not in self.numbers or k[0] != "f"})
                if len(summands) == 1 and any(others[("f", a)] for a in self.aliases(summands[0])):
                    return True
                if factors and not factors - others:
                    return True
        return False


@dependent
def candidate(op, defn):
    """Unknown row analyses must not suppress a score premise or substitute the weight scale. A candidate holds a
    self-normalising product (`_Reading.normalises`), or both an exponential and a quotient (a net under it)."""
    nodes = term.walk(defn.out, auxiliary=True)
    if has_exponential(nodes) and any(isinstance(n, term.Co) and n.fn == "div" for n in nodes):
        return True
    reading = _Reading(op, defn.out)
    return any(isinstance(_bare(n), term.Co | term.Ein) and reading.normalises(n) for n in nodes)


@dependent
def _states(graph):
    """Tensors serving as state operands of folds, including a state read through a view."""
    from ..primitives import of
    return {op.inputs[x.index] for op in graph.ops
            if (d := term_for(of(op), op)) and isinstance(d.out, term.Fold)
            for x in term.walk(d.out.stream) if isinstance(x, term.Input)}


def _inserts(op, nodes, labels):
    """Bindings of input axes to inserted producer axes, and both links of the producer fold."""
    from ..primitives import of
    for x in nodes:
        if not isinstance(x, term.Input) or not any(a.sort == term.ENTRIES for a in x.labels):
            continue
        parent = op.inputs[x.index].producer
        if parent is None or not (d := term_for(of(parent), parent)):
            continue
        match d.out:
            case term.Fold(step=term.Move(ix=term.Bc(extent=int(n)) as ix) as step, stream=state):
                if len(step.labels) == len(x.labels):
                    axis = x.labels[step.labels.index(ix.axis)]
                    ids = {v: j for j, v in enumerate(term.walk(d.out))}
                    yield f"{x.index} {labels[axis]} {ids[step]} {ids[state]} {n}"


@lru_cache(maxsize=4096)
def _ask(wire):
    return core.ask("scalar.row " + wire)


def row(op, defn, graph=None):
    if not core.available() or not candidate(op, defn):
        return None
    return _row(op, defn, graph)


@dependent
def _row(op, defn, graph):
    nodes, wire, labels = program(op, defn)
    if any(isinstance(n, term.Rec) for n in nodes):
        return None
    fixed = []
    for lab, k in labels.items():
        n = lab.extent.extent if isinstance(lab.extent, term.Dim) else _extent(lab)
        if n is not None:
            fixed.append(f"{k} {n}")
    starts = list(_inserts(op, nodes, labels)) if graph is not None else []
    states = [i for i, t in enumerate(op.inputs) if t in _states(graph)] if starts else []
    reply = _ask(f"{wire} {_list(fixed)} {_list(starts)} {_list(states)}")
    if reply == "_":
        return None
    weight, _, k, used, flat, direct, ordered, e, d = reply.split()
    inputs = tuple(j for j, b in enumerate(used[:-1]) if b == "1")
    quotient = None if e == "_" else (nodes[int(weight)], nodes[int(e)], nodes[int(d)])
    return Row(tuple(labels)[int(k)], inputs, tuple(b == "1" for b in flat),
               None if direct == "_" else int(direct), ordered == "1", quotient)


_certifying = set()


def certified(op, defn):
    """``defn`` with its row's weight, however spelled, as its summed exponential over its denominator: the spelling the
    core certifies equal to it (`rowReply_sound`), so every term reading sees one spelling. Encoding the row reads the
    op's parameter law, which reads its term: that nested read gets the term as written, so a fact it memoises must not
    depend on the weight's spelling (`memo.term_for` then overwrites the stored term)."""
    if id(op) in _certifying or not core.available() or not candidate(op, defn):
        return defn
    _certifying.add(id(op))
    try:
        r = _row(op, defn, None)
    finally:
        _certifying.discard(id(op))
    if r is None or r.quotient is None:
        return defn
    weight, e, d = r.quotient
    if isinstance(weight, term.Co) and weight.fn == "div" and weight.args == (e, d):
        return defn     # terms compare by identity: a rebuild would hide this term from identity-keyed readers
    known = {}
    for x in term.walk(defn.out, auxiliary=True):
        known[x] = term.Co(weight.labels, "div", (e, d)) if x is weight else rebuild(x, known)
    return replace(defn, out=known[defn.out])


def flat_at(op, defn, values, graph):
    out = defn.out
    if core.available() and (image := bounds.image(out)):
        i = out.args[0].index
        c = values[i]
        # The registry supplies the executed derivative certificate, including torch's breakpoint convention.
        if c is not None and all(image.derivative_vanishes(x, dtype) for x, dtype in c.points()):
            return [j == i for j in range(len(values))], False
    if (r := row(op, defn, graph)) and any(r.flat) and divisor(op, defn, ()):
        return list(r.flat[:-1]), r.flat[-1]
    return [False] * len(op.inputs), False
