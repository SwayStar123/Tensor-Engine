"""Exponential rows: support, score reads, and the inputs cut off by a constant weight."""
import math
from dataclasses import dataclass, replace
from fractions import Fraction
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


def _singular(n) -> bool:
    """Whether ``n`` is singular where an operand vanishes, as a normaliser in any spelling is: a quotient, reciprocal,
    log, or a power whose exponent is not a nonnegative literal."""
    if not isinstance(n, term.Co):
        return False
    if n.fn == "pow":
        q = number(n.args[1])
        return q is None or q < 0
    return n.fn in ("div", "reciprocal", "rsqrt", "log")


@dataclass(frozen=True)
class _Degree:
    """How a term depends on sums of entries, read through its product structure: the total positive and negative
    powers at which sums enter it, a dependence of no exact power (``loose``), the log of one (``log``), and an
    inverse of no exact power (``inverted``)."""
    up: Fraction = Fraction(0)
    down: Fraction = Fraction(0)
    loose: bool = False
    log: bool = False
    inverted: bool = False

    def __bool__(self):
        return bool(self.up or self.down or self.loose or self.log or self.inverted)

    def __mul__(self, other):
        return _Degree(self.up + other.up, self.down + other.down, self.loose or other.loose, self.log or other.log,
                       self.inverted or other.inverted)

    def __pow__(self, q):
        """The ``q``-th power (None: an unknown one, which may invert)."""
        if q is None:
            return _Degree(inverted=bool(self))
        if q == 1:
            return self
        loose = self.loose or self.log
        if q >= 0:
            return _Degree(q * self.up, q * self.down, loose and q > 0, False, self.inverted)
        return _Degree(q * self.down, q * self.up, False, False, self.inverted or loose)

    def blurred(self):
        return _Degree(loose=bool(self), inverted=self.inverted)

    def exp(self):
        """As an exponent: a subtracted log is an inverse."""
        return self ** None if self.log else self.blurred()

    def normalises(self) -> bool:
        """Whether the powers can meet x * (sum x)^-1: the sums inverted to a total power of at least one (they may be
        one sum in several spellings), or to an unknown power."""
        return self.inverted or self.down <= -1


_POWERS = {"sqrt": Fraction(1, 2), "sqrt0": Fraction(1, 2), "sq": Fraction(2), "rsqrt": Fraction(-1, 2),
           "reciprocal": Fraction(-1), "neg": Fraction(1), "abs": Fraction(1)}
_ADDITIVE = ("add", "sub", "max", "min", "clamp")       # with number operands: a regulariser keeps the power


def _inverted(n) -> tuple:
    """The operands ``n`` inverts or exponentiates: where it is singular (`_singular`), and an exponent."""
    if isinstance(n, term.Co) and n.fn == "exp" or _singular(n) and n.fn == "pow":
        return n.args
    return (n.args[n.fn == "div"],) if _singular(n) else ()


def _summing(n) -> bool:
    """A sum, mean or contraction of entries; of coordinates and literals alone it is a count, a constant."""
    if not (isinstance(n, term.Red) and n.how in ("sum", "mean") or isinstance(n, term.Ein) and contracts(n)):
        return False
    return not all(isinstance(x, term.Pred | term.Const | term.Co) for a in n.operands for x in term.walk(a))


def _degree(n, xs) -> _Degree:
    """``n``'s degree from its operands' (an input's, a sum's: `_degrees`)."""
    match n:
        case term.Move() | term.Stop() if len(xs) == 1:
            return xs[0]
        case term.Ein() | term.Co(fn="mul"):
            return math.prod(xs, start=_Degree())
        case term.Co(fn="div"):
            return xs[0] * xs[1] ** Fraction(-1)
        case term.Co(fn="pow"):
            return xs[0] ** number(n.args[1]) * xs[1].exp()
        case term.Co(fn=fn) if fn in _POWERS and len(xs) == 1:
            return xs[0] ** _POWERS[fn]
        case term.Co(fn="log"):
            return _Degree(log=bool(xs[0]), inverted=xs[0].inverted)
        case term.Co(fn="exp"):
            return xs[0].exp()
        case term.Co(fn=fn) if fn in _ADDITIVE and sum(number(a) is None for a in n.args) == 1:
            return next(x for x, a in zip(xs, n.args) if number(a) is None)
        case term.Co(fn="add" | "sub") if any(x.log for x in xs):
            return _Degree(log=True, inverted=any(x.inverted for x in xs))
    return math.prod(xs, start=_Degree()).blurred()


def _degrees(op, out, below=False) -> dict:
    """`_Degree` of each (node of ``out``, whether an inverting node reads it). A sum, mean or contraction is a sum at
    power one, whatever it sums. An input is read through its producer only below an inverting node (`_inverted`) and
    above any sum: the sum a row divides by may be another op's output; a producer without a term is an unknown
    dependence."""
    from ..primitives import of
    found, todo = {}, [(out, below)]
    while todo:
        n, inv = key = todo[-1]
        args = term.children(n, auxiliary=True)
        keys = [(a, not _summing(n) and (inv or any(a is b for b in _inverted(n)))) for a in args]
        if missing := [k for k in keys if k not in found]:
            todo.extend(missing)
            continue
        todo.pop()
        if _summing(n):
            found[key] = _Degree(up=Fraction(1))
        elif not isinstance(n, term.Input):
            found[key] = _degree(n, [found[k] for k in keys])
        elif not inv or (p := op.inputs[n.index].producer) is None:
            found[key] = _Degree()
        elif (d := term_for(of(p), p)) is None:
            found[key] = _Degree(loose=True)
        else:
            found[key] = _degrees(p, d.out, True)[d.out, True]
    return found


@dependent
def candidate(op, defn):
    """Unknown row analyses must not suppress a score premise or substitute the weight scale. Not a candidate only
    where the structure proves no weight row: no exponential beside a singular node, and no node inverting sums to a
    total power of one or to an unknown power (`_Degree.normalises`; a norm inverts one to a half)."""
    if defn is None:
        return False
    nodes = term.walk(defn.out, auxiliary=True)
    if has_exponential(nodes) and any(map(_singular, nodes)):
        return True
    return any(d.normalises() for d in _degrees(op, defn.out).values())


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
