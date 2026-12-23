"""Exponential rows: support, score reads, and the inputs cut off by a constant weight."""
from dataclasses import dataclass
from functools import lru_cache

from .. import core
from ..primitives.base import POSITIVE
from . import bounds, term
from .canonical import number
from .memo import dependent, term_for
from .scalar import _extent, _list, divisor, program
from .signs import signs


@dataclass(frozen=True)
class Row:
    axis: term.Label
    inputs: tuple
    flat: tuple
    direct: int | None
    ordered: bool


def _singular(n) -> tuple:
    """The operands of ``n`` it is singular at where they vanish: a divisor, the argument of a reciprocal, rsqrt or log,
    a power's base unless its exponent is a nonnegative literal."""
    if not isinstance(n, term.Co):
        return ()
    match n.fn:
        case "div":
            return n.args[1:]
        case "reciprocal" | "rsqrt" | "log":
            return n.args
        case "pow" if (q := number(n.args[1])) is None or q < 0:
            return n.args[:1]
    return ()


def _summed(n, sign) -> bool:
    """Whether ``n`` sums strictly positive entries over an axis: a sum or mean reduction, or a contraction."""
    if isinstance(n, term.Red) and n.how in ("sum", "mean"):
        return sign[id(n.arg)] == POSITIVE
    if isinstance(n, term.Ein) and {a for x in n.args for a in x.labels} - set(n.labels):
        return all(sign[id(x)] == POSITIVE for x in n.args)
    return False


@dependent
def candidate(op, defn):
    """Unknown row analyses must not suppress a score premise or substitute the weight scale: a weight row is any sum
    of strictly positive entries (`signs`, real arithmetic) that reaches an operand singular at zero."""
    from ..primitives.base import entry_sign
    reached = {id(n): n for s in term.walk(defn.out, auxiliary=True) for o in _singular(s)
               for n in term.walk(o, auxiliary=True) if isinstance(n, term.Red | term.Ein)}

    def summed(inputs):
        sign = signs(defn.out, inputs)
        return any(_summed(n, sign) for n in reached.values())
    # Signs are monotone in the inputs': all None and all POSITIVE bracket the answer before any is read.
    if not reached or not summed(lambda i: POSITIVE):
        return False
    return summed(lambda i: None) or summed(lambda i: entry_sign(op.inputs[i]))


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
    _, _, k, used, flat, direct, ordered = reply.split()
    inputs = tuple(j for j, b in enumerate(used[:-1]) if b == "1")
    return Row(tuple(labels)[int(k)], inputs, tuple(b == "1" for b in flat),
               None if direct == "_" else int(direct), ordered == "1")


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
