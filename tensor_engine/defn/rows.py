"""Exponential rows: support, score reads, and the inputs cut off by a constant weight."""
from dataclasses import dataclass, replace
from functools import lru_cache

from .. import core
from . import bounds, contractions, term
from .canonical import number, rebuild
from .memo import dependent, fact, table, term_for
from .scalar import _extent, _list, divisor, program


@dataclass(frozen=True)
class Row:
    axes: tuple[term.Label, ...]
    scores: term.Term
    shift: bool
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


@fact
def candidate(out):
    """Unknown row analyses must not suppress a score premise or substitute the weight scale."""
    nodes = term.walk(out, auxiliary=True)
    return contractions.has_exponential(nodes) and any(map(_singular, nodes))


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


@fact
def sources(out):
    """Propose cuts before layout binding. Check the local wire in `source`, positive extents on the kernel."""
    from .correspondence import labelled
    if not core.available() or not candidate(out):
        return {}
    nodes = term.walk(out)
    if not all(map(labelled, nodes)):
        return {}
    nodes, wire, labels = program(None, term.Defn(out))
    reply = iter(core.ask(f"scalar.sources {wire}").split())
    ordered = tuple(labels)
    return {nodes[int(i)]: (nodes[int(s)], tuple(ordered[int(k)] for k in ks.split(",")))
            for i, s, ks in zip(reply, reply, reply, strict=True)}


def source(out):
    """The local wire of sourceAt_sound has no function attributes or unnamed permutations."""
    if any(isinstance(n, term.Co) and n.attr is not None for n in term.walk(out)):
        return None
    return sources(out).get(out)


@dataclass(frozen=True)
class PathProfile:
    plain: bool
    affine: bool
    fixed: bool
    separate: bool

    def wire(self):
        return " ".join(str(int(b)) for b in (self.plain, self.affine, self.fixed, self.separate))


@lru_cache(maxsize=4096)
def _profile(wire):
    return PathProfile(*(b == "1" for b in core.ask("scalar.profile " + wire).split()))


def profile(x):
    """Reuse one certified summary per producer over all paths to this tensor."""
    from ..primitives import of
    from ..primitives.base import _upstream
    known = table("score Jacobian profiles")
    known[None] = PathProfile(True, True, True, True)
    for step in _upstream(x, known):
        rule = of(step)
        facts = int(rule.parameter_jacobian(step)), int(rule.affine(step)), int(
            step.param is not None and step.param.trainable)
        parents = _list(known[t.producer].wire() for t in step.inputs)
        known[step] = _profile(f"{facts[0]} {facts[1]} {facts[2]} {parents}")
    return known[x.producer]


def fixed_slices(lines):
    """Split at the protocol limit, comparing every piece with the same first coordinate."""
    from .scalar import _number
    height, width = lines.shape
    for start in range(0, height, 256):
        batch = lines[start:start+256]
        for lo in range(1, width, 256):
            chunks = _list(f"{_number(anchor)} {_list(map(_number, piece))}"
                           for anchor, piece in zip(batch[:, 0].tolist(), batch[:, lo:lo+256].tolist(), strict=True))
            if core.ask("scalar.slices " + chunks) != "1":
                return False
    return True


@lru_cache(maxsize=4096)
def _broadcast(wire):
    return core.ask("scalar.broadcast " + wire).split()


def broadcast(users, varies=()):
    """The common broadcast domain and whether the bias's feature occurrences are in it."""
    from ..primitives.base import ANY, FEATURES, KEYS, POSITION, BroadcastShift, broadcasts
    if not core.available():
        return frozenset(), False
    ids = {}

    def axes(labels):
        return _list(ids.setdefault(l, len(ids)) for l in labels)

    def domain(kinds):
        if kinds & {ANY, POSITION}:
            return "*"
        if shifts := broadcasts(kinds):
            shift, = shifts
            return "*" if shift.allowed is None else "+ " + axes(shift.allowed)
        return "+ 0" if kinds & {FEATURES, KEYS} else "?"

    encoded = _list(domain(k) for k in users)
    ok, tag, *support = _broadcast(f"{encoded} {axes(varies)}")
    labels = tuple(ids)
    shifts = [s for k in users for s in broadcasts(k)]
    mixed = any(s.through_sum for s in shifts)
    if tag == "+":
        result = frozenset({BroadcastShift(frozenset(labels[int(i)] for i in support), mixed)})
    elif tag == "*":
        # A table upstream still needs a position-incidence check on a feature-unrestricted row.
        result = frozenset({POSITION, BroadcastShift(None, mixed)} if shifts else {POSITION})
    else:
        result = frozenset()
    return result, ok == "1"


def row(op, defn, graph=None, *, varies=()):
    """The bound row. Its shift bit is for this exact support (by default a scalar)."""
    if not core.available() or not candidate(defn.out):
        return None
    return _row(op, defn, graph, tuple(varies))


@dependent
def _row(op, defn, graph, varies):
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
    if any(l not in labels for l in varies):
        return None
    reply = _ask(f"{wire} {_list(fixed)} {_list(starts)} {_list(states)} {_list(labels[l] for l in varies)}")
    if reply == "_":
        return None
    weight, scores, axes, shift, used, flat, direct, ordered, e, d = reply.split()
    inputs = tuple(j for j, b in enumerate(used[:-1]) if b == "1")
    quotient = None if e == "_" else (nodes[int(weight)], nodes[int(e)], nodes[int(d)])
    ordered_labels = tuple(labels)
    return Row(tuple(ordered_labels[int(k)] for k in axes.split(",")), nodes[int(scores)], shift == "1",
               inputs, tuple(b == "1" for b in flat),
               None if direct == "_" else int(direct), ordered == "1", quotient)


_certifying = set()


def certified(op, defn):
    """``defn`` with its row's weight, however spelled, as its summed exponential over its denominator: the spelling the
    core certifies equal to it (`rowReply_sound`), so every term reading sees one spelling. Encoding the row reads the
    op's parameter law, which reads its term: that nested read gets the term as written, so a fact it memoises must not
    depend on the weight's spelling (`memo.term_for` then overwrites the stored term)."""
    if defn is None or id(op) in _certifying or not core.available() or not candidate(defn.out):
        return defn
    _certifying.add(id(op))
    try:
        r = _row(op, defn, None, ())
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
