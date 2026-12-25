"""The update law of a traced optimizer step (`optim_trace.Trace`), read off its normal form.

The verified core normalises the step's scalar program (`Core/StepLaw.lean`: sums of products of powers of atoms,
proved equal to the program wherever its reported premises hold); everything here reads that form or asks the core
whether two expressions share one (`Law.same`), never decides an identity itself. Without the core nothing is read.

`read` gives the `Law`: the effective gradient g + c p (coupled L2), the decay factor on the parameter, the direction
per unit lr over the step's new state, each state entry's recurrence and first value (`State.first`: the reading
transform's to check), and the first step's direction checked as the general one over that state. A transform
recognises its own law in it (`calculus.Transform.reads`)."""
from __future__ import annotations

import dataclasses
import math
import weakref
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

from . import core
from .defn import term
from .errors import FrontendError
from .optim_trace import GRAD, PARAM, Trace

HALF = Fraction(1, 2)
REDUCED = ("sum:", "mean:")     # a reduction's function name: how, then the labels it reduces
_INTERNED: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


@dataclass(frozen=True, eq=False)
class Expr:
    """A scalar expression: ``op`` one of l (leaf), q (literal), +, *, / (inverse), r (root), a (absolute value) or
    f (any other function, ``name``)."""
    op: str
    args: tuple = ()
    name: object = None

    def __new__(cls, op, args=(), name=None):
        """Interned: equal expressions are one object, so shared subterms compare and hash by identity."""
        key = (op, tuple(map(id, args)), name)
        found = _INTERNED.get(key)
        if found is None:
            found = _INTERNED[key] = super().__new__(cls)
        return found

    def __add__(self, other):
        return Expr("+", (self, lift(other)))

    __radd__ = __add__

    def __mul__(self, other):
        return Expr("*", (self, lift(other)))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -lift(other)

    def __rsub__(self, other):
        return lift(other) + -self

    def __truediv__(self, other):
        return self * Expr("/", (lift(other),))

    def __rtruediv__(self, other):
        return lift(other) * Expr("/", (self,))

    def __pow__(self, exponent):
        """A rational power: integers by products, halves by roots; any other exponent (an expression too) as a
        function, which the core reads at a literal natural exponent and at base 1."""
        if isinstance(exponent, Expr):
            return fn("pow", self, exponent)
        q = Fraction(exponent)
        if q < 0:
            return Expr("/", (self ** -q,))
        if q.denominator == 2:
            return root(self) ** q.numerator
        if q.denominator != 1:
            return fn(f"pow:{q}", self)
        out = lift(1)
        for _ in range(q.numerator):
            out = out * self
        return out

    def __rpow__(self, base):
        """c ** x = exp(x ln c) at a positive literal c, as `aten_lowering` reads it."""
        return fn("exp", self * lift(math.log(base)))


def lift(value) -> Expr:
    return value if isinstance(value, Expr) else Expr("q", name=Fraction(value))


def leaf(index: int) -> Expr:
    return Expr("l", name=index)


def fn(name: str, *args) -> Expr:
    return Expr("f", tuple(map(lift, args)), name)


def root(x) -> Expr:
    return Expr("r", (lift(x),))


def absolute(x) -> Expr:
    return Expr("a", (lift(x),))


def maximum(a, b) -> Expr:
    """max(a, b) as `aten_lowering` reads it: (a + b + |a - b|) / 2."""
    return (lift(a) + b + absolute(lift(a) - b)) * HALF


def where(condition: Expr, x, y) -> Expr:
    """condition x + (1 - condition) y as `aten_lowering` reads torch.where."""
    return condition * x + fn("nonpositive", condition) * y


UNARY = {"neg": lambda x: -x, "sqrt": root, "abs": absolute, "reciprocal": lambda x: 1 / x,
         "rsqrt": lambda x: 1 / root(x)}


def from_term(t: term.Term, cuts: dict[int, Expr], memo: dict | None = None) -> Expr:
    """A lowered term as an expression: its value at one entry, a reduction read by congruence over its labels.
    ``cuts``: terms (by identity) read as the given expressions instead."""
    memo = {} if memo is None else memo
    if id(t) in cuts:
        return cuts[id(t)]
    if id(t) in memo:
        return memo[id(t)]

    def of(x):
        return from_term(x, cuts, memo)

    if isinstance(t, term.Input):
        out = leaf(t.index)
    elif isinstance(t, term.Const):
        out = lift(t.value)
    elif isinstance(t, term.Stop) or isinstance(t, term.Move) and isinstance(t.ix, term.Bc):
        (inner,) = (t.arg,) if isinstance(t, term.Stop) else t.args
        out = of(inner)       # the same value: a detach, a broadcast of a reduced value
    elif isinstance(t, term.Move) and isinstance(t.ix, term.Mod) and not t.ix.shift:
        out = fn(f"relabel:{t.ix.axis.name}>{t.ix.out.name}", of(t.args[0]))
    elif isinstance(t, term.Ein):
        # a contraction is a function of its operands as tensors: read by congruence, as a reduction
        names = "|".join(",".join(sorted(lab.name for lab in x.labels)) for x in (t, *t.args))     # entries by label
        out = fn(f"ein:{names}", *map(of, t.args))
    elif isinstance(t, term.Red):
        out = fn(f"{t.how}:{','.join(lab.name for lab in t.over)}", of(t.arg))
    elif isinstance(t, term.Co):
        args = [of(a) for a in t.args]
        if t.fn == "add":
            out = sum(args[1:], args[0])
        elif t.fn == "sub":
            out = args[0] - args[1]
        elif t.fn == "mul":
            out = math.prod(args[1:], start=args[0])
        elif t.fn == "div":
            out = args[0] / args[1]
        elif t.fn == "pow":
            out = args[0] ** t.args[1].value
        elif t.fn == "power":
            out = args[0] ** args[1]
        elif t.fn in UNARY:
            out = UNARY[t.fn](*args)
        else:
            out = fn(t.fn, *args)
    else:
        raise FrontendError(f"its step computes a {type(t).__name__} term, which the step law does not read")
    memo[id(t)] = out
    return out


Poly = tuple      # ((coefficient, ((atom, exponent), ...)), ...)


@dataclass(frozen=True)
class Atom:
    kind: str                   # l, r, a, s, f
    of: object = None           # a leaf's index, a root's atom, a function's name
    args: tuple[Poly, ...] = ()


@dataclass
class Normal:
    """The core's reply: the atom table, each requested expression's form over it, and the premises it holds under."""
    atoms: tuple[Atom, ...]
    forms: tuple[Poly, ...]
    nonzero: frozenset[int]
    nonneg: frozenset[int]
    _atoms: dict = field(default_factory=dict, repr=False)

    @cached_property
    def leaves(self) -> tuple[frozenset[int], ...]:
        """Per atom, the leaves it is a function of."""
        out = []
        for atom in self.atoms:
            if atom.kind == "l":
                out.append(frozenset({atom.of}))
            elif atom.kind == "r":
                out.append(out[atom.of])
            else:
                out.append(frozenset().union(*(self.reads(p, out) for p in atom.args)))
        return tuple(out)

    def reads(self, poly: Poly, leaves=None) -> frozenset[int]:
        leaves = self.leaves if leaves is None else leaves
        return frozenset().union(*(leaves[a] for _, mono in poly for a, _ in mono))

    def expr(self, poly: Poly) -> Expr:
        """``poly`` as an expression again."""
        out = lift(0)
        for coefficient, mono in poly:
            product = lift(coefficient)
            for a, exponent in mono:
                product = product * self.atom(a) ** exponent
            out = out + product
        return out

    def atom(self, index: int) -> Expr:
        if index not in self._atoms:
            self._atoms[index] = self._atom(index)
        return self._atoms[index]

    def _atom(self, index: int) -> Expr:
        atom = self.atoms[index]
        match atom.kind:
            case "l":
                return leaf(atom.of)
            case "r":
                return root(self.atom(atom.of))
            case "a":
                return absolute(self.expr(atom.args[0]))
            case "s":
                return self.expr(atom.args[0])
        return fn(atom.of, *(self.expr(p) for p in atom.args))

    def affine(self, poly: Poly, index: int) -> tuple[Poly, Poly] | None:
        """(A, R) with ``poly`` = A x + R, x leaf ``index`` and neither A nor R reading x; None if it is not."""
        x = next((k for k, atom in enumerate(self.atoms) if atom.kind == "l" and atom.of == index), None)
        slope, rest = [], []
        for coefficient, mono in poly:
            others = tuple(f for f in mono if f[0] != x)
            if any(index in self.leaves[a] for a, _ in others):
                return None
            if others == mono:
                rest.append((coefficient, mono))
            elif dict(mono)[x] == 1:
                slope.append((coefficient, others))
            else:
                return None
        return tuple(slope), tuple(rest)


def _program(exprs) -> tuple[list[str], list[int]]:
    lines, index = [], {}

    def emit(e: Expr) -> int:
        if e in index:
            return index[e]
        args = [emit(a) for a in e.args]
        match e.op:
            case "l":
                line = f"l {e.name}"
            case "q":
                line = f"q {e.name.numerator} {e.name.denominator}"
            case "f":
                line = f"f {e.name} {len(args)} {' '.join(map(str, args))}".rstrip()
            case _:
                line = f"{e.op} {' '.join(map(str, args))}"
        lines.append(line)
        index[e] = len(lines) - 1
        return index[e]

    return lines, [emit(e) for e in exprs]


class _Reply:
    def __init__(self, text: str):
        self.tokens = iter(text.split())

    def int(self) -> int:
        return int(next(self.tokens))

    def many(self, read) -> tuple:
        return tuple(read() for _ in range(self.int()))

    def poly(self) -> Poly:
        def one():
            coefficient = Fraction(self.int(), self.int())
            return coefficient, self.many(lambda: (self.int(), self.int()))
        return self.many(one)

    def atom(self) -> Atom:
        kind = next(self.tokens)
        if kind in "lr":
            return Atom(kind, self.int())
        if kind == "f":
            return Atom(kind, next(self.tokens), self.many(self.poly))
        return Atom(kind, None, (self.poly(),))


def normal(exprs) -> Normal:
    """The core's normal forms of ``exprs`` over one atom table. Raises `FrontendError` without the core (nothing is
    read then) or past its size bound."""
    if not core.available():
        raise FrontendError(f"{core.UNAVAILABLE.name}: an optimizer's step is read only by the verified core's "
                            "normal form (tools/build_core.py)")
    lines, outputs = _program(exprs)
    answer = core.ask(f"steplaw {len(lines)} {' '.join(lines)} {len(outputs)} {' '.join(map(str, outputs))}")
    if answer == "_":
        raise FrontendError("its step's normal form passes the core's size bound")
    reply = _Reply(answer)
    return Normal(reply.many(reply.atom), reply.many(reply.poly), frozenset(reply.many(reply.int)),
                  frozenset(reply.many(reply.int)))


def substituted(e: Expr, by: dict[Expr, Expr], memo: dict | None = None) -> Expr:
    memo = {} if memo is None else memo
    if e in by:
        return by[e]
    if e not in memo:
        memo[e] = Expr(e.op, tuple(substituted(a, by, memo) for a in e.args), e.name) if e.args else e
    return memo[e]


@dataclass(frozen=True)
class State:
    """One state entry of the step: ``old`` its leaf before the step, ``new`` the leaf the direction reads it by
    after, ``next`` its new value over the old state, ``first`` its value after the first step (the empty state's).
    ``entry``: one value per parameter entry (else one per tensor). ``decay``, ``input``: next = decay old + input
    where it is affine in its own old value with neither reading it."""
    name: str
    old: Expr
    new: Expr
    next: Expr
    first: Expr
    entry: bool
    decay: Expr | None = None
    input: Expr | None = None


@dataclass
class Law:
    """p <- decay p - lr direction (see module docstring). ``g``: the effective gradient's leaf, g + coupled p;
    ``t``: the step index (None: the step keeps no count); ``settings``: each symbolic group setting's leaf and
    value; ``first``: the first step's direction over its new per-entry state, equal to ``direction`` at the first
    step's per-tensor state and t = 1."""
    g: Expr
    coupled: Expr | None
    lr: Expr
    decay: Expr
    direction: Expr
    first: Expr
    t: Expr | None
    states: dict[str, State]
    settings: dict[str, tuple[Expr, float]]
    states_count: Expr | None = None        # the step count before the step (``t`` - 1 as the state holds it)
    scale: Fraction = Fraction(1)           # the direction's literal content, the factor `unit` divides out
    shape: tuple[int, ...] = ()             # the probe parameter's
    p: Expr | None = None                   # the parameter's leaf
    # each whole-tensor sum or mean of the parameter alone the step reads (its norm), by the leaf standing for it
    weights: dict = field(default_factory=dict)
    _executed: dict = field(default_factory=dict, repr=False)

    def same(self, a, b) -> bool:
        """Whether the core gives ``a`` and ``b`` one normal form (their values then agree under the core's
        reported premises, `stock_reading.PROBED`)."""
        forms = normal((lift(a), lift(b)))
        if forms.forms[0] == forms.forms[1]:
            return True
        # a form's nested sums are as their program built them: read back and normalised again, they are their own
        again = normal(tuple(forms.expr(poly) for poly in forms.forms))
        return again.forms[0] == again.forms[1]

    @property
    def names(self) -> dict[str, Expr]:
        named = {name: e for name, (e, _) in self.settings.items()} | {"g": self.g}
        for state in self.states.values():
            named |= {state.name: state.new, f"{state.name} (before the step)": state.old}
        return named | {f"weight statistic {k}": e for k, e in enumerate(self.weights)}

    def value(self, e) -> float | None:
        """``e`` at the group's settings: exact where it is a literal or one setting, else in floats; None where it
        reads anything but settings."""
        values = {leaf_.name: value for leaf_, value in self.settings.values()}
        form = normal((lift(e),))
        (poly,) = form.forms
        if not form.reads(poly) <= values.keys():
            return None
        return _evaluate(form.expr(poly), values)

    def setting(self, e) -> Expr | None:
        """The setting's leaf ``e`` is exactly."""
        return next((own for own, _ in self.settings.values() if self.same(e, own)), None)

    def reads(self, e) -> frozenset[Expr]:
        form = normal((lift(e),))
        return frozenset(leaf(k) for k in form.reads(form.forms[0]))

    @property
    def entries(self) -> list[State]:
        """The per-entry state, without the step count's and schedules' per-tensor entries."""
        return [state for state in self.states.values() if state.entry]

    def moment(self, state: State, power: int, zero_start: bool = True) -> tuple[Expr, Expr] | None:
        """(decay, gain) where ``state`` <- decay state + gain g^power per entry (``zero_start``: from zero, so its
        first value is gain g^power); None where it is not."""
        if state.decay is None or not state.entry:
            return None
        gain = state.input / self.g ** power
        if not self.reads(gain) <= {e for e, _ in self.settings.values()} or self.reads(state.decay) - {
                e for e, _ in self.settings.values()}:
            return None
        if zero_start and not self.same(state.first, gain * self.g ** power):
            return None
        return state.decay, gain

    def ema(self, state: State, power: int) -> Expr | None:
        """beta where ``state`` is the zero-started EMA of g^power: beta state + (1 - beta) g^power."""
        read = self.moment(state, power)
        return read[0] if read is not None and self.same(read[1], 1 - read[0]) else None

    def bound(self, expected, fixed: bool = False) -> Expr | None:
        """The setting (or 0) at which ``expected(setting)`` is the direction (``fixed``: at the group's values of the
        settings it does not read); None: none, or several, or an ``expected`` of None."""
        found = []
        for e in [*(e for e, _ in self.settings.values()), lift(0)]:
            own = expected(e)
            if own is not None and self.same(own, self.at_values(self.direction, own) if fixed else self.direction):
                found.append(e)
        return found[0] if len(found) == 1 else None

    def unit(self) -> "Law":
        """The law per unit of `scale`: a step that is a literal factor (a constant of the probe's shape) times it."""
        return dataclasses.replace(self, direction=self.direction / self.scale, first=self.first / self.scale,
                                   scale=Fraction(1))

    def trust_ratio(self) -> "Law | None":
        """The law of Q where the direction is ||W||_F Q / ||Q||_F, ||W||_F the one weight statistic; None: it is
        not. Checked by the core on the direction rebuilt from Q."""
        if len(self.weights) != 1:
            return None
        ((weight, norm2),) = self.weights.items()
        if not self.same(norm2, fn(norm2.name, self.p * self.p)) or norm2.name.count(",") != len(self.shape) - 1:
            return None
        form = normal((self.direction,))
        for index, atom in enumerate(form.atoms):       # the root of a whole-tensor sum the direction divides by
            if atom.kind != "r" or form.atoms[atom.of].kind != "f" or form.atoms[atom.of].of != norm2.name:
                continue
            q = self.direction * form.atom(index) / root(weight)
            if self.same(self.direction, root(weight) * q / root(fn(norm2.name, q * q))):
                return dataclasses.replace(self, direction=q, weights={})
        return None

    def at_values(self, e: Expr, keep: Expr) -> Expr:
        """``e`` with every setting ``keep`` does not read at its value in the group."""
        kept = _leaves(keep)
        return substituted(e, {own: lift(value) for own, value in self.settings.values() if own not in kept})

    def executed(self, function, matrix: Expr, *scalars: Expr) -> Expr | None:
        """``function`` (torch code the engine executes) of ``matrix`` in the probe's shape and ``scalars``, lowered
        as the step was; None where it does not lower."""
        from . import optim_trace
        if function not in self._executed:
            try:
                (out,) = optim_trace.lowered(function, (self.shape, *((),) * len(scalars)))
                self._executed[function] = from_term(out, {})
            except FrontendError:
                self._executed[function] = None
        own = self._executed[function]
        return None if own is None else substituted(own, dict(zip(map(leaf, range(1 + len(scalars))),
                                                                   (matrix, *scalars))))

    def describe(self) -> str:
        names = {e.name: name for name, e in self.names.items()}
        form = normal((self.direction,))
        text = _show(form.expr(form.forms[0]), names)
        return text if len(text) <= 400 else f"{text[:400]}..."


def _evaluate(e: Expr, values: dict):
    args = [_evaluate(a, values) for a in e.args]
    match e.op:
        case "l":
            return values[e.name]
        case "q":
            return e.name
        case "+":
            return args[0] + args[1]
        case "*":
            return args[0] * args[1]
        case "/":
            return 1 / args[0]
        case "r":
            return math.sqrt(args[0])
        case "a":
            return abs(args[0])
    if e.name.startswith("pow:"):
        return args[0] if args[0] in (0, 1) else float(args[0]) ** float(Fraction(e.name[4:]))
    return {"exp": math.exp, "log": math.log, "pow": math.pow}[e.name](*map(float, args))


def _show(e: Expr, names: dict) -> str:
    args = [_show(a, names) for a in e.args]
    match e.op:
        case "l":
            return names.get(e.name, f"x{e.name}")
        case "q":
            return str(e.name)
        case "+":
            return f"({' + '.join(a for a in args if a != '0') or '0'})"
        case "*":
            return " ".join(a for a in args if a != "1") or "1"
        case "/":
            return f"1/{args[0]}"
        case "r":
            return f"sqrt({args[0]})"
        case "a":
            return f"|{args[0]}|"
    return f"{e.name}({', '.join(args)})"


def _subterms(e: Expr, seen: set | None = None) -> set[Expr]:
    seen = set() if seen is None else seen
    if e not in seen:
        seen.add(e)
        for a in e.args:
            _subterms(a, seen)
    return seen


def _leaves(e: Expr) -> set[Expr]:
    return {x for x in _subterms(e) if x.op == "l"}


@dataclass(frozen=True)
class Read:
    """A transform's reading of a law: itself at the settings it read, and the law's expressions that are its betas
    and its eps (None: it reads none)."""
    transform: object
    betas: tuple[Expr, Expr] | None = None
    eps: Expr | None = None


def read(trace: Trace) -> Law:
    """The law of ``trace``'s step. Raises `FrontendError` naming what it is not: a step not lr times a map of the
    gradient history, a parameter read outside a decay factor and coupled L2, a first step that is not the general
    step from the empty state."""
    leaves = trace.leaves
    p, g = (leaf(next(k for k, l in enumerate(leaves) if l.kind == kind)) for kind in (PARAM, GRAD))
    settings = {l.name: (leaf(k), l.value) for k, l in enumerate(leaves) if l.kind == "setting"}
    if "lr" not in settings:
        raise FrontendError("its group holds no nonzero float lr: the rules scale the group's lr")
    lr = settings["lr"][0]
    fresh = iter(range(len(leaves), 3 * len(leaves) + 1))
    effective = leaf(next(fresh))
    state_ids = trace.state()
    new = {k: leaf(next(fresh)) for k in state_ids}
    # the parameter's new value over the states' new values: each state's output term cut where the step reads it
    cuts = {id(out): new[k] for k, out in zip(state_ids, trace.outputs[1:]) if not isinstance(out, term.Input)}
    memo: dict = {}
    nexts = {k: from_term(out, {}, memo) for k, out in zip(state_ids, trace.outputs[1:])}
    stepped = from_term(trace.outputs[0], cuts)
    # a state entry the parameter's update never reads (an average of the iterates) is no part of the law
    live, frontier = set(), _leaves(stepped)
    while frontier - live:
        live |= frontier
        frontier = set().union(*(_leaves(nexts[k]) for k in state_ids if leaf(k) in live or new[k] in live))
    dead = [k for k in state_ids if leaf(k) not in live and new[k] not in live]
    keep = [position for position, k in enumerate(state_ids) if k not in dead]
    state_ids = tuple(state_ids[position] for position in keep)
    nexts = {k: nexts[k] for k in state_ids}
    first_terms = (trace.first[0], *(trace.first[1 + position] for position in keep))
    # the step count, and each per-tensor schedule (a function of the count and settings alone): read from before the
    # step it is its recurrence one step back (at the first step too: `first` is checked against it)
    per_tensor = [k for k, out in zip(trace.state(), trace.outputs[1:]) if k in state_ids and not out.labels]
    scalars = normal([nexts[k] for k in per_tensor])
    counters = [k for k, poly in zip(per_tensor, scalars.forms)
                if scalars.affine(poly, k) == ((((Fraction(1), ()),)), ((Fraction(1), ()),))]
    if len(counters) > 1:
        raise FrontendError(f"its state counts the step in {[leaves[k].name for k in counters]}: one step index "
                            "is read")
    count = leaf(counters[0]) if counters else None
    fixed = {e.name for e, _ in settings.values()} | set(counters)
    schedules = {leaf(k): substituted(nexts[k], {count: count - 1}) for k, poly in zip(per_tensor, scalars.forms)
                 if counters and k not in counters and scalars.reads(poly) <= fixed}
    stepped = substituted(stepped, schedules)
    nexts = {k: substituted(e, schedules) for k, e in nexts.items()}
    first_memo: dict = {}
    if len(trace.first) != len(trace.outputs):
        raise FrontendError("its first step creates other state entries than its later steps keep")
    firsts = [from_term(out, {}, first_memo) for out in first_terms]
    # the first step's new parameter over its new per-entry state too, so the two directions compare unexpanded
    firsts[0] = from_term(first_terms[0], {id(out): new[k] for k, out in zip(state_ids, first_terms[1:])
                                           if out.labels and not isinstance(out, term.Input)})

    statistics = {e: leaf(next(fresh)) for e in sorted(_subterms(stepped) | _subterms(firsts[0]), key=id)
                  if e.op == "f" and e.name.startswith(REDUCED) and _leaves(e) == {p}}
    stepped, firsts[0] = substituted(stepped, statistics), substituted(firsts[0], statistics)

    def reading(coupled):
        swap = {g: effective - coupled * p} if coupled is not None else {g: effective}
        exprs = [substituted(e, swap) for e in (stepped, *nexts.values(), *firsts)]
        form = normal(exprs)
        split = form.affine(form.forms[0], p.name)
        first_split = form.affine(form.forms[1 + len(nexts)], p.name)
        rest = form.forms[1:1 + len(nexts)] + form.forms[2 + len(nexts):]
        if split is None or first_split is None or any(p.name in form.reads(poly) for poly in rest):
            return None
        if p.name in form.reads(split[0]) | form.reads(split[1]) | form.reads(first_split[1]):
            return None
        if coupled is not None and split[0] != ((Fraction(1), ()),):
            return None       # an L2 term leaves no factor on the parameter
        return form, split, first_split, exprs

    # plain SGD's coupled L2 is its decoupled decay too: read as the L2 term the gradient carries
    candidates = [e for name, (e, _) in settings.items() if e != lr] + [None]
    found = [(c, r) for c in candidates if (r := reading(c)) is not None]
    if not found:
        raise FrontendError("its step reads the parameter outside a decay factor on it, an L2 term g + c p added to "
                            "the gradient and a sum over the whole parameter (its norm): no transform's law")
    coupled, (form, (factor, update), (first_factor, first_update), exprs) = found[0]
    law = Law(effective, coupled, lr, form.expr(factor), lift(0), lift(0), None, {}, settings, shape=trace.shape,
              p=p, weights={own: e for e, own in statistics.items()})
    names = {k: leaves[k].name for k in state_ids}
    entry = {k: len(out.labels) > 0 for k, out in zip(trace.state(), trace.outputs[1:])}
    swap = {g: effective - coupled * p} if coupled is not None else {g: effective}
    for position, k in enumerate(state_ids):
        own = form.forms[1 + position]
        split = form.affine(own, k)
        decay, added = (form.expr(split[0]), form.expr(split[1])) if split else (None, None)
        law.states[names[k]] = State(names[k], leaf(k), new[k], substituted(nexts[k], swap),
                                     form.expr(form.forms[2 + len(nexts) + position]), entry[k], decay, added)
    if counters:
        (k,) = counters
        if not law.same(law.states[names[k]].first, 1):
            raise FrontendError("its step count does not start at 1")
        law.t, law.states_count = new[k], leaf(k)
    for k in per_tensor:
        state = law.states[names[k]]
        if leaf(k) in schedules and not law.same(state.first, substituted(state.next, {law.states_count: lift(0)})):
            raise FrontendError(f"its schedule {state.name} does not start as its recurrence from step count 0")
    for part, poly in (("direction", update), ("first", first_update)):
        over_lr = form.affine(poly, lr.name)
        if over_lr is None or over_lr[1]:
            raise FrontendError("its step is not lr times a map of the gradient history: lr enters "
                    f"{_show(form.expr(poly), {e.name: n for n, e in law.names.items()})} otherwise than as one factor")
        if part == "direction":
            # the coefficients' rational content: the literal factor the whole direction carries
            coefficients = [coefficient for coefficient, _ in over_lr[0]] or [Fraction(1)]
            law.scale = Fraction(math.gcd(*(c.numerator for c in coefficients)),
                                 math.lcm(*(c.denominator for c in coefficients)))
        setattr(law, part, -form.expr(over_lr[0]))
    # the first step is the step from the per-tensor state it creates and a zero per-entry state; both sides are
    # normalised from their programs as traced, which share their shape
    first_state = exprs[2 + len(nexts):]
    uncut = {k for k, out in zip(state_ids, first_terms[1:]) if isinstance(out, term.Input)}
    by = {new[k]: first for k, first in zip(state_ids, first_state) if not entry[k] or k in uncut} | {
        leaf(k): lift(0) for k in state_ids if entry[k]}
    if count is not None:
        by[count] = lift(0)
    general, first = substituted(exprs[0], by), exprs[1 + len(nexts)]
    if not law.same(general, first):
        names = {e.name: n for n, e in law.names.items()}
        shown = [_show(e, names) for e in (first, general)]
        raise FrontendError("its first step is not its later steps' law from the state the first step creates: "
                + " is not ".join(text if len(text) <= 300 else f"{text[:300]}..." for text in shown))
    return law
