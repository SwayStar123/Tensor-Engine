"""The tensors that cannot vary: one value at every entry (or one per sign of a shared source's same-place entry) at
every step, input and parameter value, read from the graph alone. Their total derivative in anything upstream is zero
in exact arithmetic, so a premise that reads a gradient or an input through one is refuted: its parameter's
coefficients are refused, the premise named (`premise_decisions`). Nothing here is in the verified core, so nothing
here removes a premise, cuts a backward or leaves a parameter unstepped; without the core nothing is read.

Three readings, each sound alone:
* exact affine lineage (`affine_lineage`): a fixed linear combination whose non-constant terms cancel (h + (1 - h));
* a product of exponentials of such combinations whose exponents cancel (exp(u) exp(-u));
* entry ranges of fixed entrywise maps (`entrywise_cones.scalar_cone_op`), each op's own term evaluated on intervals:
  an activation whose input stays on a flat piece (`Activation.flat`), a product with an identically zero factor. A
  range is kept per sign of one shared source, so factors with disjoint supports (relu(h) relu(-h)) multiply to zero.

A range is a bound, never a law: nothing here says a value is attained."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real

from . import affine_lineage, core, premise_decisions
from .activations import ACTIVATIONS
from .assumptions import (ACT_GRADIENT_INDEPENDENCE, ATTAINED_GATE_CHANGE, ATTAINED_GATE_GRADIENT, MONOMIAL_SMALL_BALL,
                          NONCANCELLING_CHANGE_TERMS, consumer_sum_noncancellation)
from .defn import term
from .defn.memo import table, term_for
from .entrywise_cones import scalar_cone_op
from .graph import Op, Tensor
from .uniform_value import DTYPES


@dataclass(frozen=True)
class Interval:
    """A closed entry interval; an end None is unbounded. ``empty``: no entry (a sign branch its source never takes)."""
    low: Fraction | None = None
    high: Fraction | None = None
    empty: bool = False

    @property
    def point(self) -> Fraction | None:
        return self.low if not self.empty and self.low is not None and self.low == self.high else None

    def meet(self, other: Interval) -> Interval:
        if self.empty or other.empty:
            return EMPTY
        low = other.low if self.low is None else self.low if other.low is None else max(self.low, other.low)
        high = other.high if self.high is None else self.high if other.high is None else min(self.high, other.high)
        return EMPTY if low is not None and high is not None and low > high else Interval(low, high)

    def join(self, other: Interval) -> Interval:
        if self.empty:
            return other
        if other.empty:
            return self
        return Interval(None if None in (self.low, other.low) else min(self.low, other.low),
                        None if None in (self.high, other.high) else max(self.high, other.high))


TOP, EMPTY, ZERO = Interval(), Interval(empty=True), Interval(Fraction(0), Fraction(0))
NONNEGATIVE, NONPOSITIVE = Interval(low=Fraction(0)), Interval(high=Fraction(0))


@dataclass(frozen=True)
class Range:
    """A tensor's entry ranges where the same-place entry of ``root`` is >= 0 and where it is <= 0 (``root`` None: one
    range, whatever anything else is)."""
    root: Tensor | None
    pos: Interval
    neg: Interval

    @property
    def hull(self) -> Interval:
        return self.pos.join(self.neg)


def _point(value) -> Interval:
    return Interval(Fraction(value), Fraction(value))


def _neg(a: Interval) -> Interval:
    return a if a.empty else Interval(None if a.high is None else -a.high, None if a.low is None else -a.low)


def _add(a: Interval, b: Interval) -> Interval:
    if a.empty or b.empty:
        return EMPTY
    return Interval(None if None in (a.low, b.low) else a.low + b.low,
                    None if None in (a.high, b.high) else a.high + b.high)


def _mul(a: Interval, b: Interval) -> Interval:
    if a.empty or b.empty:
        return EMPTY
    if ZERO in (a, b):      # a finite entry times zero
        return ZERO
    if None in (a.low, a.high, b.low, b.high):
        signs = [x for x in (a, b) if x.low is not None and x.low >= 0 or x.high is not None and x.high <= 0]
        if len(signs) < 2:
            return TOP
        positive = (a.low is not None and a.low >= 0) == (b.low is not None and b.low >= 0)
        return NONNEGATIVE if positive else NONPOSITIVE
    products = [x * y for x in (a.low, a.high) for y in (b.low, b.high)]
    return Interval(min(products), max(products))


def _activation(key: str, a: Interval) -> Interval:
    """phi over ``a``: its one value where ``a`` lies on a flat piece on which its executed derivative vanishes (an
    end ``a`` reaches included), else its declared sign."""
    phi = ACTIVATIONS[key]
    if a.empty:
        return EMPTY
    for low, high in phi.flat:
        inside = (a.low is not None and a.low >= low) if low != float("-inf") else True
        inside = inside and ((a.high is not None and a.high <= high) if high != float("inf") else True)
        ends = [end for end in (a.low, a.high) if end is not None and end in (low, high)]
        if inside and all(phi.derivative_vanishes(float(end), dtype) for end in ends for dtype in DTYPES):
            return _point(phi.flat_value(float(a.high if a.high is not None else a.low if a.low is not None
                                               else low if low != float("-inf") else high)))
    return NONNEGATIVE if phi.nonnegative else TOP


def _evaluate(out: term.Term, inputs: list[Interval]) -> Interval:
    """``out`` over the inputs' intervals: the instructions read exactly (sums, products, negation, an activation's
    flat pieces); any other is unbounded."""
    values: dict[int, Interval] = {}
    for node in term.walk(out):
        if isinstance(node, term.Input):
            value = inputs[node.index]
        elif isinstance(node, term.Const):
            value = _point(node.value)
        else:
            args = [values[id(a)] for a in node.args]
            if node.fn in ("add", "sub") and len(args) == 2:
                value = _add(args[0], _neg(args[1]) if node.fn == "sub" else args[1])
            elif node.fn == "mul" and len(args) == 2:
                value = _mul(*args)
            elif node.fn in ("neg", "identity") and len(args) == 1:
                value = _neg(args[0]) if node.fn == "neg" else args[0]
            elif node.fn.partition("@")[0] in ACTIVATIONS and len(args) == 1:
                value = _activation(node.fn, args[0])
            else:
                value = EMPTY if any(a.empty for a in args) else TOP
        values[id(node)] = value
    return values[id(out)]


def _entrywise(op: Op):
    """``op`` as a map of its inputs' same-place entry intervals to its output's, where it is a fixed entrywise
    function: a fixed multiple (`Primitive.scalar_multiplier`), or a term of the instructions `_evaluate` reads over
    dense inputs at the output's labels and finite literals. None: not read."""
    from .exponents import ONE
    if not scalar_cone_op(op):
        return None
    of = _primitive
    if multiplier := of(op).scalar_multiplier(op):
        slot, coefficient, power = multiplier
        if power != ONE:
            return None
        return lambda inputs: _mul(inputs[slot], _point(coefficient))
    definition = term_for(of(op), op)
    if definition is None or not isinstance(definition.out, term.Co):
        return None
    for node in term.walk(definition.out):
        if isinstance(node, term.Input):
            if node.one_hot or node.labels != definition.out.labels:
                return None
        elif isinstance(node, term.Const):
            if node.table is not None or isinstance(node.value, bool) or not isinstance(node.value, Real) \
                    or not math.isfinite(node.value):
                return None
        elif not isinstance(node, term.Co) or node.attr is not None:
            return None
    return lambda inputs: _evaluate(definition.out, inputs)


def _declared(t: Tensor) -> Interval:
    """``t``'s producer's own declared bounds (`Primitive.value_bounds`), where finite."""
    bounds = None if t.producer is None else _primitive(t.producer).value_bounds(t.producer)
    if not bounds or not all(map(math.isfinite, bounds)):
        return TOP
    return Interval(Fraction(bounds[0]), Fraction(bounds[1]))


def _rooted(t: Tensor, r: Range, root: Tensor) -> Range:
    """``r`` (``t``'s) read per sign of ``root``: its own, ``t`` itself split at zero, or its hull on both."""
    if r.root is root:
        return r
    if t is root:
        return Range(root, r.hull.meet(NONNEGATIVE), r.hull.meet(NONPOSITIVE))
    return Range(root, r.hull, r.hull)


def _region(t: Tensor, known) -> list[tuple[Op, object]]:
    """The ops ``t``'s entry range reads, inputs first, with each one's interval map: its producer and, through fixed
    entrywise maps only, theirs; short of those in ``known``."""
    order, seen, stack = [], set(), [(t.producer, None)]
    while stack:
        op, read = stack.pop()
        if read is not None:
            order.append((op, read[0]))
        elif op is not None and op not in seen and op not in known:
            seen.add(op)
            read = _entrywise(op)
            stack.append((op, (read,)))
            if read is not None:
                stack.extend((x.producer, None) for x in op.inputs)
    return order


def value_range(t: Tensor) -> Range:
    """``t``'s entry range at every step, each op read once, inputs first."""
    memo = table("constancy ranges")

    def of_tensor(x: Tensor) -> Range:
        return memo[x.producer] if x.producer is not None else Range(None, TOP, TOP)
    for op, read in _region(t, memo):
        own = _declared(op.output)
        if read is None:
            memo[op] = Range(None, own, own)
            continue
        ranges = [of_tensor(x) for x in op.inputs]
        roots = {r.root or x for x, r in zip(op.inputs, ranges) if r.hull.point is None}
        root = next(iter(roots)) if len(roots) == 1 else None
        if root is not None:
            ranges = [_rooted(x, r, root) for x, r in zip(op.inputs, ranges)]
            pos, neg = read([r.pos for r in ranges]), read([r.neg for r in ranges])
        else:
            pos = neg = read([r.hull for r in ranges])
        memo[op] = Range(root, pos.meet(own), neg.meet(own))
    return of_tensor(t)


def _fixed_lineage() -> affine_lineage._Lineage:
    """One exact fixed-lineage reader per reading, so shared upstream ops are read once."""
    return table("constancy lineage reader").setdefault("reader", affine_lineage._Lineage(lambda u: False, None, fixed=True))


def _lineage_constant(t: Tensor) -> bool:
    """Whether ``t`` is a fixed linear combination whose non-constant terms cancel exactly, leaving constants. One
    whose every term cancels is zero, which `provenance.NONCANCELLING`'s decider refutes: not read here."""
    if t.producer is None or not core.available():
        return False
    memo = table("constancy lineage")
    if t not in memo:
        terms = _fixed_lineage().read(t)
        memo[t] = bool(terms) and all(key.source is None for key in terms)
    return memo[t]


def _exponent(t: Tensor) -> dict | None:
    """The exact affine lineage L with ``t`` = exp(L) entrywise: an exponential of a fixed linear combination, or a
    product of such (exp(a) exp(b) = exp(a + b)); None: not read so."""
    memo = table("constancy exponents")
    if t not in memo:
        memo[t] = None
        read = None if t.producer is None or _entrywise(t.producer) is None else term_for(_primitive(t.producer),
                                                                                         t.producer)
        out = None if read is None else read.out
        if isinstance(out, term.Co) and all(isinstance(a, term.Input) for a in out.args):
            inputs = [t.producer.inputs[a.index] for a in out.args]
            if out.fn == "exp" and len(inputs) == 1:
                memo[t] = dict(_fixed_lineage().read(inputs[0]))
            elif out.fn == "mul" and len(inputs) == 2 and None not in (parts := [_exponent(x) for x in inputs]):
                total = {key: parts[0].get(key, 0) + parts[1].get(key, 0) for key in {*parts[0], *parts[1]}}
                memo[t] = {key: c for key, c in total.items() if c}
    return memo[t]


def _primitive(op: Op):
    from .primitives import of
    return of(op)


def _points(t: Tensor) -> tuple[Fraction, ...] | None:
    """The values ``t``'s entry range pins it to, one per sign of its shared source; None: it may vary."""
    if not core.available() or t.producer is None or _entrywise(t.producer) is None:
        return None
    r = value_range(t)
    values = tuple(dict.fromkeys(i.point for i in (r.pos, r.neg) if not i.empty))
    return None if not values or None in values else values


def constant(t: Tensor) -> bool:
    """Whether ``t`` cannot vary with the data or the parameters, at each size."""
    if _lineage_constant(t) or _points(t) is not None:
        return True
    return core.available() and (exponent := _exponent(t)) is not None and not any(k.source is not None
                                                                                    for k in exponent)


def cut_parameters(graph) -> dict[str, tuple[str, ...]]:
    """Per parameter above the loss that no path from it reaches without passing a tensor that cannot vary: those
    tensors."""
    def above(roots, stop) -> tuple[set[str], list[Tensor]]:
        params, stopped, seen, pending = set(), [], set(), list(roots)
        while pending:
            t = pending.pop()
            if id(t) in seen:
                continue
            seen.add(id(t))
            if stop(t):
                stopped.append(t)
            elif t.producer is not None:
                if t.producer.param is not None:
                    params.add(t.producer.param.name)
                pending += t.producer.inputs
        return params, stopped
    live, cuts = above(graph.loss_inputs, constant)
    found: dict[str, list[str]] = {}
    for t in cuts:
        for name in above(t.producer.inputs, lambda x: False)[0] - live:
            found.setdefault(name, []).append(t.name)
    return {name: tuple(sorted(tensors)) for name, tensors in found.items()}


@premise_decisions.decides(consumer_sum_noncancellation(()))
@premise_decisions.decides(ACT_GRADIENT_INDEPENDENCE)
@premise_decisions.decides(NONCANCELLING_CHANGE_TERMS)
@premise_decisions.decides(MONOMIAL_SMALL_BALL)
def _gradient_through_a_constant(d, statement) -> list[premise_decisions.Ruling]:
    """Each premise reads the parameter's gradient at a nonzero scale: refuted where every path from it to the loss
    passes a tensor that cannot vary (its gradient is zero in exact arithmetic)."""
    return [premise_decisions.Ruling(name, f"its gradient is identically zero: every path from it to the loss passes "
                                           f"{', '.join(cuts)}, which cannot vary", parameter=True)
            for name, cuts in cut_parameters(d.graph).items() if statement in d.param_stated.get(name, ())]


# the premises whose statement places the op's input in [-b, b] (a gate's mean square at most 1; its change read on
# entries in [-2, 2])
INPUT_RANGE = {ATTAINED_GATE_GRADIENT.name: 1, ATTAINED_GATE_CHANGE.name: 2}


@premise_decisions.decides(ATTAINED_GATE_GRADIENT)
@premise_decisions.decides(ATTAINED_GATE_CHANGE)
def _input_outside_its_range(d, statement) -> list[premise_decisions.Ruling]:
    """Refuted at each op whose rows rest on it (`positivity.READINGS`) and whose input's entry range (`value_range`)
    never enters the premised one."""
    from .claims.attainment import READINGS, role_prefix     # cycle: the claims read the primitives
    bound, found = INPUT_RANGE[statement.name], []
    kinds = [key for key, premises in READINGS.items() if statement in premises]
    for op in d.graph.ops:
        if not core.available() or not any(op.kind == key[0] and key[4].startswith(role_prefix(op)) for key in kinds):
            continue
        hull = value_range(op.inputs[0]).hull
        if hull.empty or hull.high is not None and hull.high < -bound or hull.low is not None and hull.low > bound:
            found.append(premise_decisions.Ruling(
                op.output.name, f"its input {op.inputs[0].name} never enters [-{bound}, {bound}]"))
    return found
