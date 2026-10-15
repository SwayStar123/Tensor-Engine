"""The rule language: a primitive's exponent rules written once, as data, run in Python (`semantics`) and emitted to
Lean (`lean`, `python -m tensor_engine.rulelang --write` generates `formal/TensorEngine/Rules/Gen.lean`).

A rule is an expression whose value is a list of exponents, the terms whose max is the scale (tropical arithmetic:
`Sum` adds every combination of its operands' terms, `Cat` concatenates). An absent quantity (no change in this channel,
no random part) is the empty list, so `rules._sum`'s and `_keep`'s None handling is the algebra itself. Effects
(`Require`, `Emit`) run in evaluation order, as the rules' `ctx` calls did. A negative coefficient or subtraction needs
a single term (a max does not commute with negation): the evaluator checks it. What a rule reads from its op, parameter,
context and assumptions is a fixed vocabulary (`vocabulary`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

class Expr:
    """A rule expression; its value is a list of exponent terms."""


class Cond:
    """A condition of an `If`."""


# ----- expressions -------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Input(Expr):
    index: int                  # the scale of input `index`


@dataclass(frozen=True, eq=False)
class Change(Expr):
    index: int                  # the change of input `index` in this channel (absent: none)


@dataclass(frozen=True, eq=False)
class Var(Expr):
    name: str                   # a quantity of the op, its parameter, context or assumptions (`VARS`)


@dataclass(frozen=True, eq=False)
class Attr(Expr):
    name: str                   # a monomial attribute of the op (`ATTRS`; absent if not set)


@dataclass(frozen=True, eq=False)
class Unit(Expr):
    """The exponent 0 (scale 1)."""


@dataclass(frozen=True, eq=False)
class Sum(Expr):
    parts: tuple[Expr, ...]     # every combination of one term per part, added left to right (first part outermost)

    def __init__(self, *parts: Expr):
        object.__setattr__(self, "parts", parts)


@dataclass(frozen=True, eq=False)
class Sub(Expr):
    a: Expr
    b: Expr                     # one term


@dataclass(frozen=True, eq=False)
class Scale(Expr):
    claim: str                  # e's terms times a claim's named constant (`Claim.value`)
    constant: str
    e: Expr


@dataclass(frozen=True, eq=False)
class Cat(Expr):
    parts: tuple[Expr, ...]     # the terms of every part, in order (a max of maxes)

    def __init__(self, *parts: Expr):
        object.__setattr__(self, "parts", parts)


@dataclass(frozen=True, eq=False)
class MaxOf(Expr):
    e: Expr                     # the componentwise max of the terms, one term (none if there are none)


@dataclass(frozen=True, eq=False)
class Minimum(Expr):
    a: Expr
    b: Expr                     # one term each; exact minimum through the rule context


@dataclass(frozen=True, eq=False)
class Else(Expr):
    a: Expr
    b: Expr                     # a's terms, or b's if a has none (a default)


@dataclass(frozen=True, eq=False)
class Claim(Expr):
    """A claim's exponent reading: for every combination of its arguments' terms (first argument outermost), its terms.
    ``present``: arguments without terms are left out, with the claim's terms that read them (`rules._present`);
    otherwise a term reading one fails."""
    name: str
    args: tuple[tuple[str, Expr], ...]
    present: bool = False


def claim(name: str, **args: Expr) -> Claim:
    return Claim(name, tuple(args.items()))


def present(name: str, **args: Expr) -> Claim:
    return Claim(name, tuple(args.items()), present=True)


@dataclass(frozen=True, eq=False)
class Term(Expr):
    e: Expr
    index: int
    count: int | None = None    # the number of terms e must have (None: at least index + 1)


@dataclass(frozen=True, eq=False)
class If(Expr):
    cond: Cond
    then: Expr
    orelse: Expr


@dataclass(frozen=True, eq=False)
class Case(Expr):
    s: Any                      # a `Str`
    cases: tuple[tuple[tuple[str, ...], Expr], ...]   # the first case listing the string's value (none: fail)

    def arms(self) -> list[str]:
        return ["|".join(values) for values, _ in self.cases]


@dataclass(frozen=True, eq=False)
class Need(Expr):
    e: Expr                     # e's terms, which must not be absent
    what: str


@dataclass(frozen=True, eq=False)
class Let(Expr):
    name: str
    value: Expr
    body: Expr


@dataclass(frozen=True, eq=False)
class Ref(Expr):
    name: str


@dataclass(frozen=True, eq=False)
class Require(Expr):
    """``ctx.require_le(term, ONE, why)`` for every term of e (no terms of its own); ``why`` may name {kind}, {name}."""
    e: Expr
    why: str


@dataclass(frozen=True, eq=False)
class Emit(Expr):
    channel: str                # every term of e goes to this channel (no terms of its own)
    e: Expr


@dataclass(frozen=True, eq=False)
class Do(Expr):
    effect: Expr                # evaluated for its effects, then the value of `then`
    then: Expr


@dataclass(frozen=True, eq=False)
class UpdateGains(Expr):        # rules.update_gains
    fan_in: Expr
    fan_out: Expr
    how: Any                    # a `Str`
    positions: Expr
    rank: Expr                  # absent: no cap


@dataclass(frozen=True, eq=False)
class SumGains(Expr):           # rules.sum_gains
    size: Expr
    how: Any


@dataclass(frozen=True, eq=False)
class PropagationGain(Expr):    # rules.propagation_gain
    fan_in: Expr
    fan_out: Expr
    share: Expr                 # absent: no part built through the transpose


NOTHING = Cat()
ONE_ = Unit()
X, DX, G, K = Input(0), Change(0), Var("grad"), Var("factor")       # the input, its change, the gradient, the factor
COPIES = Sub(Var("output_size"), Var("param_fan_out"))               # the dims a vector parameter is shared across
SIGMA = Need(Var("sigma"), "sigma")                                  # a parameter random part that must be present


# ----- strings and conditions --------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Str:
    name: str                   # a string quantity (`STRS`)


@dataclass(frozen=True, eq=False)
class Absent(Cond):
    e: Expr


@dataclass(frozen=True, eq=False)
class Flag(Cond):
    name: str                   # `FLAGS`


@dataclass(frozen=True, eq=False)
class StrIn(Cond):
    s: Any                      # a `Str` or a literal
    values: tuple[str, ...]


def str_eq(s, value: str) -> StrIn:
    return StrIn(s, (value,))


@dataclass(frozen=True, eq=False)
class Le(Cond):
    a: Expr                     # one term each, compared on every axis (`Mono.le`)
    b: Expr


@dataclass(frozen=True, eq=False)
class IsMono(Cond):
    e: Expr                     # one term, an evaluated exponent (not the solver's symbolic one)


@dataclass(frozen=True, eq=False)
class IsOne(Cond):
    e: Expr                     # one term, equal to ONE


@dataclass(frozen=True, eq=False)
class Not(Cond):
    c: Cond


@dataclass(frozen=True, eq=False)
class And(Cond):
    a: Cond
    b: Cond


@dataclass(frozen=True, eq=False)
class Or(Cond):
    a: Cond
    b: Cond


def present_(e: Expr) -> Cond:
    return Not(Absent(e))


def pick(e: Expr, also: Cond | None = None) -> If:
    """Of a sum's coherent (training) and independent (CLT) terms, the one the gradient scale picks (`rules._pick`);
    ``also``: a further condition for the coherent one (a sum over copies: `copy_common`)."""
    training = str_eq(Str("gradient_scale"), "training")
    return If(training if also is None else And(also, training), Term(e, 0), Term(e, 1))


# ----- rule sets ---------------------------------------------------------------------------------------------------

DIRECTIONS = ("forward", "delta", "backward", "param_activation")


@dataclass(frozen=True, eq=False)
class RuleSet:
    """A primitive's four rules. ``backward``: one expression per input, each read as the max of its terms (None if
    it has none); ``param_activation``: one term (None: the op has no parameter)."""
    name: str                   # its Lean name (`Rules/Gen.lean`)
    forward: Expr
    delta: Expr
    backward: tuple[Expr, ...]
    param_activation: Expr | None = None

    def roots(self) -> list[tuple[str, tuple]]:
        return [("forward", (self.forward,)), ("delta", (self.delta,)), ("backward", self.backward),
                ("param_activation", () if self.param_activation is None else (self.param_activation,))]

    def claims(self, direction: str | None = None) -> tuple[str, ...]:
        """The names of the claims its rules (or the one rule ``direction``) read."""
        nodes = [n for d, roots in self.roots() if direction in (None, d) for r in roots for n in walk(r)]
        return tuple(sorted({n.name for n in nodes if isinstance(n, Claim)}
                            | {n.claim for n in nodes if isinstance(n, Scale)}))


def identity(name: str) -> RuleSet:
    """The rules of an op whose output is its input at the exponent level: forward, change and gradient pass."""
    return RuleSet(name, forward=X, delta=DX, backward=(G,))


def walk(node):
    """The node and everything under it (expressions, conditions, strings), in pre-order."""
    yield node
    for value in vars(node).values():
        for child in (value if isinstance(value, tuple) else (value,)):
            if isinstance(child, tuple):        # a claim's (name, argument) or a case's (values, expression)
                child = child[1]
            if isinstance(child, (Expr, Cond, Str)):
                yield from walk(child)
