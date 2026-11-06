"""Amplitude grades: how an optimizer's states, step and damped quantities scale with the gradient and the weight.

Rescale the gradient stream g -> c g (every state initialised consistently, as zero-initialised states are; each
damping scaled by c to its quantity's grade) or the weight W -> c W: a quantity of `Grade` (a, b, w) then scales by
c^(a + b) or c^w. Products add grades, quotients subtract, powers multiply (pro answer p15 §3.1, unverified; these
three rules are the whole proof, by substitution and induction over steps). A transform records its step and the
quantities its damping is added to as `Expression`s over its `State`s (`calculus.Transform.output`, ``damping``);
`sde.schedule` reads them split by moment, tests/test_grades.py checks each against the executed step. Guards against
division by zero at roundoff (``clamp_min(tiny)``) are not recorded.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction


class GradeError(ValueError):
    """An expression with no one grade (its terms scale differently)."""


@dataclass(frozen=True)
class Grade:
    """Exponents of c: ``first`` and ``second`` under g -> c g, counted on the first moment's scale (a linear filter of
    g) and on the root second moment's (a filter of g^2: v has second = 2); ``weight`` under W -> c W (read only by
    tests/test_grades.py: the engine's weight-relative rules are `calculus.Transform.weight_relative`'s)."""
    first: Fraction = Fraction(0)
    second: Fraction = Fraction(0)
    weight: Fraction = Fraction(0)

    def __post_init__(self):
        for name in ("first", "second", "weight"):
            object.__setattr__(self, name, Fraction(getattr(self, name)))

    def __add__(self, other: Grade) -> Grade:
        return Grade(self.first + other.first, self.second + other.second, self.weight + other.weight)

    def __mul__(self, power) -> Grade:
        return Grade(self.first * power, self.second * power, self.weight * power)

    @property
    def gradient(self) -> Fraction:
        """The exponent under g -> c g."""
        return self.first + self.second

    def __str__(self):
        return f"({self.first}, {self.second}" + (f", weight {self.weight})" if self.weight else ")")


class Expression:
    """A quantity over states. Its ``grades`` are those it scales with in some regime of its arguments' sizes: each sum,
    branch or polynomial picks one dominating term, the same pick wherever that node recurs (x / |x| has grade 0 in
    every regime). Mixed terms of a sum's powers never dominate. `without` matches nodes by identity: equal states
    of two parts (a graft's) stay distinct."""

    def __mul__(self, other: Expression) -> Expression:
        return Product(((self, Fraction(1)), (other, Fraction(1))))

    def __truediv__(self, other: Expression) -> Expression:
        return Product(((self, Fraction(1)), (other, Fraction(-1))))

    def __pow__(self, power) -> Expression:
        return Product(((self, Fraction(power)),))

    def _choices(self) -> dict[int, tuple[Expression, int]]:
        """The nodes picking a term, by identity, with their number of terms."""
        raise NotImplementedError

    def _grade(self, regime: dict[int, int]) -> Grade:
        raise NotImplementedError

    def without(self, damped: tuple[Expression, ...]) -> Expression:
        """This with the ``damped`` nodes replaced by constants: where a damping dominates the quantities it is added
        to. Itself where none occurs."""
        raise NotImplementedError

    @property
    def grades(self) -> frozenset[Grade]:
        nodes = list(self._choices().values())
        return frozenset(self._grade({id(node): pick for (node, _), pick in zip(nodes, picks)})
                         for picks in itertools.product(*(range(count) for _, count in nodes)))

    @property
    def homogeneous(self) -> bool:
        return len(self.grades) == 1

    @property
    def grade(self) -> Grade:
        if not self.homogeneous:
            raise GradeError(f"not homogeneous: {self.spread}")
        return next(iter(self.grades))

    @property
    def spread(self) -> str:
        """Its grade, or the range of its grades."""
        ordered = sorted(self.grades, key=lambda g: (g.gradient, g.first, g.weight))
        return str(ordered[0]) if len(ordered) == 1 else f"grades {ordered[0]} to {ordered[-1]}"


@dataclass(frozen=True)
class State(Expression):
    """A state variable of an optimizer."""
    name: str
    of: Grade

    def _choices(self):
        return {}

    def _grade(self, regime):
        return self.of

    def without(self, damped):
        return CONSTANT if _among(self, damped) else self


@dataclass(frozen=True)
class Norm(Expression):
    """A size of ``of`` (a norm, an RMS, |x| entrywise, the root of a running mean of its square): its grade."""
    of: Expression
    name: str

    def _choices(self):
        return self.of._choices()

    def _grade(self, regime):
        return self.of._grade(regime)

    def without(self, damped):
        if _among(self, damped):
            return CONSTANT
        inner = self.of.without(damped)
        return self if inner is self.of else Norm(inner, self.name)


@dataclass(frozen=True)
class Product(Expression):
    """A product of powers."""
    factors: tuple[tuple[Expression, Fraction], ...]

    def _choices(self):
        return {k: v for factor, _ in self.factors for k, v in factor._choices().items()}

    def _grade(self, regime):
        out = Grade()
        for factor, power in self.factors:
            out = out + factor._grade(regime) * power
        return out

    def without(self, damped):
        if _among(self, damped):
            return CONSTANT
        factors = tuple((factor.without(damped), power) for factor, power in self.factors)
        return self if all(new is old for (new, _), (old, _) in zip(factors, self.factors)) else Product(factors)


@dataclass(frozen=True)
class Either(Expression):
    """A sum of terms, or a selection between branches."""
    branches: tuple[Expression, ...]

    def _choices(self):
        out = {id(self): (self, len(self.branches))}
        for branch in self.branches:
            out.update(branch._choices())
        return out

    def _grade(self, regime):
        return self.branches[regime[id(self)]]._grade(regime)

    def without(self, damped):
        if _among(self, damped):
            return CONSTANT
        branches = tuple(branch.without(damped) for branch in self.branches)
        return self if all(new is old for new, old in zip(branches, self.branches)) else Either(branches)


@dataclass(frozen=True)
class Polynomial(Expression):
    """``steps`` iterations of x -> sum of terms of x's ``degrees`` (those with a nonzero coefficient): x^d for d a
    product of ``steps`` degrees. Newton-Schulz: a fixed odd matrix polynomial."""
    seed: Expression
    degrees: tuple[int, ...]
    steps: int

    @property
    def _powers(self) -> tuple[int, ...]:
        powers = {1}
        for _ in range(self.steps):
            powers = {p * d for p in powers for d in self.degrees}
        return tuple(sorted(powers))

    def _choices(self):
        return {id(self): (self, len(self._powers)), **self.seed._choices()}

    def _grade(self, regime):
        return self.seed._grade(regime) * self._powers[regime[id(self)]]

    def without(self, damped):
        """A damping dominating a size its seed is normalised by makes the seed small: the lowest power dominates."""
        if _among(self, damped):
            return CONSTANT
        seed = self.seed.without(damped)
        return self if seed is self.seed else seed ** self._powers[0]


CONSTANT = Product(())    # grade 0: a constant


def _among(node: Expression, damped: tuple[Expression, ...]) -> bool:
    return any(node is other for other in damped)
