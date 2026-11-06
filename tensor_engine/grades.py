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

from dataclasses import dataclass
from fractions import Fraction


class GradeError(ValueError):
    """An expression with no one grade (its terms scale differently)."""


@dataclass(frozen=True)
class Grade:
    """Exponents of c: ``first`` and ``second`` under g -> c g, counted on the first moment's scale (a linear filter of
    g) and on the root second moment's (a filter of g^2: v has second = 2); ``weight`` under W -> c W."""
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
        return f"(first {self.first}, second {self.second}, weight {self.weight})"


class Expression:
    """A quantity over states. ``grades``: those it scales with in some regime of its arguments' sizes (one term of
    each sum or branch dominating); homogeneous: one."""

    def __mul__(self, other: Expression) -> Expression:
        return Product(((self, Fraction(1)), (other, Fraction(1))))

    def __truediv__(self, other: Expression) -> Expression:
        return Product(((self, Fraction(1)), (other, Fraction(-1))))

    def __pow__(self, power) -> Expression:
        return Product(((self, Fraction(power)),))

    @property
    def grades(self) -> frozenset[Grade]:
        raise NotImplementedError

    @property
    def states(self) -> frozenset[State]:
        raise NotImplementedError

    def without(self, states: frozenset[State]) -> Expression:
        """This with ``states`` replaced by constants: where a damping dominates the quantities it is added to."""
        raise NotImplementedError

    @property
    def homogeneous(self) -> bool:
        return len(self.grades) == 1

    @property
    def grade(self) -> Grade:
        if not self.homogeneous:
            raise GradeError(f"{self} is not homogeneous: grades {', '.join(sorted(map(str, self.grades)))}")
        return next(iter(self.grades))


@dataclass(frozen=True)
class State(Expression):
    """A state variable of an optimizer, or a quantity read off states (a norm has its argument's grade)."""
    name: str
    of: Grade

    @property
    def grades(self):
        return frozenset({self.of})

    @property
    def states(self):
        return frozenset({self})

    def without(self, states):
        return CONSTANT if self in states else self

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Product(Expression):
    """A product of powers."""
    factors: tuple[tuple[Expression, Fraction], ...]

    @property
    def grades(self):
        out = frozenset({Grade()})
        for factor, power in self.factors:
            out = frozenset(g + h * power for g in out for h in factor.grades)
        return out

    @property
    def states(self):
        return frozenset().union(*(factor.states for factor, _ in self.factors))

    def without(self, states):
        return Product(tuple((factor.without(states), power) for factor, power in self.factors))

    def __str__(self):
        return " ".join(f"({factor})^{power}" for factor, power in self.factors) or "1"


@dataclass(frozen=True)
class Either(Expression):
    """A sum of terms, or a selection between branches (a clip)."""
    branches: tuple[Expression, ...]

    @property
    def grades(self):
        return frozenset().union(*(branch.grades for branch in self.branches))

    @property
    def states(self):
        return frozenset().union(*(branch.states for branch in self.branches))

    def without(self, states):
        return Either(tuple(branch.without(states) for branch in self.branches))

    def __str__(self):
        return " | ".join(map(str, self.branches))


@dataclass(frozen=True)
class Polynomial(Expression):
    """``steps`` iterations of x -> sum of terms of x's ``degrees`` (Newton-Schulz: a fixed odd matrix polynomial)."""
    seed: Expression
    degrees: tuple[int, ...]
    steps: int

    @property
    def grades(self):
        out = self.seed.grades
        for _ in range(self.steps):
            out = frozenset(g * degree for g in out for degree in self.degrees)
        return out

    @property
    def states(self):
        return self.seed.states

    def without(self, states):
        return Polynomial(self.seed.without(states), self.degrees, self.steps)

    def __str__(self):
        return f"p^{self.steps}({self.seed}), p of degrees {self.degrees}"


CONSTANT = Product(())    # grade 0: a constant


def norm(x: Expression, name: str) -> State:
    """A norm of ``x`` (or any 1-homogeneous size of it: RMS, |x| entrywise), x's grade."""
    return State(name, x.grade)
