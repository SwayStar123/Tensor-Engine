"""Amplitude grades: how an optimizer's states, step and damped quantities scale with the gradient and the weight.

Rescale the gradient stream g -> c g (every state initialised consistently, as zero-initialised states are; each
damping scaled by c to its quantity's grade) or the weight W -> c W: a quantity of `Grade` (a, b, w) then scales by
c^(a + b) or c^w. Products add grades, quotients subtract, powers multiply (pro answer p15 §3.1, unverified; these
three rules are the whole proof, by substitution and induction over steps). A transform records its step and the
quantities its damping is added to as `Expression`s over its `State`s (`calculus.Transform.output`, ``damping``);
`sde.schedule` reads them split by moment, tests/test_grades.py checks each against the executed step. Guards against
division by zero at roundoff (``clamp_min(tiny)``) are not recorded. A step's `Homogeneity` and `RowScaling` are read
off its records where its transform declares the step exactly covariant (`calculus.Transform.covariant`). Each damped
quantity is declared with where it and its eps are formed (`Formed`, `calculus.Transform.damped_quantities`).
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


class Formed(Enum):
    """The dtype an executed quantity is formed in, from its optimizer state's: the state's own, or at least float32
    (narrower states promoted; `working_precision.working_dtype` maps it). It declares where each damped quantity and
    its eps are formed (`calculus.Transform.damped_quantities`) and the working precision of undamped normalisations
    (`calculus.scaled_l2`, `Grafted`, `Relative`, `Balanced`, `max_norm.rescaled`)."""
    STATE = "the state's dtype"
    FLOAT32 = "at least float32"


class GradeError(ValueError):
    """An expression with no one grade (its terms scale differently)."""


@dataclass(frozen=True)
class Grade:
    """Exponents of c: ``first`` and ``second`` under g -> c g, counted on the first moment's scale (a linear filter of
    g) and on the root second moment's (a filter of g^2: v has second = 2); ``weight`` under W -> c W, so a step sized
    by the weight (`relative.Relative`, a normalized sphere step) is not read as a constant one (tests/test_grades.py
    checks it on the executed step; the engine's lr reads `calculus.Transform.weight_relative`)."""
    first: Fraction = Fraction(0)
    second: Fraction = Fraction(0)
    weight: Fraction = Fraction(0)    # the engine reads none; it records a weight-relative step's |W| (p15's |theta| u)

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
    """A quantity over states. Its ``grades`` are those it scales with in some regime of its arguments' sizes: each
    polynomial picks one dominating power, the same pick wherever that node recurs, so x / |x| is grade 0 in every
    regime. `without` matches nodes by identity: equal states of two parts (a graft's) stay distinct."""

    def __mul__(self, other: Expression) -> Expression:
        return Product(((self, Fraction(1)), (other, Fraction(1))))

    def __truediv__(self, other: Expression) -> Expression:
        return Product(((self, Fraction(1)), (other, Fraction(-1))))

    def __pow__(self, power) -> Expression:
        return Product(((self, Fraction(power)),))

    def _nodes(self):
        """Itself and every node below it."""
        yield self

    def _grade(self, regime: dict[int, int]) -> Grade:
        raise NotImplementedError

    def _without(self, damped: tuple[Expression, ...], by: Expression) -> Expression:
        raise NotImplementedError

    def without(self, damped: tuple[Expression, ...], by: Expression | None = None) -> Expression:
        """This with the ``damped`` nodes replaced by ``by`` (a constant if None): where a damping dominates the
        quantities it is added to. Each must be a node of this very expression (records read off one transform
        object)."""
        nodes = tuple(self._nodes())
        missing = [node for node in damped if not _among(node, nodes)]
        if missing:
            raise GradeError(f"damped {', '.join(map(str, missing))} not a node of the step {self}")
        return self._without(damped, CONSTANT if by is None else by)

    def powers_of(self, node: Expression) -> frozenset[Fraction]:
        """Its powers of ``node`` (a node of it) with every other state held fixed, one per regime: 0 where the step
        does not read the node's size (x / |x| of a damped x)."""
        if not _among(node, tuple(self._nodes())):
            raise GradeError(f"{node} not a node of {self}")
        return frozenset(grade.first for grade in self._marked(node, {}).grades)

    def _marked(self, node: Expression, memo: dict) -> Expression:
        """This with ``node`` a unit first-grade state and every other state constant; a recurring node stays one
        object (``memo``), so a polynomial's regime is picked once."""
        if self is node:
            return MARK
        if id(self) not in memo:
            memo[id(self)] = self._rebuilt(lambda child: child._marked(node, memo))
        return memo[id(self)]

    def _rebuilt(self, rebuild) -> Expression:
        """This over its children mapped by ``rebuild`` (a state: a constant)."""
        raise NotImplementedError

    @functools.cached_property
    def grades(self) -> frozenset[Grade]:
        polynomials = list({id(node): node for node in self._nodes() if isinstance(node, Polynomial)}.values())
        return frozenset(self._grade({id(node): pick for node, pick in zip(polynomials, picks)})
                         for picks in itertools.product(*(range(len(node.powers)) for node in polynomials)))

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
    """A state variable of an optimizer. ``own_row``: each entry's history reads only its own row's gradients (unset:
    it may read every row, `row_scaling`)."""
    name: str
    of: Grade
    own_row: bool = False

    def _grade(self, regime):
        return self.of

    def _without(self, damped, by):
        return by if _among(self, damped) else self

    def _rebuilt(self, rebuild):
        return CONSTANT

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Norm(Expression):
    """A size of ``of`` (a norm, an RMS, |x| entrywise, the root of a running mean of its square): its grade.
    ``whole``: a size over the whole tensor that sets the step's size, so each entry's step reads every entry
    (`rescaled`); not one over an entry or a row, nor one whose quotient the step does not read (Newton-Schulz's
    ||M||_F). ``own_row``: each entry's size reads only its own row of ``of`` (unset: it may read every row)."""
    of: Expression
    name: str
    whole: bool = False
    own_row: bool = False

    def _nodes(self):
        yield self
        yield from self.of._nodes()

    def _grade(self, regime):
        return self.of._grade(regime)

    def _without(self, damped, by):
        if _among(self, damped):
            return by
        inner = self.of._without(damped, by)
        return self if inner is self.of else Norm(inner, self.name, self.whole, self.own_row)

    def _rebuilt(self, rebuild):
        return Norm(rebuild(self.of), self.name, self.whole, self.own_row)

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Product(Expression):
    """A product of powers."""
    factors: tuple[tuple[Expression, Fraction], ...]

    def _nodes(self):
        yield self
        for factor, _ in self.factors:
            yield from factor._nodes()

    def _grade(self, regime):
        out = Grade()
        for factor, power in self.factors:
            out = out + factor._grade(regime) * power
        return out

    def _without(self, damped, by):
        if _among(self, damped):
            return by
        factors = tuple((factor._without(damped, by), power) for factor, power in self.factors)
        return self if all(new is old for (new, _), (old, _) in zip(factors, self.factors)) else Product(factors)

    def _rebuilt(self, rebuild):
        return Product(tuple((rebuild(factor), power) for factor, power in self.factors))

    def __str__(self):
        return " ".join(f"{factor}^{power}" for factor, power in self.factors) or "1"


@dataclass(frozen=True)
class Polynomial(Expression):
    """``steps`` iterations of x -> sum of terms of x's ``degrees`` (those with a nonzero coefficient). Newton-Schulz:
    a fixed odd matrix polynomial."""
    seed: Expression
    degrees: tuple[int, ...]
    steps: int

    @functools.cached_property
    def powers(self) -> tuple[int, ...]:
        """The powers of the seed a regime can pick: products of ``steps`` degrees, one per iteration. The extremes,
        which lead as the seed vanishes or grows, are exact; between them the expansion's mixed powers (7 = 1 + 3 + 3)
        are not listed, so only the extremes and homogeneity are read off the set."""
        powers = {1}
        for _ in range(self.steps):
            powers = {p * d for p in powers for d in self.degrees}
        return tuple(sorted(powers))

    def _nodes(self):
        yield self
        yield from self.seed._nodes()

    def _grade(self, regime):
        return self.seed._grade(regime) * self.powers[regime[id(self)]]

    def _without(self, damped, by):
        """Where a damped node of the seed is replaced, the seed was normalised by the size that damping dominates
        (Newton-Schulz's m / (||M|| + eps)), so it is small and its lowest power leads."""
        if _among(self, damped):
            return by
        seed = self.seed._without(damped, by)
        return self if seed is self.seed else seed ** self.powers[0]

    def _rebuilt(self, rebuild):
        return Polynomial(rebuild(self.seed), self.degrees, self.steps)

    def __str__(self):
        return f"p^{self.steps}({self.seed})"


@dataclass(frozen=True)
class Homogeneity:
    """A real update formula's scaling: under g -> c g, every state carried along and its one eps -> c^``damped``
    eps (W fixed), the step moves by c^``gradient``; under W -> c W (g and eps fixed), by c^``weight``."""
    gradient: Fraction
    weight: Fraction
    damped: Fraction | None     # the gradient grade of every quantity its eps is added to (None: undamped)

    @classmethod
    def of(cls, output: Expression, damping: tuple[Expression, ...] | None) -> Homogeneity | None:
        """Read off a step's records; None where the step has no one grade, or its damped quantities no one gradient
        grade (one eps tracks one) or one moving with the weight (an eps fixed under W -> c W)."""
        if not output.homogeneous or not all(q.homogeneous for q in damping or ()):
            return None
        grades = {q.grade for q in damping or ()}
        if any(g.weight for g in grades) or len({g.gradient for g in grades}) > 1:
            return None
        damped = next(iter(grades)).gradient if grades else None
        return cls(output.grade.gradient, output.grade.weight, damped)


@dataclass(frozen=True)
class RowScaling:
    """How a step meets D, a positive rescaling of its gradient's row blocks (every state carried along): Q(D g) =
    D^``degree`` Q(g) block by block. ``own_rows``: each row's step reads only its own row, so each block takes the
    step it would take as its own matrix; else the step reads the gradient only through parts that do at gradient
    grade 0 (degree 0). ``damped``: only while its eps stays below a damped quantity those parts read."""
    degree: Fraction
    own_rows: bool
    damped: bool


def row_scaling(step: Expression, damping: tuple[Expression, ...] | None) -> RowScaling | None:
    """The `RowScaling` of a homogeneous step's records (`calculus.Transform.row_scaling`); None where they show none:
    the step passes on a nonzero grade through a part that may read every row (a state or size over them, a matrix
    polynomial), or reads a gradient state of grade 0 that may (an eigenbasis)."""
    if _own_rows(step):
        return RowScaling(step.grade.gradient, True, bool(damping))
    damped = _invariant(step, damping or ())
    return None if damped is None else RowScaling(Fraction(0), False, damped)


def _own_rows(node: Expression) -> bool:
    """Whether each entry of ``node`` reads only its own row: every state and size in it does, and no matrix polynomial
    mixes its rows."""
    return all(n.own_row if isinstance(n, (State, Norm)) else not isinstance(n, Polynomial) for n in node._nodes())


def _invariant(node: Expression, damping: tuple[Expression, ...]) -> bool | None:
    """Whether D leaves ``node`` unchanged only while eps stays below a damped quantity (None: not shown unchanged): an
    own-row part of gradient grade 0 is (damped where it holds a damped quantity), a weight state is, and so is any
    size, product or polynomial of such parts."""
    if _own_rows(node) and node.homogeneous and node.grade.gradient == 0:
        nodes = tuple(node._nodes())
        return any(_among(q, nodes) for q in damping)
    if isinstance(node, State):
        return False if node.of.gradient == 0 and node.of.weight else None
    if isinstance(node, Product):
        parts = [_invariant(factor, damping) for factor, _ in node.factors]
    else:
        parts = [_invariant(node.of if isinstance(node, Norm) else node.seed, damping)]
    return None if None in parts else any(parts)


CONSTANT = Product(())    # grade 0: a constant
MARK = State("marked", Grade(first=1))     # the node `Expression.powers_of` reads


def rescaled(step: Expression) -> bool:
    """Whether a step's record reads a size of the whole tensor (`Norm.whole`): a normalised sphere step, a measured
    RMS match, a graft."""
    return any(isinstance(node, Norm) and node.whole for node in step._nodes())


def _among(node: Expression, nodes) -> bool:
    return any(node is other for other in nodes)
