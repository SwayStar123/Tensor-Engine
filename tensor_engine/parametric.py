"""Immutable data model for exact parametric linear-program certificates."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .exponents import Envelope, Mono

Affine = tuple[Fraction, tuple[Fraction, ...]]
Bound = Affine | Mono | Envelope

@dataclass(frozen=True)
class ParametricRow:
    """An inequality ``form . x <= bound[0] + bound[1] . w``."""

    form: dict[int, Fraction]
    bound: Bound


@dataclass(frozen=True)
class ParametricPin:
    """An equality fixing one LP coordinate to an affine parameter form."""

    variable: int
    value: Bound


@dataclass(frozen=True)
class ParametricBranch:
    """Additional rows and pins for one member of a polyhedral union."""

    rows: tuple[ParametricRow, ...] = ()
    pins: tuple[ParametricPin, ...] = ()


@dataclass(frozen=True)
class ParametricFamily:
    """An LP family whose constraint matrix is independent of its parameters; ``failures``: per failing deletion tag,
    the rows it removes together (a world choice, every combination quantified, unlike a disjunction's optimizer
    choice)."""

    names: tuple[str, ...]
    parameters: tuple[str, ...]
    rows: tuple[ParametricRow, ...]
    pins: tuple[ParametricPin, ...]
    order: tuple[int, ...]
    disjunctions: tuple[tuple[ParametricBranch, ...], ...] = ()
    failures: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class ParameterRegion:
    """A relatively open polyhedral region in parameter space."""

    nonnegative: tuple[Affine, ...] = ()
    positive: tuple[Affine, ...] = ()
    equal: tuple[Affine, ...] = ()


@dataclass(frozen=True)
class RegionalCertificate:
    """A linear primal witness and exact stage duals on one region."""

    region: ParameterRegion
    primal: tuple[Affine, ...]
    duals: tuple[dict[int, Fraction], ...]
    stage_values: tuple[Affine, ...]


@dataclass(frozen=True)
class InfeasibleCertificate:
    """A regional Farkas contradiction."""

    region: ParameterRegion
    multipliers: dict[int, Fraction]


@dataclass(frozen=True)
class UnboundedCertificate:
    """A parameter-independent recession direction at an objective stage."""

    region: ParameterRegion
    stage: int
    direction: tuple[Fraction, ...]
    witness: tuple[Affine, ...] = ()
    duals: tuple[dict[int, Fraction], ...] = ()
    stage_values: tuple[Affine, ...] = ()


@dataclass(frozen=True)
class DisjunctiveCertificate:
    """A relaxation optimum made feasible by one choice per disjunction."""

    region: ParameterRegion
    certificate: FamilyCertificate
    choices: tuple[int, ...] | None = None
    winner: int | None = None
    losing: tuple[FamilyCertificate, ...] = ()


FamilyCertificate = (RegionalCertificate | InfeasibleCertificate | UnboundedCertificate
                     | DisjunctiveCertificate)


@dataclass(frozen=True)
class AtlasLeaf:
    """A split-tree leaf contained in one certified region."""

    certificate: int


@dataclass(frozen=True)
class AtlasEmpty:
    pass  # A split-tree leaf whose path is exactly infeasible.


@dataclass(frozen=True)
class AtlasSplit:
    """A three-way split on the sign of an affine form."""

    form: Affine
    negative: "AtlasTree"
    equal: "AtlasTree"
    positive: "AtlasTree"


AtlasTree = AtlasLeaf | AtlasEmpty | AtlasSplit


@dataclass(frozen=True)
class ParametricAtlas:
    """Regional certificates with an exact orthant coverage proof."""

    regions: tuple[FamilyCertificate, ...]
    tree: AtlasTree


World = tuple[tuple[int, ...], tuple[int, ...]]     # (the failures that fire, one branch per disjunction)


@dataclass(frozen=True)
class Witness:
    """A point of one world at one parameter-box vertex, on the certified prefix."""

    world: World
    vertex: tuple[Fraction, ...]
    point: tuple[Fraction, ...]


@dataclass(frozen=True)
class WorldBounds:
    """Multipliers on one world's joint (x, θ) rows (`parametric_verify.joint_system`): one per prefix stage, the
    rendered value's upper and lower bound, one per later stage (each a bound, or a proof the rows are empty)."""

    prefix: tuple[dict[int, Fraction], ...]
    render: tuple[dict[int, Fraction], ...]
    later: tuple[dict[int, Fraction], ...]


@dataclass(frozen=True)
class NarrowingCertificate:
    """Every world of a family over a parameter box has its lexicographic optimum, on which the stages before
    ``len(values)`` take ``values`` and the renderer takes ``value``."""

    values: tuple[Fraction, ...]
    value: Fraction
    witnesses: tuple[Witness, ...]
    bounds: dict[World, WorldBounds]
