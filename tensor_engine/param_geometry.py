"""Each parameter's operator geometry, read off the graph: what an optimizer assignment decides by.

A matrix parameter is an operator from its fan-in to its fan-out; its geometry is the norm type of what it reads
and which scaling axes its fans grow along. The input norm is "ℓ1" when a use reads a one-hot / position-index
encoded graph input directly (a column lookup), else "RMS"; outputs are measured in RMS. A vector parameter (bias,
gain, residual step) has no fan-in. Nothing here judges what a parameter is *for*: presets (`geometry.py`) assign
optimizers and manifolds by predicates on this description (`calculus.Assignment`).

A parameter used several ways (a tied embedding / head, stored (d, vocab)) has the geometry of its stored fans; its
input norm is that of its uses in the stored orientation (transposed uses read the other side). Frozen parameters
have the same geometry as trained ones.

A lookup reads ONE column per example (`claims.LINEAR_LOOKUP`), so a parameter all of whose uses are lookups in its stored
orientation has its gradient on the selected columns only: its fan-in as an operator is the single column read
(`ParamGeometry.read_fan_in`, ONE), whether or not the one-hot dim grows. The optimizer calculus and the fan-in
predicates read that; the stored shape is still `fan_in`. torch-free.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

from .exponents import ONE, Mono
from .graph import Graph

LOOKUP_ENCODINGS = ("one_hot", "position_index")     # inputs a matrix reads by column lookup (`Graph.input`)


@dataclass(frozen=True)
class RowNormBall:
    """Forward-time projection of selected parameter rows onto ``||row||_p <= radius``.

    ``radius`` is the scaling exponent of the numerical radius. ``over`` names the
    parameter side making up a row; the other side is selected by the consuming op.
    This is a weight constraint, not an optimizer retraction.
    """
    radius: Mono = ONE
    norm_type: float = 2.0
    over: str = "out"

    def __post_init__(self):
        if (math.isnan(self.norm_type) or self.norm_type < 1
                or self.over not in ("out", "in")):
            raise ValueError(f"row norm ball requires norm_type >= 1 and over 'out' or 'in', got "
                             f"p={self.norm_type!r}, over={self.over!r}")

    def coefficients(self, init: Mono, update: Mono, row_size: Mono) -> "BallCoefficients":
        """Projected entry and useful-update exponents under dense exchangeable rows."""
        fan = ONE if self.norm_type == float("inf") else row_size / Fraction(str(self.norm_type))
        boundary = self.radius - fan
        differences = {axis: init.get(axis) - boundary.get(axis)
                       for axis in set(init.axes) | set(boundary.axes)}
        signs = {0 if value == 0 else (1 if value > 0 else -1) for value in differences.values()}
        if not signs or signs == {-1}:
            status, projected = "inactive", init
        elif signs == {1}:
            status, projected = "active", boundary
        elif signs <= {0}:
            status, projected = "conditional", init
        else:
            raise ValueError("row norm ball has different active regimes across scaling axes; "
                             "project onto a scaling ray with Graph.along")
        useful = update if update.le(boundary) else boundary
        return BallCoefficients(projected, useful, status)


@dataclass(frozen=True)
class BallCoefficients:
    init: Mono
    update: Mono
    status: str


def is_lookup_input(t) -> bool:
    """Whether tensor ``t`` is a one-hot / position-index graph input: a linear map of it reads one column
    (`claims.LINEAR_LOOKUP`). Torch-free; `torch_ops.ENCODINGS` flags the same encodings for the executor."""
    return t.producer is None and t.encoding in LOOKUP_ENCODINGS


@dataclass(frozen=True)
class ParamGeometry:
    """``fan_in`` / ``fan_out``: the fans' sizes as exponents over the scaling axes (fan-in ONE for a vector);
    ``input_norm``: "ℓ1" (some use reads one-hot / position-index data) or "RMS"; ``vector``: no fan-in;
    ``lookup_only``: every use is a column lookup in the stored orientation; ``uses``: the hard number of per-step
    outer-product terms (batch x sequence positions, summed over the parameter's uses) in its gradient, as an
    exponent over the scaling axes. A sum of K outer products has rank at most K without any independence
    assumption, giving the rank cap R of a flat update (`calculus.Orthogonal(rank="auto")`)."""
    fan_in: Mono
    fan_out: Mono
    input_norm: str = "RMS"
    vector: bool = False
    lookup_only: bool = False
    uses: Mono = ONE

    @property
    def read_fan_in(self) -> Mono:
        """The fan-in of the operator the gradient and the update live on: one column for a lookup-only parameter."""
        return ONE if self.lookup_only else self.fan_in

    @property
    def fan_in_grows(self) -> bool:
        return bool(self.read_fan_in.axes)

    @property
    def fan_out_grows(self) -> bool:
        return bool(self.fan_out.axes)

    def __str__(self) -> str:
        if self.vector:
            return f"vector[{self.fan_out}]"
        return f"{self.input_norm}[{self.fan_in}]→RMS[{self.fan_out}]"


def param_geometry(graph: Graph) -> dict[str, ParamGeometry]:
    """Every parameter's `ParamGeometry`."""
    from .primitives import of
    uses: dict[str, list[bool]] = {}      # per parameter: whether each use is a column lookup
    counts: dict[str, Mono] = {}          # per parameter: the hard outer-product terms its gradient sums over
    for op in graph.ops:
        if op.param is None:
            continue
        count = op.attrs.get("uses", ONE)
        if not ONE.le(count):
            raise ValueError(
                f"parameter {op.param.name!r}, {op.kind} {op.output.name}: hard use count {count} "
                "must not shrink along any axis"
            )
        previous = counts.get(op.param.name, ONE)
        if previous.le(count):
            counts[op.param.name] = count
        elif not count.le(previous):
            raise ValueError(
                f"parameter {op.param.name!r}: hard use counts {previous} and {count} are incomparable; "
                "project the graph onto a scaling ray with Graph.along"
            )
        # a weight matrix applied in its stored orientation (`Primitive.applies_matrix` / `param_transposed`)
        stored = of(op).applies_matrix and not of(op).param_transposed(op)
        uses.setdefault(op.param.name, []).append(stored and any(is_lookup_input(t) for t in op.inputs))
    return {name: ParamGeometry(p.fan_in, p.fan_out, "ℓ1" if any(uses.get(name, ())) else "RMS", not p.is_matrix,
                                p.is_matrix and bool(uses.get(name)) and all(uses[name]), counts.get(name, ONE))
            for name, p in graph.params.items()}


# ----- predicates on geometry (what presets assign by) ----------------------------------------------------------

def is_vector(g: ParamGeometry) -> bool:
    return g.vector


def is_matrix(g: ParamGeometry) -> bool:
    return not g.vector


def both_fans_grow(g: ParamGeometry) -> bool:
    return not g.vector and g.fan_in_grows and g.fan_out_grows


def fixed_fan_in(g: ParamGeometry) -> bool:
    return not g.vector and not g.fan_in_grows


def fixed_fan_out(g: ParamGeometry) -> bool:
    return not g.vector and not g.fan_out_grows
