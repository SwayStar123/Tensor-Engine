"""Each parameter's operator geometry, read off the graph: what an optimizer assignment decides by.

A matrix parameter is an operator from its fan-in to its fan-out; its geometry is the norm type of what it reads
and which scaling axes its fans grow along. The input norm is "ℓ1" when a use reads a one-hot / position-index
encoded graph input directly (a column lookup), else "RMS"; outputs are measured in RMS. A vector parameter (bias,
gain, residual step) has no fan-in. Nothing here judges what a parameter is *for*: presets (`geometry.py`) assign
optimizers and manifolds by predicates on this description (`calculus.Assignment`).

A parameter used several ways (a tied embedding / head, stored (d, vocab)) has the geometry of its stored fans; its
input norm is that of its uses in the stored orientation (transposed uses read the other side). Frozen parameters
have the same geometry as trained ones. torch-free.
"""
from __future__ import annotations

from dataclasses import dataclass

from .exponents import Mono
from .graph import Graph

LOOKUP_ENCODINGS = ("one_hot", "position_index")     # inputs a matrix reads by column lookup (`Graph.input`)


@dataclass(frozen=True)
class ParamGeometry:
    """``fan_in`` / ``fan_out``: the fans' sizes as exponents over the scaling axes (fan-in ONE for a vector);
    ``input_norm``: "ℓ1" (reads one-hot / position-index data) or "RMS"; ``vector``: no fan-in."""
    fan_in: Mono
    fan_out: Mono
    input_norm: str = "RMS"
    vector: bool = False

    @property
    def fan_in_grows(self) -> bool:
        return bool(self.fan_in.axes)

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
    lookup = set()
    for op in graph.ops:
        # a weight matrix applied in its stored orientation (`Primitive.applies_matrix` / `param_transposed`)
        if of(op).applies_matrix and not of(op).param_transposed(op):
            if any(t.producer is None and t.encoding in LOOKUP_ENCODINGS for t in op.inputs):
                lookup.add(op.param.name)
    return {name: ParamGeometry(p.fan_in, p.fan_out, "ℓ1" if name in lookup else "RMS", not p.is_matrix)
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
