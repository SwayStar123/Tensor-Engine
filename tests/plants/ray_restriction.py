"""Plants of the ray restriction audit (`tests.ray_restriction_audit`): a stack whose stream starts at a readout of the
outer level, on the ray where outer and depth grow together. Fault: the engine before `solve._built_writes` and
`solve._role_gaps` (each alone makes the separate rules restrict to the ray), its per-axis product's statement dropped.
The shipped joint-ray check (`Derivation._check_joint_ray`): mlp_with_positions' diagonal, its held W_out init no
rescaling of the diagonal's own derivation, refused; the hourglass's, which restricts, silent."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from tensor_engine import ADAM, SGD, Mono, derive_for, solve
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import hourglass, mlp_with_positions
from tensor_engine.objectives import CROSS_ENTROPY
from tests import ray_restriction_audit as audit
from tests.plants import Plant

RAY = [{"depth": Fraction(1), "outer": Fraction(1)}]


def _stack() -> Graph:
    g = Graph()
    outer, inner, ff = g.dim("a", outer=1), g.dim("b", inner=1), g.dim("f", inner=1)
    m = g.stream(g.linear(g.linear(g.input("x", g.dim("in")), outer, "W_in"), inner, "merge"), "mid",
                 depth=Mono.of(depth=1))
    u = g.act(g.linear(g.norm(m, "mid.norm", gain=False), ff, "mid.up"), "gelu")
    m = g.residual(m, g.linear(u, inner, "mid.down", zero_init=True), "mid.res", scale=None, free_axes=("depth",))
    g.loss(g.linear(g.act(g.linear(m, outer, "split"), "tanh"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _audit():
    return audit.check_ray_restriction(_stack(), SGD, RAY)


def _unstated_before_the_fixes():
    with (mock.patch.object(audit, "coefficient_premises", lambda d: {n: () for n in (*d.source.params, *d.factors)}),
          mock.patch.object(solve, "_built_writes", lambda *args: {}),
          mock.patch.object(solve, "_role_gaps", lambda readings: False)):
        return _audit()


def _joint_ray(graph: Graph, axes: tuple[str, ...]):
    return derive_for(graph, ADAM)._check_joint_ray(dict.fromkeys(axes, Fraction(1)))


PLANTS = {
    "tensor_engine.solve:Derivation._check_joint_ray": (
        Plant(lambda: _joint_ray(mlp_with_positions(), ("positions", "width")),
              lambda: _joint_ray(hourglass(), ("inner", "outer")),
              fired=lambda refusal: refusal is not None and "W_out's init and update move apart" in refusal.reason,
              silent=lambda refusal: refusal is None, core=True),),
    "tests.ray_restriction_audit:check_ray_restriction": (
        Plant(_unstated_before_the_fixes, _audit, fired=bool, silent=lambda found: not found, core=True),),
}
