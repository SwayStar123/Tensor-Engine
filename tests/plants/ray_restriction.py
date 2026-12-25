"""Plants of the ray restriction audit (`tests.ray_restriction_audit`): a stack whose stream starts at a readout of the
outer level, on the ray where outer and depth grow together. Fault: the engine before `solve._built_writes` and
`solve._role_gaps` (each alone makes the separate rules restrict to the ray), its per-axis product's statement dropped."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from tensor_engine import SGD, Mono, solve
from tensor_engine.graph import Graph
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


def _not_rescaled(found: dict) -> bool:
    """The ray compared, and a tensor moving by no rescaling (not a ray unread or with nothing to compare)."""
    return any("is not rescaled" in problem for problem in found.get(tuple(sorted(RAY[0])), ()))


PLANTS = {
    "tests.ray_restriction_audit:check_ray_restriction": (
        Plant(_unstated_before_the_fixes, _audit, fired=_not_rescaled, silent=lambda found: found == {}, core=True),),
}
