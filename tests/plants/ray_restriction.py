"""Plants of the ray restriction audit (`tests.ray_restriction_audit`): a stack whose stream starts at a readout of the
outer level, on the ray where outer and depth grow together; its separate rules restrict to the ray's. Fault: the engine
before zero-init writes added coherently over depth (`solve._built_writes`) and dropped unattained roles
(`solve._role_gaps`), either of which restores the restriction, with its per-axis product's statement dropped."""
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


PLANTS = {
    "tests.ray_restriction_audit:check_ray_restriction": (
        Plant(_unstated_before_the_fixes, _audit, fired=bool, silent=lambda found: not found, core=True),),
}
