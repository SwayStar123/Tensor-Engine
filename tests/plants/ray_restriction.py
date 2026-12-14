"""Plants of the ray restriction audit (`tests.ray_restriction_audit`): a stack whose stream starts at a readout of the
outer level, on the ray where outer and depth grow together. Its zero-init writer's per-axis product is kept and stated
(`coefficient_premises`). Faults: that statement dropped, and `Graph.along` pinning the residual multiplier (free along
depth) on the ray, as it did."""
from __future__ import annotations

from fractions import Fraction
from functools import cache
from unittest import mock

from tensor_engine import SGD, Mono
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


_clean = cache(_audit)     # both plants' clean case


def _unstated():
    with mock.patch.object(audit, "coefficient_premises", lambda d: {n: () for n in (*d.source.params, *d.factors)}):
        return _audit()


def _pinned_multiplier():
    real = Graph.along

    def along(graph, rates, axis="t"):
        out = real(graph, rates, axis)
        for op, mapped in zip(graph.ops, out.ops, strict=True):
            if op.free_axes is not None:
                mapped.attrs["free_axes"] = (axis,) if set(rates) <= set(op.free_axes) else ()
        return out

    with mock.patch.object(Graph, "along", along):
        return _audit()


PLANTS = {
    "tests.ray_restriction_audit:check_ray_restriction": (
        Plant(_unstated, _clean, fired=bool, silent=lambda found: not found, core=True),
        Plant(_pinned_multiplier, _clean, fired=bool, silent=lambda found: not found, core=True)),
}
