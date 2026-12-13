"""Plants of the opposed-copies check (`affine_lineage.opposed`), on the built core."""
from __future__ import annotations

from tensor_engine import Graph
from tensor_engine.affine_lineage import opposed
from tensor_engine.exponents import ONE
from tests.plants import Plant


def _sum(sign: float):
    """``x + sign * x`` for an ``x`` read through one reindex."""
    g = Graph()
    x = g.input("x", (g.dim("a", width=1), g.dim("b", width=1)), encoding="dense")
    x = g.reshape(x, (g.dim("ab", width=2),), "flat")
    return opposed(g.add(x, g.scale(x, ONE, "z", base_factor=sign), "s").producer)


PLANTS = {
    # fires on x + (-x); silent on x + x
    "tensor_engine.affine_lineage:opposed": Plant(lambda: _sum(-1.0), lambda: _sum(1.0), core=True),
}
