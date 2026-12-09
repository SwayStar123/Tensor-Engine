"""Plants of the block-fit gate (`index_maps.rests_on_fitted`), on stand-ins for its floors and reads, so they run
where the core is not built."""
from __future__ import annotations

from unittest import mock

from tensor_engine import Graph, index_maps
from tensor_engine.index_maps import ALL, NONE
from tests.plants import Plant


def _gate(read):
    """The gate on a two-tensor graph, the second's floor resting on a fitted block, the loss reading it by ``read``."""
    g = Graph()
    x = g.input("x", g.dim("d"))
    pooled = g.linear(x, g.dim("e"), "pooled")
    floors = {x: (1, frozenset()), pooled: (1, frozenset({pooled}))}
    with mock.patch.object(index_maps, "_spans", lambda graph: {}), \
            mock.patch.object(index_maps, "_based_floors", lambda graph, spans: floors), \
            mock.patch.object(index_maps, "reads", lambda graph, cut: ({x: ALL, pooled: read}, {})):
        return index_maps.rests_on_fitted(g, frozenset())


PLANTS = {
    # fires where the loss reads a tensor whose floor rests on a fitted block; silent where that tensor is unread
    "tensor_engine.index_maps:rests_on_fitted": Plant(lambda: _gate(ALL), lambda: _gate(NONE)),
}
