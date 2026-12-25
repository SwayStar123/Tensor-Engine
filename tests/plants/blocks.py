"""Plants of the floor gates (`index_maps.rests_on_fitted`, `rests_on_counts`: without the core every read is unknown
and neither fires) and of a lag's map."""
from __future__ import annotations

from tensor_engine import Graph, index_maps, solve
from tensor_engine.index_maps import Map
from tensor_engine.objectives import CROSS_ENTROPY
from tests.plants import Plant
from tests.test_unread_positions import _fitted


def _fitted_read(read: str):
    g = _fitted(read)
    return index_maps.rests_on_fitted(g, solve._branched(g))


def _counted(recorded: bool = False, read: bool = True):
    """`rests_on_counts` of a readout of an input (``read``: of another, of a recorded layout) whose layout, and so
    its position count, is recorded or not."""
    g = Graph()
    d = g.dim("d", width=1)
    x, other = g.input("x", d, encoding="dense"), g.input("other", d, encoding="dense")
    if not recorded:
        x.layout = None
    g.loss(g.linear(g.linear(x if read else other, d, "W_in"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return index_maps.rests_on_counts(g, solve._branched(g))


PLANTS = {
    # a lag has a position to start from only on an identity or prefix map
    "tensor_engine.index_maps:lagged": Plant(lambda: index_maps.lagged(Map("across", lag=1)),
                                             lambda: index_maps.lagged(Map("identity", lag=1)), raises=ValueError),
    # fires where a read rests on an input's underived count; silent where the count is derived or the input unread
    "tensor_engine.index_maps:rests_on_counts": (
        Plant(_counted, lambda: _counted(recorded=True), core=True),
        Plant(_counted, lambda: _counted(read=False), core=True)),
    # fires where the loss reads a free block's pool; silent where the block is exact (certified, no fitted floor) or
    # the pool reaches no loss
    "tensor_engine.index_maps:rests_on_fitted": tuple(
        Plant(lambda: _fitted_read("direct"), lambda clean=clean: _fitted_read(clean), core=True)
        for clean in ("exact", "unread")),
}
