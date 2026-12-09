"""Plants of the block-fit gate (`index_maps.rests_on_fitted`), on its tests' graphs (`tests.test_unread_positions`)."""
from __future__ import annotations

from tensor_engine import index_maps, solve
from tests.plants import Plant
from tests.test_unread_positions import _fitted


def _gate(read: str):
    g = _fitted(read)
    return index_maps.rests_on_fitted(g, solve._branched(g))


PLANTS = {
    # fires where a read rests on a fitted block's floor (past a cut branch read, or the pool's own); silent where the
    # fitted pool reaches no loss, or the block is exact
    "tensor_engine.index_maps:rests_on_fitted": (Plant(lambda: _gate("branched"), lambda: _gate("unread")),
                                                 Plant(lambda: _gate("direct"), lambda: _gate("exact"))),
}
