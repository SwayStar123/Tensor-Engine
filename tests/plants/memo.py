"""Planted faults of the derive-scoped memos' guard (`provenance.refreshing`): a refresh inside a `memoized` derive
that changes an attribute after a memo read the op."""
from __future__ import annotations

from tensor_engine import copies, provenance
from tensor_engine.model_zoo.models import mlp
from tests.plants import Plant


def _refresh_after_read(absorbed):
    """``op.attrs["absorbed"]`` set to ``absorbed`` inside `provenance.refreshing`, after `copies.deviation_rule` read
    the op in the same `memoized` scope (the op starts unabsorbed)."""
    graph = mlp()
    op = graph.ops[0]
    op.attrs["absorbed"] = False
    with provenance.memoized({}):
        copies.deviation_rule(op, "width")
        with provenance.refreshing(graph, ("absorbed", "silent")):
            op.attrs["absorbed"] = absorbed


PLANTS = {
    "tensor_engine.provenance:_refreshed": Plant(lambda: _refresh_after_read(True), lambda: _refresh_after_read(False),
                                                 raises=RuntimeError),
}
