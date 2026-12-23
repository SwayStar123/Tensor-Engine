"""Planted faults of the derive-scoped memos' guard (`provenance.refreshing`): a refresh inside a `memoized` derive
that changes an attribute after a memo read the op. And of the pickle and the load of an executor snapshot (`executors`): its
tables replaced since."""
from __future__ import annotations

from unittest import mock

from tensor_engine import copies, executors, provenance
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import mlp
from tests.plants import Plant, guards


def _pickled(replaced):
    """The pickle of the current snapshot, taken after ``relu`` is replaced under it."""
    held = executors.capture()
    with mock.patch.dict(ACTIVATIONS, {"relu": ACTIVATIONS["tanh"]} if replaced else {}):
        return held.__reduce__()


def _loaded(replaced):
    """The load of a snapshot's pickle after ``relu`` is replaced since the dump."""
    restore, args = executors.capture().__reduce__()
    with mock.patch.dict(ACTIVATIONS, {"relu": ACTIVATIONS["tanh"]} if replaced else {}):
        return restore(*args)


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
    "tensor_engine.executors:Executors.__reduce__": guards(_pickled, (False,), [(True,)], DerivationError),
    "tensor_engine.executors:_restore": guards(_loaded, (False,), [(True,)], DerivationError),
}
