"""The frontend's own layout facts per traced node, captured without changing it: `_Builder.run` is wrapped so the
builder (its fx graphs, recorded values and `Value`s) survives the trace, a refusal included."""
from __future__ import annotations

import contextlib

from tensor_engine import frontend
from tensor_engine.errors import FrontendError


@contextlib.contextmanager
def builders():
    """Every `_Builder` a trace runs, in order (the last is the one whose graph the trace returns or refuses)."""
    seen, run = [], frontend._Builder.run

    def recording(self):
        seen.append(self)
        return run(self)

    frontend._Builder.run = recording
    try:
        yield seen
    finally:
        frontend._Builder.run = run


def traced(case):
    """(builder, refusal or None) of a corpus case."""
    with builders() as seen:
        try:
            frontend.trace(case.build, case.example, (8, 16), case.layouts, **case.options)
            refusal = None
        except FrontendError as error:
            refusal = str(error)
    return (seen[-1] if seen else None), refusal


def axis_fact(axis) -> tuple:
    """A frontend axis as the comparison reads it: its role, a flattened axis's part roles, its key flag."""
    parts = tuple(part.role for part, _ in axis.merged) if axis.merged else (axis.role,)
    return axis.role, parts, axis.keys, axis.inserted, frontend.read_at_runtime(axis.runtime_position)
