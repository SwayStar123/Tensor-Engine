"""A stand-in sweep context for tests that replace `solve`'s sweeps."""
from tensor_engine import solve
from tensor_engine.assumptions import Assumptions
from tensor_engine.graph import Graph


class SweepContext(solve._EvalContext):
    """A fresh `solve._EvalContext` of an empty graph (its fields' defaults, e.g. `repeats`), with the given fields."""

    def __init__(self, **fields):
        super().__init__(Graph(), Assumptions(), {})
        vars(self).update(fields)
