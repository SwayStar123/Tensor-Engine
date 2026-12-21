"""A stand-in sweep context for tests that replace `solve`'s sweeps."""
from types import SimpleNamespace

from tensor_engine import solve


class SweepContext(SimpleNamespace):
    """`solve._EvalContext`'s issue and unsettled bookkeeping on given fields (`unsolved`: empty unless given)."""

    def __init__(self, **fields):
        super().__init__(unsolved={}, repeats=False, **fields)

    issue, unsettle, settled = solve._EvalContext.issue, solve._EvalContext.unsettle, solve._EvalContext.settled
