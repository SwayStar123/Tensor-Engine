"""A stand-in sweep context for tests that replace `solve`'s sweeps."""
from types import SimpleNamespace

from tensor_engine import solve


class SweepContext(SimpleNamespace):
    """`solve._EvalContext`'s issue and unsettled bookkeeping on given fields (``unreached`` empty unless given)."""
    issue, unsettle = solve._EvalContext.issue, solve._EvalContext.unsettle
    unsettled, settled = solve._EvalContext.unsettled, solve._EvalContext.settled

    def __init__(self, **fields):
        super().__init__(**{"unreached": {}, **fields})


def count_every_sweep(sweeps: solve._Sweeps, state: dict) -> None:
    """A seam for `solve._Sweeps.count` that counts every sweep (none resets the count), so `SOLVE_AFTER` sweeps run
    before the exact solve even on streams that reach a new channel each sweep."""
    sweeps.counted += 1
