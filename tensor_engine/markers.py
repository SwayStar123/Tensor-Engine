"""`frontend.multiplier` markers' values, scoped to the set-up model whose forward runs
(`setup_runtime.apply_multipliers` registers a `MarkerScope` on each of its modules): one model's setup never changes
another's forward."""
import threading
from contextlib import contextmanager

from .setup_runtime import applied

_SCOPES = threading.local()     # per thread, the marker tables of the set-up models whose forward runs, innermost last


class MarkerScope:
    """A set-up model's `multiplier` marker values, in scope while one of its modules runs: a forward pre-hook
    (``enter``) and an always-called forward hook (leaving) on each module, so a marker reads its own model's table."""
    tensor_engine_setup = True

    def __init__(self, values, enter):
        self.values, self.enter = values, enter

    def __call__(self, module, *_):
        tables = _SCOPES.__dict__.setdefault("tables", [])
        if self.enter:
            tables.append(self.values)
        else:
            tables.pop()


def marker_value(name):
    """Marker ``name``'s value in the innermost set-up model running (`MarkerScope`); 1.0 for a marker its plan does
    not move (one no loss reaches); None outside every set-up model."""
    tables = _SCOPES.__dict__.get("tables")
    return tables[-1].get(name, 1.0) if tables else None


@contextmanager
def marker_scope(model):
    """Within it markers read ``model``'s applied values (none applied: identity), as in its forward: for running a
    graph traced from it."""
    found = applied(model)
    values = {} if found is None else found.markers
    MarkerScope(values, True)(model)
    try:
        yield
    finally:
        MarkerScope(values, False)(model)
