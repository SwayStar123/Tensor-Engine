"""`frontend.multiplier` markers' values, scoped to the set-up model whose forward runs (`scope_markers` registers a
`MarkerScope` on each of its modules): one model's setup never changes another's forward."""
import threading
from contextlib import contextmanager

import torch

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


def scope_markers(model, apply) -> None:
    """Run ``apply()`` (`setup_runtime.apply_multipliers` on ``model``), then scope the marker values it recorded to
    ``model``'s modules' calls; a module another set-up model's markers run in is refused before either (a set-up
    ``model`` is refused by ``apply``)."""
    if applied(model) is None and (shared := [path for path, module in model.named_modules() if any(
            isinstance(hook, MarkerScope) for hook in module._forward_pre_hooks.values())]):
        raise ValueError(f"modules {shared} already run another set-up model's markers: a module shared by two set-up "
                         "models would read the last one's values in both")
    apply()
    values = dict(applied(model).markers)
    for module in model.modules():
        module.register_forward_pre_hook(MarkerScope(values, True))
        module.register_forward_hook(MarkerScope(values, False), always_call=True)


def marker_value(name):
    """Marker ``name``'s value in the innermost set-up model running (`MarkerScope`); 1.0 for a marker its plan does
    not move (one no loss reaches); None (identity) outside every set-up model's module call, as is code a set-up model
    runs outside its modules' calls (its forward called directly). Refused in a backward pass outside every module
    call: a checkpointed plain function's recompute, whose forward read its model's values."""
    tables = _SCOPES.__dict__.get("tables")
    if tables:
        return tables[-1].get(name, 1.0)
    if torch._C._current_graph_task_id() != -1:
        raise RuntimeError(f"multiplier {name!r} recomputed in a backward pass outside every module call (a "
                           "checkpointed plain function): its forward read the set-up model's value, which the "
                           "recompute cannot see; checkpoint a module call instead")
    return None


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
