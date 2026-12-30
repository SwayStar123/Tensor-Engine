"""`frontend.multiplier` markers' values, scoped to the set-up model whose forward runs (`scope_markers` gives each of
its modules a `forward` that holds the model's table for the call): one model's setup never changes another's forward."""
import functools
import inspect
import threading
from contextlib import contextmanager

import torch
from torch.nn.utils import parametrize

from .setup_runtime import applied

_SCOPES = threading.local()     # per thread: (marker table or None for identity, graph task entered in), innermost last


def _tables() -> list:
    return _SCOPES.__dict__.setdefault("tables", [])


def _task() -> int:
    """The autograd graph task running (-1: none; and while compiling, where torch recomputes, not this forward). No
    public torch API; `torch.utils.checkpoint` reads the same."""
    return -1 if torch.compiler.is_compiling() else torch._C._current_graph_task_id()


@contextmanager
def _scope(values):
    tables = _tables()
    tables.append((values, _task()))
    try:
        yield
    finally:
        tables.pop()


def _scoped(module):
    """``module``'s `scope_markers` class (in its MRO, beneath torch's parametrization class), or None."""
    return next((cls for cls in type(module).__mro__ if "marker_values" in vars(cls)), None)


def _scoped_class(base):
    """``base`` with a `forward` that runs in its class's ``marker_values`` scope (a try/finally: an interrupt ends it)."""
    @functools.wraps(base.forward)      # its signature: FX reads it
    def forward(self, *args, **kwargs):
        with _scope(type(self).marker_values):
            return base.forward(self, *args, **kwargs)
    return type(base.__name__, (base,), {"forward": forward, "marker_values": None, "__module__": base.__module__})


def user_class(module):
    """``module``'s own class, beneath setup's parametrization and `scope_markers` layers."""
    cls = parametrize.type_before_parametrizations(module)
    return cls.__bases__[0] if "marker_values" in vars(cls) else cls


def scope_markers(model, apply) -> None:
    """Run ``apply()`` (`setup_runtime.apply_multipliers` on ``model``) and scope the marker table it recorded to each of
    ``model``'s modules' forward calls; a module another set-up model's markers run in is refused before either (a
    set-up ``model`` is refused by ``apply``)."""
    if applied(model) is not None:
        apply()
    if shared := [path for path, module in model.named_modules() if _scoped(module) is not None]:
        raise ValueError(f"modules {shared} already run another set-up model's markers: a module shared by two set-up "
                         "models would read the last one's values in both")
    before = {module: type(module) for module in model.modules()}
    for module, cls in before.items():      # before parametrization, whose class subclasses this one
        module.__class__ = _scoped_class(cls)
    try:
        apply()
    except BaseException:
        for module, cls in before.items():
            module.__class__ = cls
        raise
    values = dict(applied(model).markers)
    for module in before:
        _scoped(module).marker_values = values


def _set_up_method() -> str | None:
    """The method of a set-up module running on the call stack (its forward bypassed), or None."""
    frame = inspect.currentframe()
    while frame is not None:
        owner = frame.f_locals.get("self")
        if isinstance(owner, torch.nn.Module) and (scoped := _scoped(owner)) is not None and \
                scoped.marker_values is not None:
            return f"{type(owner).__name__}.{frame.f_code.co_name}"
        frame = frame.f_back
    return None


def marker_value(name):
    """Marker ``name``'s value in the innermost set-up model whose forward runs; None (identity) outside every set-up
    model. Refused where it cannot be known: a marker its model's table lacks, one run in a backward pass outside the
    module calls it re-entered (a checkpointed plain function's recompute), and one a set-up module's method other
    than `forward` runs outside every forward call."""
    tables = _tables()
    if tables:
        values, task = tables[-1]
        if task != _task():
            raise RuntimeError(f"multiplier {name!r} recomputed in a backward pass outside the module calls it "
                               "re-entered (a checkpointed plain function): its forward read its model's value, which "
                               "the recompute cannot see; checkpoint a module call instead")
        if values is None:
            return None
        if name not in values:
            raise RuntimeError(f"multiplier {name!r} is no marker of the set-up model whose forward runs: a marker "
                               "runs in its own model's forward")
        return values[name]
    if _task() != -1:
        raise RuntimeError(f"multiplier {name!r} recomputed in a backward pass outside every module call (a "
                           "checkpointed plain function): its forward read its model's value, which the recompute "
                           "cannot see; checkpoint a module call instead")
    if method := _set_up_method():
        raise RuntimeError(f"multiplier {name!r} runs in {method} of a set-up model outside every forward call: run "
                           "it in a forward or within `marker_scope(model)`")
    return None


@contextmanager
def marker_scope(model):
    """Within it markers read ``model``'s applied values (none applied: identity), as in its forward: for running a
    graph traced from it."""
    found = applied(model)
    with _scope(None if found is None else found.markers):
        yield

