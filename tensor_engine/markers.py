"""`frontend.multiplier` markers' values: a marker reads the table of the set-up model that owns the code running it
(`marker_value`), so one model's setup never changes another's forward."""
import functools
import inspect
import threading
from contextlib import contextmanager

import torch
from torch.autograd.graph import _engine_run_backward
from torch.nn.utils import parametrize

from .setup_runtime import applied

_SCOPES = threading.local()     # per thread: "forwards" (scoped forwards' tables) and "explicit" (`marker_scope`'s)
_BACKWARD = _engine_run_backward.__code__       # where Python enters autograd's backward pass


def _stack(kind: str) -> list:
    return _SCOPES.__dict__.setdefault(kind, [])


@contextmanager
def _scope(kind: str, values):
    stack = _stack(kind)
    stack.append(values)
    try:
        yield
    finally:
        stack.pop()


def _scoped(module):
    """``module``'s `scope_markers` class (in its MRO, beneath torch's parametrization class), or None."""
    return next((cls for cls in type(module).__mro__ if "marker_values" in vars(cls)), None)


def _values(module):
    """``module``'s set-up marker table, or None."""
    scoped = _scoped(module)
    return None if scoped is None else scoped.marker_values


def _scoped_class(base):
    """``base`` with a `forward` holding its class's ``marker_values`` for the call (read while compiling, where no
    frame can be walked; a try/finally: an interrupt ends it)."""
    @functools.wraps(base.forward)      # its signature: FX reads it
    def forward(self, *args, **kwargs):
        with _scope("forwards", type(self).marker_values):
            return base.forward(self, *args, **kwargs)
    return type(base.__name__, (base,), {"forward": forward, "marker_values": None, "__module__": base.__module__})


def user_class(module):
    """``module``'s own class, beneath setup's parametrization and `scope_markers` layers."""
    cls = parametrize.type_before_parametrizations(module)
    return cls.__bases__[0] if "marker_values" in vars(cls) else cls


def scope_markers(model, apply) -> None:
    """Run ``apply()`` (`setup_runtime.apply_multipliers` on ``model``) and give each of ``model``'s modules the marker
    table it recorded (`_scoped_class`); a module another set-up model's markers run in is refused before either (a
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


def _owner(name):
    """The modules among the arguments of the innermost frame running ``name`` that has any (its owner: a method's
    receiver, a module call's ``self``, a helper's module argument), or None; refused across autograd's backward entry
    (a checkpointed plain function's recompute: its forward's owner is not on the stack)."""
    frame = inspect.currentframe().f_back
    while frame is not None:
        if frame.f_code is _BACKWARD:
            raise RuntimeError(f"multiplier {name!r} recomputed in a backward pass outside every module call (a "
                               "checkpointed plain function): its forward's model is not on the stack; checkpoint a "
                               "module call instead")
        code, local = frame.f_code, frame.f_locals
        arguments = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
        if modules := [local[a] for a in arguments if isinstance(local.get(a), torch.nn.Module)]:
            return modules
        frame = frame.f_back
    return None


def marker_value(name):
    """Marker ``name``'s value in the set-up model owning the code that runs it (`_owner`); for an owner no setup moved
    (or none), `marker_scope`'s table, else None (identity). While compiling, the innermost scoped forward's table.
    Refused where it cannot be known: an owner frame holding modules of different tables, a recompute outside every
    module call, and a marker its table lacks."""
    if torch.compiler.is_compiling():
        forwards = _stack("forwards")
        values = forwards[-1] if forwards else None
    else:
        owners = _owner(name)
        if owners is None and torch._C._current_graph_task_id() != -1:     # no public torch API: checkpoint reads it
            raise RuntimeError(f"multiplier {name!r} recomputed in a backward pass with no module on the stack: "
                               "checkpoint a module call")
        tables = [] if owners is None else [_values(module) for module in owners]
        if any(table != tables[0] for table in tables):
            names = [type(module).__name__ for module in owners]
            raise RuntimeError(f"multiplier {name!r} runs in a frame holding modules {names} of different set-up "
                               "models: pass one model per call")
        values = tables[0] if tables and tables[0] is not None else (_stack("explicit") or [None])[-1]
    if values is None:
        return None
    if name not in values:
        raise RuntimeError(f"multiplier {name!r} is no marker of the set-up model running it: a marker runs in its "
                           "own model")
    return values[name]


@contextmanager
def marker_scope(model):
    """Within it markers an un-set-up module owns (a graph traced from ``model``) read ``model``'s applied values (none
    applied: identity)."""
    found = applied(model)
    with _scope("explicit", None if found is None else found.markers):
        yield

