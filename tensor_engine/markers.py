"""`frontend.multiplier` markers' values: a marker reads the table of the innermost scope (a set-up model's scoped
`forward`, `marker_scope`), so one model's setup never changes another's forward; outside every scope it is refused
where a live set-up model declares it, else identity."""
import contextlib
import functools
import threading
import weakref
from contextlib import contextmanager

import torch
from torch.nn.utils import parametrize

from .setup_runtime import applied

_SCOPES = threading.local()     # per thread: (marker table or None for identity, graph task entered in), innermost last
_LIVE = weakref.WeakSet()       # set-up modules' scoped classes: alive while any module (a copy too) holds one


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
    """``base`` with a `forward` holding its class's ``marker_values`` for the call (a try/finally: an interrupt ends
    it)."""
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
        _LIVE.add(_scoped(module))


def marker_value(name):
    """Marker ``name``'s value in the innermost scope (a set-up model's `forward`, `marker_scope`; None: identity).
    Outside every scope: refused where a live set-up model declares ``name`` (its forward bypassed: another method, a
    closure), else identity (a model no setup moved). Refused where it cannot be known: in a backward pass outside the
    scopes it re-entered (a checkpointed plain function's recompute), and a name the active table lacks."""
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
            raise RuntimeError(f"multiplier {name!r} is no marker of the set-up model whose scope is active: a marker "
                               "runs in its own model")
        return values[name]
    if _task() != -1:
        raise RuntimeError(f"multiplier {name!r} recomputed in a backward pass outside every module call (a "
                           "checkpointed plain function): its forward read its model's value, which the recompute "
                           "cannot see; checkpoint a module call instead")
    if any(name in cls.marker_values for cls in list(_LIVE)):
        raise RuntimeError(f"multiplier {name!r} runs outside every set-up model's forward while a set-up model "
                           "declares it: call it through the model, or wrap it in `marker_scope(model)` (a model no "
                           "setup moved: identity)")
    return None


def _part_table(model):
    """The marker table of the set-up models' modules `model` holds (None: it holds none). Refused where their tables
    differ, or where it also holds a user module no setup scoped, which could read them."""
    modules = [(path, user_class(module), _scoped(module)) for path, module in model.named_modules()]
    tables = [scoped.marker_values for _, _, scoped in modules if scoped is not None]
    if not tables:
        return None
    if any(table != tables[0] for table in tables):
        raise ValueError("the module holds modules of set-up models with different marker values: wrap each model's "
                         "code in its own `marker_scope`")
    if plain := [path for path, cls, scoped in modules
                 if scoped is None and not cls.__module__.startswith(("torch.", "tensor_engine."))]:
        raise ValueError(f"modules {plain} are of no set-up model, yet would read one's markers here: wrap the set-up "
                         "model in `marker_scope`, not its wrapper")
    return tables[0]


@contextmanager
def marker_scope(model):
    """Within it (innermost) markers read the applied values of the set-up model ``model`` is, is part of or wraps
    (`_part_table`); identity where no setup moved any of its modules."""
    found = applied(model)      # also a set-up model `scope_markers` did not scope (no markers to apply)
    with _scope(found.markers if found is not None else _part_table(model)):
        yield


def unscaled():
    """Within it markers run at identity: the engine's runs of a model no setup moved (a copy, a probe build)."""
    return _scope(None)


def runs_unscaled(fn):
    """``fn`` run within `unscaled`."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with unscaled():
            return fn(*args, **kwargs)
    return run


class TracedRun(torch.fx.Interpreter):
    """An engine run of a traced graph: markers read the scope its caller holds, identity where none is (the traced
    build, which no setup moved)."""

    def run(self, *args, **kwargs):
        with contextlib.nullcontext() if _tables() else unscaled():
            return super().run(*args, **kwargs)
