"""The engine as imported: a fingerprint of every `tensor_engine` module, class, object, module-level container and
context variable, and of the torch / numpy namespaces a stored computation reads, taken by conftest once collection
ends (no test running).
A store serves or stores a result only while the fingerprint holds, and stores only a computation that left it intact
(no side effect a hit would skip), so no monkeypatch, `setitem` or leftover state reaches or leaves a stored result."""
import contextvars
import functools
import importlib
import itertools
import operator
import pkgutil
import sys
import types

import numpy
import torch

# memos the engine fills in ordinary use, each a pure function of its keys, and its interners (`bitmask.Registry`):
# their contents are not state
MEMOS = frozenset({("tensor_engine.sampled_map", "_NULL_MAPS"), ("tensor_engine.constants", "_CORRELATIONS"),
                   ("tensor_engine.primitives.act", "_Registry")})
# keys that may appear without a patch (None: any): submodules of lazily importing packages (which may also wrap one
# of their functions, as torch wraps `manual_seed` once it imports dynamo), an engine object's lazily cached attribute
# (a `Mono`'s hash), copyreg's cache of a class's slot names, an engine package's submodule (`ModuleType`: one bound
# to a module, such as a `__main__` a test imports)
_GROWING = (torch, torch.func, torch.linalg, numpy)
_CLASS_CACHE = frozenset({"__slotnames__"})
_MISSING = object()
_ATOMIC = (int, float, complex, bool, str, bytes, type(None))

_contexts: list = []                # (an engine context variable, its value at the snapshot)
_watched: list | None = None        # (container, its keys or None for a list or set, its values, what may appear)
engine_names: dict[int, str] = {}     # id -> "module:attribute": the engine's module-level objects, by their name


@functools.cache
def source_key() -> str:
    """The digest of every engine file (source and data), the interpreter and the installed packages
    (`disk_cache.build_key`)."""
    from tests import disk_cache
    return disk_cache.build_key([p for p in (disk_cache.REPO / "tensor_engine").rglob("*")
                                 if p.is_file() and "__pycache__" not in p.parts])


def engine_modules() -> list[types.ModuleType]:
    return [m for name, m in sys.modules.items() if name.split(".")[0] == "tensor_engine"]


def _engine(x) -> bool:
    name = x.__name__ if isinstance(x, types.ModuleType) else (x if isinstance(x, type) else type(x)).__module__
    return (name or "").split(".")[0] == "tensor_engine"


def _entry(x, new: frozenset | None) -> tuple:
    if isinstance(x, (dict, types.MappingProxyType)):
        return x, tuple(x), tuple(x.values()), new
    return x, None, tuple(x), new


def snapshot() -> None:
    """Import every engine module (a later import could capture a patched object), then record the fingerprint."""
    global _watched, _contexts, engine_names
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if not module.name.endswith(".__main__"):
            importlib.import_module(module.name)
    for module in engine_modules():          # a lazily loaded public name binds on first access
        for name in getattr(module, "__all__", ()):
            getattr(module, name)
    from tensor_engine.bitmask import Registry
    watched = [_entry(vars(m), None) for m in _GROWING] + [_entry(vars(torch.Tensor), _CLASS_CACHE)]
    seen = {id(vars(sys.modules[module])[name]) for module, name in MEMOS}
    stack = engine_modules()
    while stack:            # engine modules, classes and objects, and the containers they hold
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, Registry):
            continue
        if isinstance(x, type) and issubclass(x, torch.optim.Optimizer):
            torch.optim.Optimizer._patch_step_function(object.__new__(x))     # as torch does on its first instance
        if isinstance(x, (dict, list, set)):
            watched.append(_entry(x, frozenset()))
            stack.extend(itertools.chain(x, x.values()) if isinstance(x, dict) else x)
        elif isinstance(x, (tuple, frozenset)):
            stack.extend(x)
        elif _engine(x) and (isinstance(x, (types.ModuleType, type)) or hasattr(x, "__dict__")
                             and not isinstance(x, types.FunctionType)):
            namespace = vars(x)
            seen.add(id(namespace))
            watched.append(_entry(namespace, types.ModuleType if isinstance(x, types.ModuleType) else
                                  _CLASS_CACHE if isinstance(x, type) else None))
            stack.extend(namespace.values())
    _watched = watched
    _contexts = [(v, v.get(_MISSING)) for v in {id(v): v for namespace in (vars(m) for m in engine_modules())
                    for v in namespace.values() if isinstance(v, contextvars.ContextVar)}.values()]
    engine_names = {}
    for module in sorted(engine_modules(), key=lambda m: m.__name__):
        for attribute, value in vars(module).items():
            if not isinstance(value, (*_ATOMIC, types.ModuleType)):
                engine_names.setdefault(id(value), f"{module.__name__}:{attribute}")


def holds() -> bool:
    """Whether every watched container holds what it held at the snapshot (False before one)."""
    if _watched is None or not all(var.get(_MISSING) is value for var, value in _contexts):
        return False
    for x, keys, values, new in _watched:
        if keys is None:
            if len(x) != len(values) or not all(map(operator.is_, x, values)):
                return False
            continue
        if len(x) != len(keys) and new is not None and not (
                all(isinstance(x[k], types.ModuleType) for k in set(x).difference(keys)) if new is types.ModuleType
                else set(x).difference(keys) <= new):
            return False
        current = list(map(x.get, keys, itertools.repeat(_MISSING)))
        if not all(map(operator.is_, current, values)) and (new is not None or any(
                c is not v and getattr(c, "__wrapped__", _MISSING) is not v for c, v in zip(current, values))):
            return False
    return True
