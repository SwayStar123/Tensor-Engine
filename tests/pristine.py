"""The engine as imported: a fingerprint of every `tensor_engine` module, class, object, module-level container and
context variable, and of the torch / numpy namespaces a stored computation reads, taken by conftest once collection
ends (no test running).
A store serves or stores a result only while the fingerprint holds, and stores only a computation that left it intact
(no side effect a hit would skip), so no monkeypatch, `setitem` or leftover state reaches or leaves a stored result."""
import ast
import contextvars
import functools
import importlib
import itertools
import operator
import platform
import pkgutil
import sys
import types
import warnings
from pathlib import Path

import torch

# memos the engine fills in ordinary use, each a pure function of its keys, and its interners (`bitmask.Registry`):
# their contents are not state
MEMOS = frozenset({("tensor_engine.sampled_map", "_NULL_MAPS"), ("tensor_engine.constants", "_CORRELATIONS"),
                   ("tensor_engine.primitives.act", "_Registry")})
# what may appear without a patch: in a module, a submodule or the warnings module's registry (`ModuleType`), in a
# class copyreg's cache of its slot names, in an engine object its lazily cached hash (`exponents._cached_hash`)
_MODULE_CACHE = frozenset({"__warningregistry__"})
_CLASS_CACHE = frozenset({"__slotnames__"})
_LAZY_ATTRIBUTES = frozenset({"_hash"})
# the one library function replaced by a wrapper of itself in ordinary use: torch wraps it when it imports dynamo
_SELF_WRAPPED = frozenset({("torch", "manual_seed")})
# modules the engine reads that hold process state, not code: their entries change without a patch
_PROCESS_STATE = frozenset({"sys", "__future__"})
_MISSING = object()
_ATOMIC = (int, float, complex, bool, str, bytes, type(None))

_contexts: list = []                # (an engine context variable, its value at the snapshot)
# (container, its watched keys or None for a list or set, their values, what may appear, its size, all its keys)
_watched: list | None = None
_wrapped: list = []                 # (namespace, key, the function a wrapper of it may replace)
engine_names: dict[int, str] = {}     # id -> "module:attribute": the engine's module-level objects, by their name


@functools.cache
def source_key() -> str:
    """The digest of every engine file (source and data), the interpreter, the installed packages
    (`disk_cache.build_key`) and the machine's architecture and torch's CPU kernels (a store may outlive a run)."""
    from tests import disk_cache
    files = disk_cache.build_key([p for p in (disk_cache.REPO / "tensor_engine").rglob("*")
                                  if p.is_file() and "__pycache__" not in p.parts])
    return f"{files}:{platform.machine()}:{torch.backends.cpu.get_cpu_capability()}"


def engine_modules() -> list[types.ModuleType]:
    return [m for name, m in sys.modules.items() if name.split(".")[0] == "tensor_engine"]


def _engine(x) -> bool:
    name = x.__name__ if isinstance(x, types.ModuleType) else (x if isinstance(x, type) else type(x)).__module__
    return (name or "").split(".")[0] == "tensor_engine"


def _entry(x, new: frozenset | type) -> tuple:
    if isinstance(x, (dict, types.MappingProxyType)):
        return x, tuple(x), tuple(x.values()), new, len(x), frozenset(x)
    return x, None, tuple(x), new, len(x), None


def _code(namespace, new) -> tuple:
    """A library namespace's entry: its functions, classes and modules must hold (its own state, flags and caches,
    changes as it runs); a new key only as ``new`` allows."""
    keys = tuple(k for k, v in namespace.items() if callable(v) or isinstance(v, types.ModuleType))
    return namespace, keys, tuple(namespace[k] for k in keys), new, len(namespace), frozenset(namespace)


def _imported_names() -> set[str]:
    """Every library module an engine source imports, at its top or lazily inside a function."""
    import tensor_engine
    names = set()
    for path in Path(tensor_engine.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module)
    return names


def _libraries() -> list[types.ModuleType]:
    """The installed modules the engine reads: those its sources import and those its module globals hold or come
    from, imported now (a later first import could bind a patched object)."""
    from tests.canonical import _named_module
    names = _imported_names()
    for module in engine_modules():
        for value in vars(module).values():
            names.add(value.__name__ if isinstance(value, types.ModuleType) else getattr(value, "__module__", None))
    modules = []
    for name in sorted(n for n in names if isinstance(n, str) and not _engine_name(n) and n not in _PROCESS_STATE):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if _named_module(name):
            modules.append(module)
    submodules = [v for m in modules for v in vars(m).values()            # `torch.linalg`, read as an attribute
                  if isinstance(v, types.ModuleType) and v.__name__.startswith(m.__name__ + ".")]
    return list({id(m): m for m in modules + submodules}.values())


def _engine_name(name: str) -> bool:
    return name.split(".")[0] == "tensor_engine"


def engine_modules() -> list[types.ModuleType]:
    return [m for name, m in sys.modules.items() if _engine_name(name)]


def _engine(x) -> bool:
    return _engine_name((x.__name__ if isinstance(x, types.ModuleType) else
                         (x if isinstance(x, type) else type(x)).__module__) or "")


def snapshot() -> None:
    """Import every engine module and every library it reads (a later import could capture a patched object), then
    record the fingerprint."""
    global _watched, _contexts, engine_names, _wrapped
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if not module.name.endswith(".__main__"):
            importlib.import_module(module.name)
    for module in engine_modules():          # a lazily loaded public name binds on first access
        for name in getattr(module, "__all__", ()):
            getattr(module, name)
    from tensor_engine.bitmask import Registry
    watched = []
    with warnings.catch_warnings():         # reading a namespace can trip a library's deprecation shims
        warnings.simplefilter("ignore")
        for library in _libraries():        # its code: a library's own state (flags, caches) changes as it runs
            watched.append(_code(vars(library), types.ModuleType))
            classes = [c for c in list(vars(library).values()) if isinstance(c, type)
                       and (c.__module__ or "").split(".")[0] == library.__name__.split(".")[0]]
            for c in classes:
                _hook_step(c)
            watched += [_code(vars(c), _CLASS_CACHE) for c in classes]
    watched.append(_code(vars(torch.Tensor), _CLASS_CACHE))
    _wrapped = [(vars(sys.modules[module]), name, vars(sys.modules[module])[name]) for module, name in _SELF_WRAPPED]
    seen = {id(vars(sys.modules[module])[name]) for module, name in MEMOS}
    stack = engine_modules()
    while stack:            # engine modules, classes and objects, and the containers they hold
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, Registry):
            continue
        if isinstance(x, type):
            _hook_step(x)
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
                                  _CLASS_CACHE if isinstance(x, type) else _LAZY_ATTRIBUTES))
            stack.extend(namespace.values())
    _watched = watched
    _contexts = [(v, v.get(_MISSING)) for v in {id(v): v for namespace in (vars(m) for m in engine_modules())
                    for v in namespace.values() if isinstance(v, contextvars.ContextVar)}.values()]
    engine_names = {}
    for module in sorted(engine_modules(), key=lambda m: m.__name__):
        for attribute, value in vars(module).items():
            if not isinstance(value, (*_ATOMIC, types.ModuleType)):
                engine_names.setdefault(id(value), f"{module.__name__}:{attribute}")


def _hook_step(cls) -> None:
    """Hook an optimizer class's step as torch does on its first instance (no state change is left for a test)."""
    if issubclass(cls, torch.optim.Optimizer) and cls is not torch.optim.Optimizer:
        torch.optim.Optimizer._patch_step_function(object.__new__(cls))


def _observed() -> bool:
    """Whether a tracer, profiler or monitoring tool (coverage, a call recorder) watches the code that runs: a served
    result runs none of the engine's."""
    return (sys.gettrace() is not None or sys.getprofile() is not None
            or any(sys.monitoring.get_tool(tool) is not None for tool in range(6)))


def holds() -> bool:
    """Whether every watched container holds what it held at the snapshot, and nothing observes the engine run (False
    before a snapshot)."""
    if _watched is None or _observed() or not all(var.get(_MISSING) is value for var, value in _contexts):
        return False
    for x, keys, values, new, size, known in _watched:
        if keys is None:
            if len(x) != size or not all(map(operator.is_, x, values)):
                return False
            continue
        if len(x) != size:
            added = set(x).difference(known)
            if not (all(isinstance(x[k], types.ModuleType) for k in added - _MODULE_CACHE) if new is types.ModuleType
                    else added <= new):
                return False
        if not all(map(operator.is_, map(x.get, keys, itertools.repeat(_MISSING)), values)) and not _only_wrapped(
                x, keys, values):
            return False
    return True


def _only_wrapped(x, keys, values) -> bool:
    """Whether the entries of ``x`` that changed are each a known self-wrapping function, now its wrapper."""
    changed = [(k, v) for k, v in zip(keys, values) if x.get(k, _MISSING) is not v]
    allowed = {(id(namespace), name): original for namespace, name, original in _wrapped}
    return all(allowed.get((id(x), k), _MISSING) is v and getattr(x[k], "__wrapped__", None) is v for k, v in changed)


_reported = False


def report_broken(where: str) -> None:
    """Warn, once per process, when the fingerprint no longer holds between test files: the stores of this worker serve
    and store nothing from here on (a leftover patch or state change)."""
    global _reported
    if not _reported and _watched is not None and not holds():
        _reported = True
        warnings.warn(f"tests.pristine: the engine fingerprint broke by the end of {where}; this worker's stores are "
                      "off from here on", stacklevel=1)
