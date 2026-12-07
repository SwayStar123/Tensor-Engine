"""One derivation per run: a `tools.dep_map_derive.BOUNDARIES` call outside another, made while the engine is as
imported (`tools.dep_map_derive.Pristine`), runs in the first process of the run to ask; the others read its outcome
from an entry under `tests.disk_cache.ROOT` keyed on the engine's sources (`disk_cache.source_key`) and the call's
pickled arguments.

An entry is written only when the call left its arguments as it found them (their pickle unchanged), warned of
nothing, and its outcome (the result, or an exception without a cause or context) pickles and unpickles with every
object it shares with the arguments, or with an engine module's binding, as a reference to the caller's own (by its
path from the arguments, through containers and attributes but not sets, or by its module and name): a reader gets
its own copy of the rest, its arguments untouched. A call taking under `MIN_SECONDS` is not stored."""
import builtins
import functools
import hashlib
import importlib
import io
import os
import pickle
import sys
import tempfile
import time
import types
import warnings
from fractions import Fraction

import filelock

from tests import disk_cache
from tools import dep_map_derive

MIN_SECONDS = 0.2
ATOMS = (int, float, complex, str, bytes, bool, type(None), Fraction)
depth = [0]
pristine = dep_map_derive.Pristine()


def paths(root) -> dict[int, tuple]:
    """id -> the first path (breadth first) from ``root`` to each object reachable through tuples, lists, dicts
    (key or value by position) and instance attributes; atoms are not tracked."""
    found, queue = {}, [(root, ())]
    for value, path in queue:
        if isinstance(value, ATOMS) or isinstance(value, type) or id(value) in found:
            continue
        found[id(value)] = path
        if isinstance(value, (tuple, list)):
            queue.extend((item, (*path, ("i", index))) for index, item in enumerate(value))
        elif isinstance(value, dict):
            for index, (key, item) in enumerate(value.items()):
                queue.extend([(key, (*path, ("k", index))), (item, (*path, ("v", index)))])
        elif hasattr(value, "__dict__") and not callable(value):
            queue.extend((item, (*path, ("a", name))) for name, item in vars(value).items())
    return found


def follow(root, path: tuple):
    for kind, step in path:
        if kind == "i":
            root = root[step]
        elif kind == "a":
            root = vars(root)[step]
        else:
            key, item = list(root.items())[step]
            root = key if kind == "k" else item
    return root


def engine_globals() -> dict[int, tuple]:
    """id -> ("global", module, name) of each engine module binding that is an instance (a sentinel, a constant)."""
    return {id(value): ("global", module, name) for module, found in pristine.seen.items()
            for name, value in found.items() if isinstance(name, str) and not isinstance(value, ATOMS)
            and not isinstance(value, (type, types.ModuleType, types.FunctionType))}


class _Shared(pickle.Pickler):
    def __init__(self, file, shared, objects):
        super().__init__(file, protocol=5)
        self.shared, self.objects, self.globals = shared, objects, engine_globals()

    def persistent_id(self, obj):
        path = self.shared.get(id(obj))
        if path is not None and self.objects.get(id(obj)) is obj:
            return path
        return self.globals.get(id(obj))


class _Bound(pickle.Unpickler):
    def __init__(self, file, root):
        super().__init__(file)
        self.root = root

    def persistent_load(self, path):
        if path and path[0] == "global":
            return getattr(sys.modules[path[1]], path[2])
        return follow(self.root, path)


def _objects(root, found: dict) -> dict:
    """id -> object of ``found``'s paths (kept alive and checked against id reuse)."""
    return {key: follow(root, path) for key, path in found.items()}


def store(path, raised: bool, value, root) -> None:
    if raised and (value.__cause__ is not None or value.__context__ is not None):
        return
    shared = paths(root)
    buffer = io.BytesIO()
    try:
        _Shared(buffer, shared, _objects(root, shared)).dump((raised, value))
        _Bound(io.BytesIO(buffer.getvalue()), root).load()
    except Exception:
        return
    fd, temp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "wb") as file:
        file.write(buffer.getvalue())
    os.replace(temp, path)


def wrap(original):
    module, name = original.__module__, original.__name__

    @functools.wraps(original)
    def call(*args, **kwargs):
        root = disk_cache.ROOT
        if depth[0] or root is None:
            return original(*args, **kwargs)
        blob = dep_map_derive.encode_plain((module, name, args, kwargs))
        if blob is None or not pristine.intact():
            return original(*args, **kwargs)
        folder = root / "derive_cache"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = hashlib.sha256(disk_cache.source_key().encode() + blob).hexdigest()
        path = folder / f"{key}.pkl"
        with filelock.FileLock(f"{path}.lock"):
            if path.exists():
                raised, value = _Bound(io.BytesIO(path.read_bytes()), (module, name, args, kwargs)).load()
            else:
                depth[0] += 1
                start = time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        raised, value = False, original(*args, **kwargs)
                except Exception as error:
                    raised, value = True, error
                finally:
                    depth[0] -= 1
                for warned in caught:   # (shown again under the caller's filters)
                    warnings.warn_explicit(warned.message, warned.category, warned.filename, warned.lineno,
                                           source=warned.source)
                untouched = dep_map_derive.encode_plain((module, name, args, kwargs)) == blob
                if untouched and not caught and time.perf_counter() - start >= MIN_SECONDS:
                    store(path, raised, value, (module, name, args, kwargs))
        if raised:
            raise value
        return value
    return call


def noting(original):
    """An import function that snapshots each engine module as its import finishes (`Pristine.note`)."""
    count = [0]

    @functools.wraps(original)
    def imported(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            if len(sys.modules) != count[0] or pristine.pending:
                count[0] = len(sys.modules)
                pristine.note()
    return imported


def install() -> None:
    """Route this process's boundary calls through the cache, and snapshot engine modules as they are imported."""
    bootstrap = sys.modules["importlib._bootstrap"]
    pristine.watch()
    builtins.__import__ = noting(builtins.__import__)
    bootstrap._gcd_import = noting(bootstrap._gcd_import)
    for module_name, function in dep_map_derive.BOUNDARIES:
        module = importlib.import_module(module_name)
        setattr(module, function, wrap(getattr(module, function)))
        pristine.note()
        pristine.seen[module_name] = pristine.bindings(module)     # the cache's wrappers are the bindings as imported
