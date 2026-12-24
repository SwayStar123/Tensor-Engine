"""One derivation per run: a `BOUNDARIES` call outside another, made while the engine is as imported (`Pristine`),
runs in the first process of the run to ask; the others read its outcome from an entry under `tests.disk_cache.ROOT`
in the run's own folder, keyed on the call's pickled arguments, filled memos aside (`memos`). The run deletes the
folder at its end: a test module's class in the arguments (a custom primitive) can change under an equal pickle, and
the values of PYTHONHASHSEED and TE_* are in no key.

An entry is written only when the call left its arguments as it found them (their key's pickle unchanged), warned of
nothing, and its outcome (the result, or an exception without a cause or context) pickles and unpickles with every
object it shares with the arguments, or with an engine module's binding, as a reference to the caller's own (by its
path from the arguments, through containers and attributes but not sets, or by its module and name): a reader gets
its own copy of the rest, its arguments untouched. A call taking under `MIN_SECONDS` is not stored.

The core's nested integrals (`SHARED_REQUESTS`, pure in their request's text) are shared alike: the first process to
ask one asks the core, the others read its reply (`shared_request`); a process keeps its replies only while the core is
intact (`IntactReplies`)."""
import ast
import builtins
import copyreg
import functools
import gc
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
from contextvars import ContextVar
from fractions import Fraction
from pathlib import Path

import filelock

from tests import disk_cache

# a conformance case's derived bends (`depth_read`) too: pure in their arguments, each read by several units
BOUNDARIES = (("tensor_engine.solve", "derive"), ("tensor_engine.solve", "derive_for"),
              ("tensor_engine.primitives.depth_read", "final_gain_bend"),
              ("tensor_engine.primitives.depth_read", "state_direction_bends"))
SHARED_REQUESTS = ("nest", "nest-shift")
ENGINE = "tensor_engine"
REPO = Path(__file__).resolve().parents[1]
MIN_SECONDS = 0.2
# the step meter the engine sets once per context and keeps (`exponents._counter`): an open budget is its state
METERS = {("tensor_engine.exponents", "_STEPS")}
ATOMS = (int, float, complex, str, bytes, bool, type(None), Fraction)
depth = [0]
run = [""]  # the run's nonce (`install`)


@functools.cache
def memos(cls) -> frozenset[str]:
    """The `functools.cached_property` names of ``cls``: values of the object's own state, filled on first read."""
    return frozenset(name for klass in cls.__mro__ for name, found in vars(klass).items()
                     if isinstance(found, functools.cached_property))


class _Plain(pickle.Pickler):
    """Pickles an object without its filled memos (`memos`), so that a call reading one is not taken to edit it (nor
    one editing a memo's value in place: a memo is the object's own state, not an argument)."""

    def reducer_override(self, obj):
        filled = memos(type(obj)) & getattr(obj, "__dict__", {}).keys()
        if not filled:
            return NotImplemented
        return copyreg.__newobj__, (type(obj),), {k: v for k, v in vars(obj).items() if k not in filled}


def encode_plain(value) -> bytes | None:
    """A pickle of ``value`` without its filled memos (the cache key, and the check that a call left its arguments as
    it found them), or None when it does not pickle as it is."""
    buffer = io.BytesIO()
    try:
        _Plain(buffer, protocol=5).dump(value)
    except Exception:
        return None
    return buffer.getvalue()


@functools.cache
def own_state(file: str | None) -> frozenset:
    """The names a module's functions declare ``global``, and the (class, attribute) pairs they assign on the module's
    own classes (a class held memo): the module's own state, rebound by its code."""
    if file is None or not file.endswith(".py"):
        return frozenset()
    tree = ast.parse(Path(file).read_text(encoding="utf-8"))
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    targets = [target for function in functions for node in ast.walk(function)
               if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
               for top in (node.targets if isinstance(node, ast.Assign) else [node.target])
               for target in (top.elts if isinstance(top, ast.Tuple) else [top])]
    return frozenset({name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names} |
                     {(target.value.id, target.attr) for target in targets if isinstance(target, ast.Attribute)
                      and isinstance(target.value, ast.Name) and target.value.id in classes})


def rewrapped(now, before) -> bool:
    """Whether ``now`` is a wrapper (`functools.wraps`) whose code lies outside the repository around ``before``, as
    torch rebinds an optimizer class's ``step`` on its first instance; a repository-defined one (a test's spy) is not."""
    code = getattr(now, "__code__", None)
    if code is None or Path(code.co_filename).resolve().is_relative_to(REPO):
        return False
    seen = set()
    while hasattr(now, "__wrapped__") and id(now) not in seen:
        seen.add(id(now))
        now = now.__wrapped__
        if now is before:
            return True
    return False


class Pristine:
    """The engine's module and class bindings as imported (kept alive, compared by identity), no engine module,
    class or container patched through the test runner's monkeypatch or `mock.patch.dict` (`watch`: also a name
    added), every engine `ContextVar` at its import-time value (no log, memo or probe of a caller's open) and no
    search budget or branch recording open, no profile, trace or `sys.monitoring` tool watching, the suite's steering
    variables (`variables`) and torch's default dtype: a call made otherwise is not a function of its input alone, or
    is observed. Not watched: patches inside torch, numpy or the tests' own helpers (an engine binding to such a
    module is compared, the module's contents are not)."""

    def __init__(self):
        self.seen: dict[str, dict] = {}
        self.environ = self.variables()
        self.pending = False    # an engine module was still being imported at the last note
        self.noting = False     # (a snapshot's own imports note nothing)
        self.patching: dict[int, object] = {}    # id -> a patcher holding an engine container patched
        self.contexts: dict[ContextVar, object] = {}     # engine context variable -> its value as imported

    def watch(self) -> None:
        """Note patches of engine modules, classes and containers by `MonkeyPatch.setattr` / `delattr` / `setitem` /
        `delitem` and `mock.patch.dict`, until undone."""
        from _pytest.monkeypatch import MonkeyPatch, derive_importpath
        from unittest import mock
        pristine = self

        def attribute(original):
            @functools.wraps(original)
            def patched(patcher, target, *args, **kwargs):
                owner = derive_importpath(target, False)[1] if isinstance(target, str) else target
                if pristine.engine_owner(owner):
                    pristine.patching[id(patcher)] = patcher
                return original(patcher, target, *args, **kwargs)
            return patched

        def item(original):
            @functools.wraps(original)
            def patched(patcher, dic, *args, **kwargs):
                if pristine.engine_container(dic) or pristine.engine_instance_dict(dic):
                    pristine.patching[id(patcher)] = patcher
                return original(patcher, dic, *args, **kwargs)
            return patched

        def undo(original):
            @functools.wraps(original)
            def undone(patcher, *args, **kwargs):
                pristine.patching.pop(id(patcher), None)
                return original(patcher, *args, **kwargs)
            return undone

        def entering(original):
            @functools.wraps(original)
            def entered(patcher):
                found = original(patcher)
                if pristine.engine_container(patcher.in_dict):
                    pristine.patching[id(patcher)] = patcher
                return found
            return entered
        MonkeyPatch.setitem, MonkeyPatch.delitem = item(MonkeyPatch.setitem), item(MonkeyPatch.delitem)
        MonkeyPatch.setattr, MonkeyPatch.delattr = attribute(MonkeyPatch.setattr), attribute(MonkeyPatch.delattr)
        MonkeyPatch.undo = undo(MonkeyPatch.undo)
        patch_dict = type(mock.patch.dict({}))
        patch_dict._patch_dict = entering(patch_dict._patch_dict)
        patch_dict._unpatch_dict = undo(patch_dict._unpatch_dict)

    def engine_container(self, value) -> bool:
        return any(binding is value for bindings in self.seen.values() for binding in bindings.values())

    def engine_owner(self, value) -> bool:
        """An engine module, a class or container one binds, or an instance of an engine class."""
        return (getattr(value, "__name__", None) in self.seen or self.engine_container(value)
                or type(value).__module__ in self.seen)

    def engine_instance_dict(self, value) -> bool:
        """The ``__dict__`` of an instance of an engine class (`vars` of a primitive, say). Only a dict can be a
        ``__dict__``: any other mapping (``os.environ``, which ``setenv`` patches) skips the heap scan."""
        if not isinstance(value, dict):
            return False
        frozen = gc.get_freeze_count()
        gc.unfreeze()       # get_referrers skips frozen objects (`conftest.module_boundary` freezes survivors)
        try:
            owners = gc.get_referrers(value)
        finally:
            if frozen:
                gc.freeze()
        return any(getattr(owner, "__dict__", None) is value and type(owner).__module__ in self.seen for owner in owners)

    def note(self) -> list[str]:
        """Snapshot each engine module whose import finished since the last note; their names."""
        if self.noting:
            return []
        self.noting = True
        try:
            return self._note()
        finally:
            self.noting = False

    def _note(self) -> list[str]:
        new, self.pending = [], False
        for name, module in list(sys.modules.items()):
            if name in self.seen or not (name == ENGINE or name.startswith(ENGINE + ".")) or module is None:
                continue
            spec = getattr(module, "__spec__", None)
            if spec is not None and getattr(spec, "_initializing", False):
                self.pending = True
                continue
            self.seen[name] = self.bindings(module)
            self.contexts |= {var: var.get(None) for key, var in vars(module).items()
                              if isinstance(var, ContextVar) and (name, key) not in METERS}
            new.append(name)
        return new

    @staticmethod
    def bindings(module) -> dict:
        """Each binding, the module's class attributes too, but its own state (`own_state`: a counter, a lazily bound
        import, a class held memo)."""
        found, managed = {}, own_state(getattr(module, "__file__", None))
        for key, value in list(vars(module).items()):
            if key in managed:
                continue
            found[key] = value
            if isinstance(value, type) and value.__module__ == module.__name__:
                found.update({(key, attribute): item for attribute, item in list(vars(value).items())
                              if (key, attribute) not in managed})
        return found

    @staticmethod
    def variables() -> dict:
        """The variables steering the suite (PYTHONHASHSEED, TE_*); the engine reads none."""
        return {key: value for key, value in os.environ.items() if key == "PYTHONHASHSEED" or key.startswith("TE_")}

    def intact(self) -> bool:
        torch, monitoring = sys.modules.get("torch"), getattr(sys, "monitoring", None)
        exponents, semantics = sys.modules.get(f"{ENGINE}.exponents"), sys.modules.get(f"{ENGINE}.rulelang.semantics")
        if self.patching or self.variables() != self.environ or (
                torch is not None and torch.get_default_dtype() is not torch.float32) or any(     # torch's own default
                monitoring is not None and monitoring.get_tool(tool) is not None for tool in range(6)) or (
                sys.getprofile() or sys.gettrace() or semantics is not None and semantics._recording) or any(
                var.get(None) is not value for var, value in self.contexts.items()) or (
                exponents is not None and exponents.search_steps_remaining() is not None):
            return False
        return self.unpatched(*self.seen)

    def unpatched(self, *names: str) -> bool:
        """Whether the engine modules ``names`` hold their bindings as imported (`rewrapped` ones aside)."""
        for name in names:
            module, before = sys.modules.get(name), self.seen.get(name)
            if module is None or before is None:
                return False
            now = self.bindings(module)
            if any(now.get(key, before) is not value and not rewrapped(now.get(key, before), value)
                   for key, value in before.items()):
                return False
        return True


pristine = Pristine()


def paths(root) -> dict[int, tuple]:
    """id -> the first path (breadth first) from ``root`` to each object reachable through tuples, lists, dicts
    (key or value by position) and instance attributes other than filled memos (`memos`: an equal key need not have
    them); atoms are not tracked."""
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
            queue.extend((item, (*path, ("a", name))) for name, item in vars(value).items()
                         if name not in memos(type(value)))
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
        if path and path[0] == "global":     # a module this process has not imported yet (a lazy import's)
            return getattr(importlib.import_module(path[1]), path[2])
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

    def call(*args, **kwargs):
        root = disk_cache.ROOT
        if depth[0] or root is None:
            return original(*args, **kwargs)
        blob = encode_plain((module, name, args, kwargs))
        if blob is None or not pristine.intact():
            return original(*args, **kwargs)
        folder = root / "derive_cache" / run[0]
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = hashlib.sha256(blob).hexdigest()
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
                untouched = encode_plain((module, name, args, kwargs)) == blob
                if untouched and not caught and time.perf_counter() - start >= MIN_SECONDS:
                    store(path, raised, value, (module, name, args, kwargs))
        if raised:
            raise value
        return value
    # filed as the engine's, by file (a forward-state digest, `frontend._library`, reads it by name, not through the
    # cache) and by module (a caller walk, `solve._warning_without_core`, passes over it as over the engine's frames)
    filed = types.FunctionType(call.__code__.replace(co_filename=original.__code__.co_filename),
                               _Named(__name__=module), None, None, call.__closure__)
    return functools.update_wrapper(filed, original)


def core_intact() -> bool:
    """Whether a core reply read now is the built core's for its text: its library loaded and the modules that ask it
    (`core`, `quad_table`) as imported. A reply is a function of its text and the core alone, so a patch elsewhere in
    the engine (a test routing `derive_for`) leaves it valid."""
    from tensor_engine import core
    return core._LIB is not None and pristine.unpatched(core.__name__, f"{ENGINE}.quad_table")


def shared_request(original):
    """`core.request` answering a nested integral (`SHARED_REQUESTS`) from the run's entry for its text, asked of the
    core by the first process to ask (the others wait on its lock), while the core is intact (`core_intact`) and no
    quad table is being generated. Only an ``ok`` reply is shared: an error (a transient resource failure) stays the
    asker's."""
    from tensor_engine import quad_table

    @functools.wraps(original)
    def request(text):
        root = disk_cache.ROOT
        if (root is None or text.split(None, 1)[0] not in SHARED_REQUESTS or quad_table._recorded is not None
                or not core_intact()):
            return original(text)
        folder = root / "derive_cache" / run[0]
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / f"core-{hashlib.sha256(text.encode()).hexdigest()}.reply"
        with filelock.FileLock(f"{path}.lock"):
            if path.exists():
                return path.read_text(encoding="utf-8")
            reply = original(text)
            if not reply.startswith("ok "):
                return reply
            fd, temp = tempfile.mkstemp(dir=folder)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(reply)
            os.replace(temp, path)
        return reply
    return request


class IntactReplies(dict):
    """`quad_table._replies` read and kept only while the core is intact (`core_intact`, as `shared_request` shares): a
    reply a patched core asked is never kept, and none kept serves one."""

    def get(self, key, default=None):
        return super().get(key, default) if key in self and core_intact() else default

    def __setitem__(self, key, value):
        if core_intact():
            super().__setitem__(key, value)

    def update(self, replies):
        if core_intact():
            super().update(replies)


class _Named(dict):
    """A wrapper's globals: this module's, read live, under the wrapped function's module name."""

    def __missing__(self, key):
        return globals()[key]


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


def install(nonce: str) -> None:
    """Route this process's boundary calls and nested-integral requests through the cache of run ``nonce``, and
    snapshot engine modules as they are imported."""
    run[0] = nonce
    bootstrap = sys.modules["importlib._bootstrap"]
    pristine.watch()
    builtins.__import__ = noting(builtins.__import__)
    bootstrap._gcd_import = noting(bootstrap._gcd_import)
    for module_name, function in BOUNDARIES:
        module = importlib.import_module(module_name)
        setattr(module, function, wrap(getattr(module, function)))
        pristine.note()
        pristine.seen[module_name] = pristine.bindings(module)     # the cache's wrappers are the bindings as imported
    core = importlib.import_module(f"{ENGINE}.core")
    core.request = shared_request(core.request)
    pristine.note()
    pristine.seen[core.__name__] = pristine.bindings(core)
    quad_table = importlib.import_module(f"{ENGINE}.quad_table")
    quad_table._replies = IntactReplies()
    pristine.note()
    pristine.seen[quad_table.__name__] = pristine.bindings(quad_table)
