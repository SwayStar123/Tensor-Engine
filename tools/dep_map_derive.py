"""The derivation boundary of the dependency map (`tools/dep_map.py`): a test reads a derivation only through its
result, so the map keys it on that result instead of on the engine code the derivation ran.

At recording, each call of a `BOUNDARIES` function outside another is pickled before it runs (its input) and digested
after (its outcome: the result or the exception raised, with the arguments as the call left them). The code it ran is
kept per call, not as the test file's. At selection, a call whose code changed runs again on the new tree from its
pickled input (`replay`, each in a fresh fork of a process that imported the engine), and the file is selected when the
outcome's digest moved. A call is replayable only when its replay at the recording's commit reproduced its digest, its
input and outcome pickle (`encode`), its key gave one outcome in the file, and when it ran neither an engine module's
nor an engine class's bindings had been rebound nor the environment changed (`Pristine`); otherwise its code is the
file's, as for any code run outside a derivation.

A function a pickle cannot name (a lambda, a local function) is pickled as a `Placeholder` of its name and of the
digest of what it closes over: a replay that calls one gives no digest, so its file is selected. A recorded call's
lazily cached values (`cached_property` values, attributes a class's `__getstate__` leaves out, a memo a copy starts
empty) are dropped as it returns, so a later read recomputes them in the file's own code; the digest does not read
them.
"""
import ast
import functools
import hashlib
import importlib
import io
import multiprocessing
import os
import pickle
import resource
import sys
import time
import types
from pathlib import Path

BOUNDARIES = (("tensor_engine.solve", "derive"), ("tensor_engine.solve", "derive_for"))
ENGINE = "tensor_engine"
REPO = Path(__file__).resolve().parents[1]
UNKNOWN = "unknown"     # a replay's digest when it could not run the call as recorded


class PlaceholderCalled(Exception):
    pass


class Placeholder:
    """A function a pickle cannot name, by its name and the digest of its closure and defaults (`_Structure.function`);
    calling it raises (`replay` then gives no digest)."""

    def __init__(self, module, qualname, inner):
        self.module, self.qualname, self.inner = module, qualname, inner

    def __reduce__(self):
        return Placeholder, (self.module, self.qualname, self.inner)

    def __call__(self, *args, **kwargs):
        raise PlaceholderCalled(f"{self.module}.{self.qualname}")


def _named(function) -> bool:
    """Whether pickle finds the function by its module and qualified name."""
    try:
        found = importlib.import_module(function.__module__)
        for part in function.__qualname__.split("."):
            found = getattr(found, part)
        return found is function
    except Exception:
        return False


class _Pickler(pickle.Pickler):
    def reducer_override(self, obj):
        if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType)) and not _named(obj):
            try:
                inner = _Structure().function(obj) if isinstance(obj, types.FunctionType) else b""
            except (Undigestable, RecursionError):
                inner = None
            return Placeholder, (getattr(obj, "__module__", None), obj.__qualname__, inner)
        return NotImplemented


def encode(value) -> bytes | None:
    """A pickle of ``value`` (unnamed functions as placeholders), or None when it does not pickle."""
    if (plain := encode_plain(value)) is not None:
        return plain
    try:
        buffer = io.BytesIO()
        _Pickler(buffer, protocol=5).dump(value)
        return buffer.getvalue()
    except Exception:
        return None


def encode_plain(value) -> bytes | None:
    """A pickle of ``value``, or None when it does not pickle as it is."""
    try:
        return pickle.dumps(value, protocol=5)
    except Exception:
        return None


class Undigestable(Exception):
    pass


@functools.cache
def _cached(cls) -> frozenset[str]:
    """The names of a class's `functools.cached_property` attributes (values computed from the rest, on first read)."""
    return frozenset(name for klass in cls.__mro__ for name, item in vars(klass).items()
                     if isinstance(item, functools.cached_property))


def _state(value, drop: bool = False):
    """What an object holds, as the digest reads it: its `__reduce_ex__` when its class defines one, else its
    `__getstate__` when its class defines one (a lazily cached hash it leaves out is not read), else its attributes but
    its `cached_property` values, and its slots. ``drop``: also delete those cached values from the object, and empty a
    dict whose reduction holds no items (a memo a copy starts empty)."""
    cls = type(value)
    if cls.__reduce_ex__ is not object.__reduce_ex__ or cls.__reduce__ is not object.__reduce__:
        try:
            reduced = value.__reduce_ex__(4)
        except Exception as error:
            raise Undigestable(f"{cls.__qualname__}: {error}") from None
        if drop and isinstance(value, dict) and isinstance(reduced, tuple) and len(reduced) <= 2:
            value.clear()
        return reduced if isinstance(reduced, tuple) else (reduced,)
    if cls.__getstate__ is not object.__getstate__:
        state = value.__getstate__()
        if drop and isinstance(state, dict) and hasattr(value, "__dict__"):
            for key in vars(value).keys() - state.keys():
                del vars(value)[key]
        return state
    if drop and hasattr(value, "__dict__"):
        for key in _cached(cls) & vars(value).keys():
            del vars(value)[key]
    state = {key: item for key, item in vars(value).items() if key not in _cached(cls)} if hasattr(
        value, "__dict__") else {}
    slots = [name for klass in cls.__mro__ for name in getattr(klass, "__slots__", ())
             if isinstance(name, str) and name not in ("__dict__", "__weakref__")]
    return state | {f"slot {name}": getattr(value, name, Undigestable) for name in slots} if slots else state


class _Structure:
    """A digest of what a value holds, blind to which equal parts are one object (an earlier call's interned values
    share differently): atoms by value; dicts, lists and tuples in order; sets by their sorted items' digests; a class
    by its name; a function by its name and what it closes over (a `Placeholder` as its function); an object by its
    class and `_state`; a cycle by its depth on the path. ``drop``: `_state`'s."""

    def __init__(self, drop: bool = False):
        self.drop = drop
        self.done: dict[int, bytes] = {}
        self.path: dict[int, int] = {}
        self.kept = []      # (the values digested stay alive: their ids are not reused during the walk)

    def __call__(self, value) -> bytes:
        key = id(value)
        if key in self.done:
            return self.done[key]
        if key in self.path:
            return b"cycle %d" % (len(self.path) - self.path[key])
        self.path[key] = len(self.path)
        try:
            found = hashlib.sha256(self._parts(value)).digest()
        finally:
            del self.path[key]
        self.done[key] = found
        self.kept.append(value)
        return found

    @staticmethod
    def _shallow(value) -> str:
        """A key of a value read from its atoms only (an object's atom attributes), the same in every process."""
        atoms = (int, float, complex, bool, type(None), str, bytes)
        if type(value) in atoms:
            return repr(value)
        if type(value) in (tuple, frozenset):
            return repr(sorted(_Structure._shallow(item) for item in value) if type(value) is frozenset
                        else [_Structure._shallow(item) for item in value])
        state = _state(value)
        return f"{type(value).__qualname__}{sorted((k, repr(v)) for k, v in state.items() if type(v) in atoms)}" if (
            isinstance(state, dict)) else type(value).__qualname__

    def _ordered(self, items) -> list:
        """A set's items in an order independent of its iteration order (which follows addresses for identity-hashed
        items): by `_shallow`, ties by each one's digest from a walk of its own, so the shared memo and the depths of
        cycles are the same in every process."""
        keyed = sorted(((self._shallow(item), item) for item in items), key=lambda pair: pair[0])
        ties = {key for (key, _), (other, _) in zip(keyed, keyed[1:]) if key == other}
        return [item for _, _, item in sorted(
            ((key, _Structure()(item) if key in ties else b"", item) for key, item in keyed),
            key=lambda triple: triple[:2])]

    def _parts(self, value) -> bytes:
        cls = type(value)
        if cls in (int, float, complex, bool, type(None), str, bytes):
            return f"{cls.__name__}:{value!r}".encode()
        if cls in (list, tuple):
            return cls.__name__.encode() + b"".join(map(self, value))
        if cls is dict:
            return b"dict" + b"".join(self(k) + self(v) for k, v in value.items())
        if cls in (set, frozenset):
            return cls.__name__.encode() + b"".join(sorted(map(self, self._ordered(value))))
        if isinstance(value, Placeholder):
            if value.inner is None:
                raise Undigestable(f"{value.qualname}'s closure")
            return f"named:{value.module}.{value.qualname}".encode() + value.inner
        if isinstance(value, types.ModuleType):     # (by name only: a recording swaps an engine module's class)
            return f"module:{value.__name__}".encode()
        if cls is types.CellType:
            try:
                return b"cell" + self(value.cell_contents)
            except ValueError:      # an empty cell
                return b"cell"
        if isinstance(value, (type, types.FunctionType, types.BuiltinFunctionType, types.MethodType)):
            owner = self(value.__self__) if isinstance(value, types.MethodType) else b""
            inner = self.function(value) if isinstance(value, types.FunctionType) else b""
            return f"named:{getattr(value, '__module__', '')}.{value.__qualname__}".encode() + owner + inner
        head = f"{cls.__module__}.{cls.__qualname__}".encode()
        return head + self(_state(value, self.drop))

    def function(self, value) -> bytes:
        """What a function closes over and its defaults."""
        return self(value.__closure__ or ()) + self(value.__defaults__ or ()) + self(value.__kwdefaults__ or {})


def outcome_digest(raised: bool, value, args, kwargs, drop: bool = False) -> str | None:
    """The `_Structure` digest of a call's outcome: its result or exception (with its cause and context), and the
    arguments as it left them; None when a part has no digest. ``drop``: `_state`'s."""
    if raised:
        value = (type(value), value.args, dict(vars(value)), value.__cause__, value.__context__)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 200_000))     # a long chain of objects (a graph's ops) is walked depth first
    try:
        return _Structure(drop)((raised, value, args, kwargs)).hex()
    except (Undigestable, RecursionError):
        return None
    finally:
        sys.setrecursionlimit(limit)


def resolve(module: str, name: str):
    return getattr(importlib.import_module(module), name)


def call(blob: bytes) -> str:
    """The outcome digest of a pickled call ``(module, name, args, kwargs)``; `UNKNOWN` when it does not unpickle, calls
    a placeholder, or its outcome does not pickle."""
    try:
        module, name, args, kwargs = pickle.loads(blob)
        function = resolve(module, name)
    except Exception:
        return UNKNOWN
    try:
        raised, value = False, function(*args, **kwargs)
    except PlaceholderCalled:
        return UNKNOWN
    except Exception as error:      # a refusal is an outcome
        raised, value = True, error
    if raised and isinstance(value.__context__, PlaceholderCalled):
        return UNKNOWN
    return outcome_digest(raised, value, args, kwargs) or UNKNOWN


@functools.cache
def own_globals(file: str | None) -> frozenset[str]:
    """The names a module's functions declare ``global``."""
    if file is None or not file.endswith(".py"):
        return frozenset()
    tree = ast.parse(Path(file).read_text(encoding="utf-8"))
    return frozenset(name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names)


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
    added), the suite's steering variables (`variables`) and torch's default dtype: a call made otherwise is not a
    function of its input alone."""

    def __init__(self):
        self.seen: dict[str, dict] = {}
        self.environ = self.variables()
        self.pending = False    # an engine module was still being imported at the last note
        self.noting = False     # (a snapshot's own imports note nothing)
        self.patching: dict[int, object] = {}    # id -> a patcher holding an engine container patched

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
                if pristine.engine_container(dic):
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
        """An engine module, or a class or container one binds."""
        return getattr(value, "__name__", None) in self.seen or self.engine_container(value)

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
            new.append(name)
        return new

    @staticmethod
    def bindings(module) -> dict:
        """Each binding, the module's class attributes too, but the names its own code declares global (its state: a
        counter, a lazily bound import)."""
        found, managed = {}, own_globals(getattr(module, "__file__", None))
        for key, value in list(vars(module).items()):
            if key in managed:
                continue
            found[key] = value
            if isinstance(value, type) and value.__module__ == module.__name__:
                found.update({(key, attribute): item for attribute, item in list(vars(value).items())})
        return found

    @staticmethod
    def variables() -> dict:
        """The variables steering the suite (the map's `environment`: PYTHONHASHSEED, TE_*); the engine reads none."""
        return {key: value for key, value in os.environ.items() if key == "PYTHONHASHSEED" or key.startswith("TE_")}

    def intact(self) -> bool:
        torch = sys.modules.get("torch")
        if self.patching or self.variables() != self.environ or (
                torch is not None and torch.get_default_dtype() is not torch.float32):     # torch's own default
            return False
        for name, before in self.seen.items():
            module = sys.modules.get(name)
            if module is None:
                return False
            now = self.bindings(module)
            if any(now.get(key, before) is not value and not rewrapped(now.get(key, before), value)
                   for key, value in before.items()):
                return False
        return True


def _replay_child(blob, connection):
    start = time.perf_counter()
    found = call(blob)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20    # KiB on Linux
    connection.send((found, round(time.perf_counter() - start, 3), round(peak, 2)))
    connection.close()


def replay(calls: dict[str, tuple[bytes, float, float]], jobs: int, budget_gib: float, env: dict,
           root: Path = REPO) -> dict:
    """key -> (digest, seconds, peak GiB) of each pickled call (``calls``: key -> (blob, expected seconds, expected
    peak GiB)), each in its own fork of a server that imported the engine of the checkout ``root``; at most ``jobs`` at
    once, and their expected peaks within ``budget_gib`` (a call above it runs alone). ``env``: the variables the server
    runs under."""
    saved = dict(os.environ)
    os.environ.update(env | {"PYTHONPATH": str(root)})
    try:
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload([module for module, _ in BOUNDARIES])
        pending = sorted(calls, key=lambda key: -calls[key][1])
        running, results = {}, {}
        while pending or running:
            used = sum(calls[key][2] for key in running)
            for key in list(pending):
                if len(running) >= jobs:
                    break
                if running and used + calls[key][2] > budget_gib:
                    continue
                receive, send = context.Pipe(duplex=False)
                process = context.Process(target=_replay_child, args=(calls[key][0], send))
                process.start()
                send.close()
                running[key] = (process, receive)
                used += calls[key][2]
                pending.remove(key)
            ready = multiprocessing.connection.wait([receive for _, receive in running.values()]
                                                    + [process.sentinel for process, _ in running.values()])
            for key, (process, receive) in list(running.items()):
                if receive in ready or process.sentinel in ready:
                    try:
                        results[key] = receive.recv() if receive.poll() else (UNKNOWN, 0.0, 0.0)
                    except EOFError:
                        results[key] = (UNKNOWN, 0.0, 0.0)
                    process.join()
                    del running[key]
        return results
    finally:
        os.environ.clear()
        os.environ.update(saved)
