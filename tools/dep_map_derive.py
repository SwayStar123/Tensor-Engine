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

A function a pickle cannot name (a lambda, a local function) is pickled as a `Placeholder` of its name: a replay that
calls one gives no digest, so its file is selected. Digests rest on a fixed PYTHONHASHSEED (a set pickles in its
iteration order).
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
UNKNOWN = "unknown"     # a replay's digest when it could not run the call as recorded


class PlaceholderCalled(Exception):
    pass


class Placeholder:
    """A function a pickle cannot name, by its name; calling it raises (`replay` then gives no digest)."""

    def __init__(self, module, qualname):
        self.module, self.qualname = module, qualname

    def __reduce__(self):
        return Placeholder, (self.module, self.qualname)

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
            return Placeholder, (getattr(obj, "__module__", None), obj.__qualname__)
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


def outcome_digest(raised: bool, value, args, kwargs) -> str | None:
    """The digest of a call's outcome: its result or exception, and the arguments as it left them."""
    data = encode((raised, value, args, kwargs))
    return None if data is None else hashlib.sha256(data).hexdigest()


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


class Pristine:
    """The engine's module and class bindings as imported and the suite's steering variables (`variables`): a call
    made after a test rebound or set one (a monkeypatch) is not a function of its input alone."""

    def __init__(self):
        self.seen: dict[str, dict] = {}
        self.environ = self.variables()
        self.pending = False    # an engine module was still being imported at the last note
        self.noting = False     # (a snapshot's own imports note nothing)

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
        """Each binding's identity, the module's class attributes' too, but the names its own code declares global
        (its state: a counter, a lazily bound import)."""
        found, managed = {}, own_globals(getattr(module, "__file__", None))
        for key, value in list(vars(module).items()):
            if key in managed:
                continue
            found[key] = id(value)
            if isinstance(value, type) and value.__module__ == module.__name__:
                found.update({(key, attribute): id(item) for attribute, item in list(vars(value).items())})
        return found

    @staticmethod
    def variables() -> dict:
        """The variables steering the suite (the map's `environment`: PYTHONHASHSEED, TE_*); the engine reads none."""
        return {key: value for key, value in os.environ.items() if key == "PYTHONHASHSEED" or key.startswith("TE_")}

    def intact(self) -> bool:
        if self.variables() != self.environ:
            return False
        for name, before in self.seen.items():
            module = sys.modules.get(name)
            if module is None:
                return False
            now = self.bindings(module)
            if any(now.get(key) != value for key, value in before.items()):
                return False
        return True


def _replay_child(blob, connection):
    start = time.perf_counter()
    found = call(blob)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20    # KiB on Linux
    connection.send((found, round(time.perf_counter() - start, 3), round(peak, 2)))
    connection.close()


def replay(calls: dict[str, tuple[bytes, float, float]], jobs: int, budget_gib: float, env: dict) -> dict:
    """key -> (digest, seconds, peak GiB) of each pickled call (``calls``: key -> (blob, expected seconds, expected
    peak GiB)), each in its own fork of a server that imported the engine; at most ``jobs`` at once, and their expected
    peaks within ``budget_gib`` (a call above it runs alone). ``env``: the variables the server runs under."""
    saved = dict(os.environ)
    os.environ.update(env)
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
