"""`derive_for` with its derivations stored on disk (under `disk_cache.ROOT`: the run's shared temp root, or
``DISK_CACHE_ROOT``, which persists across runs; in the process without one). The key is the SHA-256 of the canonical form of
every argument (`tests.canonical`) and of every engine file, the interpreter and the installed packages
(`pristine.source_key`): an edit anywhere in the engine misses. A derivation is served or stored only while the engine
is as imported (`tests.pristine`), and stored only from a call that left its arguments and the engine as they were.
It is stored as a pickle whose references to the arguments (and to the engine's module-level objects) are persistent
ids, so a served derivation is a fresh copy that refers to the caller's arguments exactly where a fresh derivation
would; closures are pickled by value (their code, cells and defaults)."""
import functools
import hashlib
import inspect
import io
import marshal
import os
import pickle
import sys
import tempfile
import types

import filelock

from tensor_engine import solve

from tests import disk_cache, pristine
from tests.canonical import Unkeyable, canonical

_DERIVE_FOR = solve.derive_for          # bound at import, as `from tensor_engine import derive_for` binds it
_SIGNATURE = inspect.signature(_DERIVE_FOR)
_MEMORY: dict[str, bytes] = {}          # the entries, by key, when there is no disk store
_EMPTY = object()                       # an empty closure cell


def _function(code: bytes, module: str, name: str, cells: int) -> types.FunctionType:
    return types.FunctionType(marshal.loads(code), vars(sys.modules[module]), name, None,
                              tuple(types.CellType() for _ in range(cells)))


def _fill(function: types.FunctionType, state: tuple) -> None:
    function.__qualname__, function.__defaults__, function.__kwdefaults__, attributes, contents = state
    function.__dict__.update(attributes)
    for cell, value in zip(function.__closure__ or (), contents):
        if value is not _EMPTY:
            cell.cell_contents = value


def _contents(cell):
    try:
        return cell.cell_contents
    except ValueError:
        return _EMPTY


def _importable(function) -> bool:
    found = sys.modules.get(function.__module__)
    for part in function.__qualname__.split("."):
        found = getattr(found, part, None)
    return found is function


class _Pickler(pickle.Pickler):
    def __init__(self, file, arguments: list):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.arguments = {id(x): i for i, x in enumerate(arguments)}

    def persistent_id(self, obj):
        if obj is _EMPTY:
            return ("empty",)
        if id(obj) in self.arguments:
            return ("argument", self.arguments[id(obj)])
        name = pristine.engine_names.get(id(obj))
        return None if name is None else ("engine", name)

    def reducer_override(self, obj):
        if type(obj) is not types.FunctionType or _importable(obj):
            return NotImplemented
        if obj.__globals__ is not getattr(sys.modules.get(obj.__module__), "__dict__", None):
            raise pickle.PicklingError(f"{obj.__qualname__}'s globals are not its module's")
        closure = obj.__closure__ or ()
        state = (obj.__qualname__, obj.__defaults__, obj.__kwdefaults__, obj.__dict__, tuple(map(_contents, closure)))
        return _function, (marshal.dumps(obj.__code__), obj.__module__, obj.__name__, len(closure)), state, None, None, _fill


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, arguments: list):
        super().__init__(file)
        self.arguments = arguments

    def persistent_load(self, pid):
        if pid[0] == "empty":
            return _EMPTY
        if pid[0] == "argument":
            return self.arguments[pid[1]]
        module, attribute = pid[1].split(":")
        return vars(sys.modules[module])[attribute]


def _read(path) -> bytes | None:
    """The entry's body, or None when it is missing or does not match its checksum (it is then rebuilt)."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    body = data[32:]
    return body if hashlib.sha256(body).digest() == data[:32] else None


def _write(path, body: bytes) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "wb") as file:
        file.write(hashlib.sha256(body).digest() + body)
    os.replace(temp, path)


def _key(arguments: tuple) -> tuple[str, list]:
    return canonical(pristine.source_key(), *arguments, names=pristine.engine_names)


def _stored(key: str, arguments: tuple, derivation) -> bytes | None:
    """The pickled ``derivation``; None when the call had a side effect a hit would skip (on the engine or its
    arguments) or the derivation does not pickle."""
    if not pristine.holds():
        return None
    after, objects = _key(arguments)
    if after != key:
        return None
    buffer = io.BytesIO()
    try:
        _Pickler(buffer, objects).dump(derivation)
    except (pickle.PicklingError, TypeError, AttributeError):
        return None
    return buffer.getvalue()


def _body(key: str, arguments: tuple) -> tuple[bytes | None, object]:
    """The stored entry for ``key``, else (None, a fresh derivation, now stored): on disk, or in the process when there
    is no disk store."""
    if disk_cache.ROOT is None:
        if key in _MEMORY:
            return _MEMORY[key], None
        derivation = _DERIVE_FOR(*arguments)
        body = _stored(key, arguments, derivation)
        if body is not None:
            _MEMORY[key] = body
        return None, derivation
    folder = disk_cache.ROOT / "derivations"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{key}.pkl"
    body = _read(path)
    if body is not None:
        return body, None
    with filelock.FileLock(f"{path}.lock"):
        body = _read(path)          # another worker may have derived it while this one waited
        if body is not None:
            return body, None
        derivation = _DERIVE_FOR(*arguments)
        body = _stored(key, arguments, derivation)
        if body is not None:
            _write(path, body)
        return None, derivation


@functools.wraps(_DERIVE_FOR)
def derive_for(*args, **kwargs):
    bound = _SIGNATURE.bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = tuple(bound.arguments.values())
    if not pristine.holds():
        return _DERIVE_FOR(*arguments)
    try:
        key, objects = _key(arguments)
    except Unkeyable:
        return _DERIVE_FOR(*arguments)
    body, derivation = _body(key, arguments)
    return derivation if body is None else _Unpickler(io.BytesIO(body), objects).load()


def install() -> None:
    """Route the engine's `derive_for`, and every later import of it, here."""
    for module in pristine.engine_modules():
        for name, value in list(vars(module).items()):
            if value is _DERIVE_FOR:
                setattr(module, name, derive_for)
