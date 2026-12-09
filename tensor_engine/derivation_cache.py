"""The persistent derivation cache: a derivation is reused only when nothing it depends on changed.

The key is the inputs' fingerprint (`fingerprint.Fingerprint`: the function, its bound arguments and the engine
``ContextVar`` values set around it). A key holds several entries, one per environment that derived it, each a manifest
(`manifest`) of everything the derive read, a memo filled earlier in the process included (memoised callees reached by
name, earlier file and environment reads held in a ledger, which may make it larger than a fresh process's: a miss,
never a wrong hit); a hit needs one entry whose manifest matches in full. A hit replays the derive's changes to its
inputs and decodes the stored derivation (`encoding`) sharing the caller's objects: the derivation a fresh derive
returns, up to which equal immutable parts are one object (`encoding.canonical`). Only a derive that returned is
stored, and only after the hit path has been replayed on a decoded copy of the inputs.

Off paths are stated (`warnings`, once per reason): the cache is off where `manifest.off_reason` says so or
``TE_DERIVATION_CACHE=off``; an input or read with no content (`Unhashable`), an output outside the type table
(`Unencodable`), a derive that rebinds an engine global, leaves an engine ``ContextVar`` set or writes into one not
declared `fingerprint.replayed`, or an unwritable store is derived and not stored; a derive something watches execute (a
trace function, a monitoring tool) runs uncached; a corrupt entry, an unreadable store or an unreachable shared store
(`share`) is skipped; a derive while another thread records one runs uncached (that thread's recording may then hold
this one's reads too: more misses, never a wrong hit)."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import inspect
import json
import os
import sys
import tempfile
import threading
import types
import warnings

from . import manifest as recorded
from .encoding import Unencodable, apply, changes, decode, encode, snapshot
from .fingerprint import _MEMOS, REPLAYED, Fingerprint, Unhashable, memo, reference

ENGINE = __name__.rsplit(".", 1)[0]
_MAGIC = b"tensor-engine derivation 1\n"
_STATED: set[str] = memo(set())     # reasons warned of in this process
_SHARED: list = memo([])            # the shared store, once `share` installs it
_LOCK = threading.RLock()           # one recording at a time; a derive nested in this thread's holds it


def location() -> str | None:
    """The local store's directory (``TE_DERIVATION_CACHE``: a path, or ``off``); None when off."""
    chosen = os.environ.get("TE_DERIVATION_CACHE", "")
    if chosen == "off":
        return None
    if chosen:
        return os.path.abspath(chosen)
    home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(home, "tensor-engine", "derivations")


def _state(reason: str) -> str:
    if reason not in _STATED:
        _STATED.add(reason)
        warnings.warn(f"derivation cache: {reason}", RuntimeWarning, stacklevel=4)
    return reason


class Store:
    """Entries on disk: ``<root>/<key>/<entry digest>``, each `pack`ed."""

    def __init__(self, root: str):
        self.root = root

    @contextlib.contextmanager
    def digests(self):
        """`manifest.FILE_DIGESTS` loaded from and saved to the store (merged with other processes' writes)."""
        path = os.path.join(self.root, "file digests.json")
        known = len(recorded.FILE_DIGESTS)
        recorded.FILE_DIGESTS.update(self._file_digests(path) | recorded.FILE_DIGESTS)
        try:
            yield
        finally:
            if len(recorded.FILE_DIGESTS) != known:
                try:
                    self._write(path, json.dumps(self._file_digests(path) | recorded.FILE_DIGESTS).encode())
                except OSError as error:
                    _state(f"{path} is not saved: {error}")

    @staticmethod
    def _file_digests(path: str) -> dict:
        """The saved digests; none (stated, then overwritten) where the file is unreadable."""
        try:
            with open(path, "rb") as f:
                return {str(k): (str(digest), int(at)) for k, (digest, at) in json.loads(f.read()).items()}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, AttributeError) as error:
            _state(f"{path} is unreadable ({error}): files are hashed afresh")
            return {}

    def _write(self, path: str, data: bytes) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".")     # outside the key folders `entries` lists
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def entries(self, key: str) -> list[tuple[str, bytes]]:
        """Each entry's (path, bytes)."""
        folder = os.path.join(self.root, key)
        found = []
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            try:
                with open(os.path.join(folder, name), "rb") as f:
                    found.append((os.path.join(folder, name), f.read()))
            except FileNotFoundError:       # removed since the listing
                continue
        return found

    def put(self, key: str, data: bytes) -> None:
        self._write(os.path.join(self.root, key, hashlib.sha256(data).hexdigest()), data)


def intact(path: str, data: bytes) -> bytes:
    """A local entry's bytes, which its file name is the digest of."""
    if hashlib.sha256(data).hexdigest() != os.path.basename(path):
        raise RuntimeError(f"derivation cache: entry {path} is not its digest")
    return data


def pack(header: dict, patch: bytes, output: bytes) -> bytes:
    """An entry: a header (JSON: manifest, inputs digest, patch size) and two encodings (the inputs' changes, the
    derivation)."""
    head = json.dumps(header | {"patch": len(patch)}, sort_keys=True).encode()
    return _MAGIC + len(head).to_bytes(8, "little") + head + patch + output


def unpack(data: bytes) -> tuple[dict, bytes, bytes]:
    if not data.startswith(_MAGIC):
        raise RuntimeError("derivation cache: an entry is not one")
    body = data[len(_MAGIC):]
    size = int.from_bytes(body[:8], "little")
    header = json.loads(body[8:8 + size])
    rest = body[8 + size:]
    return header, rest[:header["patch"]], rest[header["patch"]:]


def share(store) -> None:
    """Read entries from ``store`` too, after the local store (``entries(key)``: (where, raw) pairs; ``verify(key,
    where, raw)``: the `pack` bytes, or ValueError; ``put(key, data)``); None stops. Opt-in: even a key identifies the
    model. A shared hit is copied locally; a stored entry is offered to it (it writes only where it holds the signing
    key)."""
    _SHARED[:] = [] if store is None else [store]


def _globals() -> dict:
    """Each engine module's and engine class's bindings, and each engine ``ContextVar``'s value (a memo it holds
    left out), by identity."""
    found = {}
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] != ENGINE or not isinstance(module, types.ModuleType):
            continue
        for key, value in list(vars(module).items()):
            found[f"{name}.{key}"] = id(value)
            if type(value) is contextvars.ContextVar and id(held := value.get(None)) not in _MEMOS:
                found[f"{name}.{key}()"] = id(held)
            elif isinstance(value, type) and value.__module__ == name:
                found.update((f"{name}.{key}.{k}", id(v)) for k, v in list(vars(value).items()))
    return found


def _set_vars():
    """(name, variable, value) of each engine module's ``ContextVar`` set in this context, a memo value left out."""
    context = contextvars.copy_context()
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == ENGINE and isinstance(module, types.ModuleType):
            for key, var in list(vars(module).items()):
                if type(var) is contextvars.ContextVar and var in context and id(context[var]) not in _MEMOS:
                    yield f"{name}.{key}", var, context[var]


def _ambient() -> tuple:
    """The set engine ``ContextVar`` values by name (`_set_vars`): a derive reads them, and writes into them (a
    `fingerprint.replayed` log), as it does its arguments."""
    return tuple(sorted(((name, value) for name, _, value in _set_vars()), key=lambda entry: entry[0]))


def _watcher() -> str | None:
    """What watches the derive execute at the call (a hit would skip it): a trace or profile function, another
    monitoring tool."""
    found = [f"a {kind} function" for kind, get in (("trace", sys.gettrace), ("profile", sys.getprofile))
             if get() is not None]
    found += [f"the sys.monitoring tool {name!r}" for name in map(sys.monitoring.get_tool, range(6))
              if name not in (None, recorded.TOOL)]
    return ", ".join(found) or None


def keyed(function, *args, **kwargs) -> tuple:
    """What a call is keyed on: the function, its bound arguments, the engine ``ContextVar`` values set (`_ambient`)."""
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    return reference(function), tuple(bound.arguments.items()), _ambient()


def call(function, *args, **kwargs):
    """``function(*args, **kwargs)`` (an engine derive), through the cache; see the module docstring."""
    return run(function, *args, **kwargs)[0]


def run(function, *args, **kwargs) -> tuple[object, str]:
    """`call`'s result and what the cache did: ``hit``, ``shared hit``, ``stored`` (after the misses it names),
    ``nested`` (run inside a recorded derive, which records it), or why it was off or stored nothing (also stated as a
    warning)."""
    if not _LOCK.acquire(blocking=False):
        return function(*args, **kwargs), _state("not cached: another thread is deriving through the cache")
    try:
        if recorded.active():       # inside a recorded derive (this thread's): recorded with it
            return function(*args, **kwargs), "nested"
        return _cached(function, args, kwargs)
    finally:
        _LOCK.release()


def _cached(function, args: tuple, kwargs: dict) -> tuple[object, str]:
    root = location()
    reason = recorded.off_reason() if root is not None else "TE_DERIVATION_CACHE=off"
    if reason is not None:
        return function(*args, **kwargs), _state(f"off: {reason}")
    if (watcher := _watcher()) is not None:
        return function(*args, **kwargs), _state(f"not cached: {watcher} watches the derive")
    inputs = keyed(function, *args, **kwargs)
    try:
        pre = Fingerprint().add(inputs)
    except Unhashable as error:
        return function(*args, **kwargs), _state(f"not cached, the inputs have no content: {error}")
    store = Store(root)
    with store.digests():
        return _run(store, inputs, pre, function, args, kwargs)


def _run(store: Store, inputs: tuple, pre: Fingerprint, function, args: tuple, kwargs: dict) -> tuple[object, str]:
    key, missed = pre.digest().hex(), []
    for where, raw, shared in _candidates(store, key):
        try:
            data = intact(where, raw) if shared is None else shared.verify(key, where, raw)
            header, patch, output = unpack(data)
            stale = recorded.stale(header["manifest"])
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
            missed.append(_state(f"entry {where} skipped, it is corrupt: {error}"))
            if shared is None:
                with contextlib.suppress(OSError):
                    os.remove(where)
            continue
        if stale is None:
            if shared is not None:
                _put(store, key, data)
            return _replay(inputs, pre, header, patch, output), "hit" if shared is None else "shared hit"
        missed.append(stale)
    try:
        before, pristine = snapshot(pre), encode(inputs, Fingerprint())
        logs = [(name, walk, snapshot(walk)) for name, var, value in _set_vars() if var not in REPLAYED
                for walk in [Fingerprint().add(value)]]
    except Unencodable as error:
        return function(*args, **kwargs), _state(f"not stored, the inputs are outside the type table: {error}")
    bindings = _globals()
    with recorded.recording() as recorder:
        result = function(*args, **kwargs)
    try:
        data = pack(*_entry(recorder, inputs, pre, before, pristine, bindings, logs, result))
    except (Unhashable, Unencodable) as error:
        return result, _state(f"not stored: {error}")
    unwritten = _put(store, key, data)
    for shared in _SHARED:
        try:
            shared.put(key, data)
        except OSError as error:
            _state(f"the shared store is unreachable: {error}")
    return result, unwritten or "stored" + "".join(f"; missed: {m}" for m in missed)


def _put(store: Store, key: str, data: bytes) -> str | None:
    """Why the local store could not take the entry (stated), else None."""
    try:
        store.put(key, data)
    except OSError as error:
        return _state(f"not stored, the local store is unwritable: {error}")
    return None


def _candidates(store: Store, key: str):
    """(where, raw entry, the shared store it came from or None): the local store's, then the shared ones'."""
    try:
        local = store.entries(key)
    except OSError as error:
        local = []
        _state(f"the local store is unreadable: {error}")
    yield from ((where, raw, None) for where, raw in local)
    for shared in _SHARED:
        try:
            found = shared.entries(key)
        except OSError as error:
            _state(f"the shared store is unreachable: {error}")
            continue
        yield from ((where, raw, shared) for where, raw in found)


def _entry(recorder, inputs, pre: Fingerprint, before: dict, pristine: bytes, bindings: dict, logs: list, result):
    """The stored form of a derive that returned ``result``, after replaying its hit on a decoded copy."""
    moved = sorted(k for k, v in _globals().items() if bindings.get(k, v) != v)
    if moved:
        raise Unhashable(f"the derive rebound an engine global or left a ContextVar set: {moved[0]}")
    written = next((name for name, walk, was in logs if changes(walk, was)), None)
    if written is not None:
        raise Unhashable(f"the derive wrote into {written}, not declared `fingerprint.replayed`")
    post = Fingerprint().add(inputs)
    patch = encode(changes(pre, before), pre)
    output = encode(result, post)
    m = recorded.manifest(recorder, post, Fingerprint().add(result).classes)
    header = {"manifest": m, "inputs": post.digest().hex()}
    copy = decode(pristine, Fingerprint())
    walked = Fingerprint().add(copy)
    if walked.digest() != pre.digest() or _replay(copy, walked, header, patch, output, check=output) is None:
        raise Unencodable("a decoded copy of the inputs does not replay the derive")
    return header, patch, output


def _replay(inputs, pre: Fingerprint, header: dict, patch: bytes, output: bytes, check: bytes | None = None):
    """A hit: the inputs changed as the derive changed them, and the derivation decoded against them. With ``check``
    (the derivation's encoding), None unless the replay re-encodes to it."""
    apply(pre, decode(patch, pre))
    post = Fingerprint().add(inputs)
    if post.digest().hex() != header["inputs"]:
        if check is not None:
            return None
        raise RuntimeError("derivation cache: a stored derive's changes to its inputs did not replay")
    result = decode(output, post)
    if check is not None and encode(result, post) != check:
        return None
    return result
