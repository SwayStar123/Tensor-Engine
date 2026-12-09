"""The derivation cache's plants (`tensor_engine.manifest`, `derivation_cache`, `encoding`, `fingerprint`). The
acceptance gate's each change one thing a recorded derive depends on, beside a clean case that matches: a manifest is
recorded here, in this process, from a real derive; a changed file or library is a copy of the real one, relocated in
the manifest so the repository is never touched. The rest refuse a real input (a corrupt store entry, an unknown tag,
a numpy array of objects, a replaced mapped library) beside the same call on a valid one."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import importlib.util
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import types
from contextvars import ContextVar
from unittest import mock

import _ctypes
import numpy

from tensor_engine.activations import Float32Contraction
from tensor_engine import derivation_cache, derive_for, encoding, exponents, fingerprint, manifest, solve
from tensor_engine.encoding import Unencodable, changes, decode, encode, snapshot
from tensor_engine.fingerprint import Fingerprint, Unhashable
from tensor_engine.model_zoo.models import mlp
from tests.derivation_grid import OPTIMIZERS
from tests.plants import Plant, guards

ENGINE_ROOT = os.path.dirname(manifest.ENGINE_DIR)
_IN_FORCE = "1" if sys.flags.hash_randomization else "0"      # a seed agreeing with the one in force


def _recorded(after=None) -> dict:
    """The manifest of ``derive_for(mlp(), adam)``; ``after()`` runs once the derive returned, before the manifest is
    taken (a value it leaves behind is read as the derive left it)."""
    graph, optimizer = mlp(), OPTIMIZERS["adam"]
    with manifest.recording() as recorder:
        result = derive_for(graph, optimizer)
    if after is not None:
        after()
    return manifest.manifest(recorder, Fingerprint().add((graph, optimizer)), Fingerprint().add(result).classes)


@functools.cache
def _clean() -> dict:
    return _recorded()


def _relocated(channel: str, path: str, change: bool) -> str | None:
    """`manifest.stale` of the clean manifest with its ``channel`` entry for ``path`` (under the engine root or the
    interpreter prefix) moved to a copy of the file, which ``change`` alters (a rebuilt binary, an edited data file)."""
    m = _clean()
    key = manifest.portable(path)
    assert key in m[channel], f"the derive recorded no {channel} entry {key}"
    with tempfile.TemporaryDirectory() as folder:
        copy = os.path.join(folder, os.path.basename(path))
        shutil.copyfile(path, copy)
        if change:
            with open(copy + ".new", "wb") as f:
                f.write(open(copy, "rb").read() + b"\0")
            os.replace(copy + ".new", copy)
        moved = dict(m, **{channel: {copy if k == key else k: v for k, v in m[channel].items()}})
        return manifest.stale(moved)


def _data_file(change: bool) -> str | None:
    """A data file under ``tensor_engine/`` read on the derive path (here, read after the derive in its recording)."""
    fd, path = tempfile.mkstemp(dir=manifest.ENGINE_DIR, prefix="_plant_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write('{"rows": 1}')
        graph, optimizer = mlp(), OPTIMIZERS["adam"]
        with manifest.recording() as recorder:
            result = derive_for(graph, optimizer)
            open(path).read()
        m = manifest.manifest(recorder, Fingerprint().add((graph, optimizer)), Fingerprint().add(result).classes)
        if change:
            with open(path, "w") as f:
                f.write('{"rows": 2}')
        return manifest.stale(m)
    finally:
        os.remove(path)


def _rebuilt_library(change: bool) -> str | None:
    """A mapped library rebuilt (the compiled core, HiGHS), on a stand-in every derive maps: numpy's core extension."""
    return _relocated("libraries", os.path.realpath(numpy._core._multiarray_umath.__file__), change)


# the review's probes: code outside the engine reached past the name closure, each memoised and warmed before the
# recording (a warm process), one line of it edited after
_SYNTH = {
    "synth_a": "import functools\n\n\n@functools.cache\ndef helper_x():\n    return 6\n",
    "synth_d": "def g():\n    return h()\n\n\ndef h():\n    return 6\n",
    "synth_r": "class K:\n    def value(self):\n        return 6\n\n\nREGISTRY = {'k': K}\ndel K\n",
    "synth_main": "import functools\nimport synth_a, synth_d, synth_r\n\n\n@functools.cache\ndef derive():\n"
                  "    return getattr(synth_a, 'helper_' + 'x')(), synth_d.g(), synth_r.REGISTRY['k']().value()\n",
}
_PROBES = {     # probe -> (module, line, edited line)
    "P1 callee reached by a built name": ("synth_a", "    return 6", "    return 12"),
    "P2 memoised caller's callee": ("synth_d", "    return h()", "    return h() * 2"),
    "P2b callee's callee": ("synth_d", "    return 6", "    return 11"),
    "P6 class held only in a registry": ("synth_r", "        return 6", "        return 12"),
}


def _synth(probe: str, change: bool) -> str | None:
    """`manifest.stale` of a warm derive of the synth modules, with ``probe``'s line edited."""
    with tempfile.TemporaryDirectory() as folder:
        for name, source in _SYNTH.items():
            with open(os.path.join(folder, f"{name}.py"), "w") as f:
                f.write(source)
        sys.path.insert(0, folder)
        try:
            main = importlib.import_module("synth_main")
            main.derive()
            with manifest.recording() as recorder:
                result = main.derive()
            m = manifest.manifest(recorder, Fingerprint(), Fingerprint().add(result).classes)
            module, line, edited = _PROBES[probe]
            if change:
                path = os.path.join(folder, f"{module}.py")
                with open(path, "w") as f:
                    f.write(_SYNTH[module].replace(line, edited, 1))
            return manifest.stale(m)
        finally:
            sys.path.remove(folder)
            for name in _SYNTH:
                sys.modules.pop(name, None)


def _ledger(read: str, change: bool) -> str | None:
    """A ``file`` or ``environ`` read engine code made outside a recording before the derive (as filling a memo the
    derive then uses), changed after."""
    with tempfile.TemporaryDirectory() as folder:
        path, key = os.path.join(folder, "data.json"), "TE_PLANT_LEDGER"
        with open(path, "w") as f:
            f.write("1")
        scope = {"__name__": f"{manifest.ENGINE}._plant", "os": os}
        exec("def read(path, key):\n    open(path).read()\n    os.environ.get(key)\n", scope)
        try:
            scope["read"](path, key)
            m = _recorded()
            with mock.patch.dict(os.environ, {key: "changed"} if change and read == "environ" else {}):
                if change and read == "file":
                    with open(path, "w") as f:
                        f.write("22")
                return manifest.stale(m)
        finally:
            manifest.LEDGER.read.pop(os.path.abspath(path), None)
            manifest.LEDGER.environ.pop(key, None)


def _environ(change: bool) -> str | None:
    """An ``os.environ`` key read on the derive path (`core.request`'s ``TE_CORE_LOG``, read in its recording)."""
    graph, optimizer = mlp(), OPTIMIZERS["adam"]
    with manifest.recording() as recorder:
        result = derive_for(graph, optimizer)
        os.environ.get("TE_CORE_LOG")
    m = manifest.manifest(recorder, Fingerprint().add((graph, optimizer)), Fingerprint().add(result).classes)
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, (
            {"TE_CORE_LOG": os.path.join(folder, "log")} if change else {})):
        return manifest.stale(m)


def _default(change: bool) -> str | None:
    """An engine ``ContextVar`` the derive read unset (`solve.probing`), its default edited."""
    m = _clean()
    with mock.patch.object(solve, "probing", ContextVar("probing", default=change)):
        return manifest.stale(m)


def _seed(change: bool) -> str | None:
    m = _clean()
    with mock.patch.dict(os.environ, {"PYTHONHASHSEED": "1" if change else os.environ.get("PYTHONHASHSEED", "")}):
        return manifest.stale(m)


def _seed_in_force(change: bool) -> str | None:
    """A manifest recorded where ``PYTHONHASHSEED`` read as here but another seed was in force (set after start)."""
    m = _clean()
    other = subprocess.run([sys.executable, "-c", "print(repr(hash('tensor-engine')))"], capture_output=True,
                           text=True, env=os.environ | {"PYTHONHASHSEED": "1"}, check=True).stdout.strip()
    platform = dict(m["platform"], **{"string hash": other} if change else {})
    return manifest.stale(dict(m, platform=platform))


def _native(variable: str, change: bool) -> str | None:
    """A variable a native library reads past ``os.environ`` (MKL's reproducibility mode, OpenBLAS's core type)."""
    m = _clean()
    with mock.patch.dict(os.environ, {variable: "SSE4_2"} if change else {}):
        return manifest.stale(m)


def _blas_threads(change: bool) -> str | None:
    """The BLAS thread count numpy's OpenBLAS runs with."""
    m = _clean()
    path = next(p for p in manifest._mapped() if "openblas" in os.path.basename(p) and "numpy" in p)
    library = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
    get, put = library.scipy_openblas_get_num_threads64_, library.scipy_openblas_set_num_threads64_
    before = get()
    put(ctypes.c_int(1 if before != 1 else 2) if change else ctypes.c_int(before))
    try:
        return manifest.stale(m)
    finally:
        put(ctypes.c_int(before))


def _unhashable(change: bool) -> dict:
    """An engine global the derive read, left holding a value with no content (a C object)."""
    with contextlib.ExitStack() as stack:
        return _recorded(lambda: change and stack.enter_context(mock.patch.object(exponents, "_MESSAGE", io.BytesIO())))


def _unreadable_maps(change: bool) -> str | None:
    with (mock.patch.object(manifest, "MAPS", "/proc/self/no-such-maps" if change else manifest.MAPS),
          mock.patch.dict(os.environ, {"PYTHONHASHSEED": _IN_FORCE})):
        return manifest.off_reason()


def _unpinned_seed(change: bool) -> str | None:
    with mock.patch.dict(os.environ, {"PYTHONHASHSEED": "random" if change else _IN_FORCE}):
        return manifest.off_reason()


def _seed_set_late(change: bool) -> str | None:
    """``PYTHONHASHSEED`` naming randomization off where it is on, or on where it is off."""
    with mock.patch.dict(os.environ, {"PYTHONHASHSEED": ("1" if _IN_FORCE == "0" else "0") if change else _IN_FORCE}):
        return manifest.off_reason()


def _gate(check) -> Plant:
    return Plant(lambda: check(True), lambda: check(False))


# ---------------------------------------------------------------------------------------------------------------------
# the store, the encoding, the fingerprint
# ---------------------------------------------------------------------------------------------------------------------

def _stored(how: str | None) -> list:
    """The entries of a store holding one entry, damaged ``how``: renamed (its name no longer its digest) or junk (a
    file without the magic, named by its digest)."""
    with tempfile.TemporaryDirectory() as root:
        store = derivation_cache.Store(root)
        store.put("k", derivation_cache.pack({}, b"", b""))
        folder = os.path.join(root, "k")
        (name,) = os.listdir(folder)
        if how == "renamed":
            os.rename(os.path.join(folder, name), os.path.join(folder, "0" * 64))
        elif how == "junk":
            os.remove(os.path.join(folder, name))
            junk = b"not an entry"
            with open(os.path.join(folder, hashlib.sha256(junk).hexdigest()), "wb") as f:
                f.write(junk)
        return [derivation_cache.unpack(derivation_cache.intact(*entry)) for entry in store.entries("k")]


def _put(unwritable: bool) -> str | None:
    """`derivation_cache._put` into a store whose directory is a file when ``unwritable``."""
    with tempfile.TemporaryDirectory() as folder:
        root = os.path.join(folder, "store")
        if unwritable:
            open(root, "w").close()
        return derivation_cache._put(derivation_cache.Store(root), "k", derivation_cache.pack({}, b"", b""))


def _entered(how: str | None) -> tuple:
    """`derivation_cache._entry` of a derive of ``inputs`` returning a dict, with an engine global ``moved``, the
    inputs' pristine encoding ``forged`` (of other inputs), or a log not declared replayed ``written``."""
    inputs = (None, (("x", [1, 2]),))
    pre = Fingerprint().add(inputs)
    pristine = encode((None, (("x", [3]),)) if how == "forged" else inputs, Fingerprint())
    bindings = derivation_cache._globals()
    if how == "moved":
        bindings["tensor_engine.derivation_cache.ENGINE"] = 0
    log = []
    logs = [("a log", walk := Fingerprint().add(log), snapshot(walk))]
    if how == "written":
        log.append(id(log))
    return derivation_cache._entry(manifest.Recorder(), inputs, pre, snapshot(pre), pristine, bindings, logs,
                                   {"y": 1})


def _replayed(forged: bool) -> dict:
    """`derivation_cache._replay` of a derive that changed nothing, against a header whose inputs digest is wrong
    when ``forged``."""
    inputs = [1, 2]
    pre = Fingerprint().add(inputs)
    header = {"inputs": "0" * 64 if forged else pre.digest().hex()}
    return derivation_cache._replay(inputs, pre, header, encode(changes(pre, snapshot(pre)), pre),
                                    encode({"y": 1}, pre))


def _engine_class(name: str, **members) -> type:
    """A class that names an engine module and ``name`` there: not the engine's own."""
    return type(name, (), {"__module__": "tensor_engine.derivation_cache"} | members)


class _Foreign:
    pass


class _Held(property):      # a C base's state no fingerprint reads
    pass


_VALID = (["a", 1], {"k": 1.5}, derivation_cache.Store)
_SELF_HOLDING = ([],)
_SELF_HOLDING[0].append(_SELF_HOLDING)


def _written(value) -> bytes:
    return encode(value, Fingerprint())


def _memo_written() -> bytes:
    """A memo that is not a container (the memo is dropped again)."""
    held = fingerprint.memo(types.SimpleNamespace())
    try:
        return _written(held)
    finally:
        del fingerprint._MEMOS[id(held)]


def _write_plant(fault) -> Plant:
    return Plant(fault, lambda: _written(_VALID), raises=Unencodable)


@contextlib.contextmanager
def _mapped_copy():
    """A copy of a small shared object, loaded: its path and the inode its mapping holds."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.realpath(os.path.join(folder, "copy.so"))
        shutil.copyfile(importlib.util.find_spec("zlib").origin, path)
        library = ctypes.CDLL(path)
        try:
            yield path, manifest._mapped()[path]
        finally:
            _ctypes.dlclose(library._handle)


def _library(how: str | None) -> str:
    """`manifest.library_digest` of a mapped copy, ``replaced`` or ``deleted`` on disk since."""
    with _mapped_copy() as (path, inode):
        if how == "replaced":
            shutil.copyfile(path, path + ".new")
            os.replace(path + ".new", path)
        elif how == "deleted":
            os.remove(path)
            path = next(mapped for mapped in manifest._mapped() if mapped.startswith(path))
        return manifest.library_digest(path, inode)


def _file(how: str | None) -> str:
    """`manifest.file_digest` of a file, a path through it (not a directory), or a socket (not readable)."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "file")
        if how == "socket":
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind(path)
                return manifest.file_digest(path)
        with open(path, "w") as f:
            f.write("content")
        return manifest.file_digest(os.path.join(path, "inside") if how == "through" else path)


def _tools(taken: bool) -> int:
    """`manifest._tool` with every tool id it may use held by another tool (released again) when ``taken``."""
    held = []
    try:
        if taken:
            for tool in manifest._TOOLS:
                if sys.monitoring.get_tool(tool) == manifest.TOOL:
                    sys.monitoring.free_tool_id(tool)
                if sys.monitoring.get_tool(tool) is None:
                    sys.monitoring.use_tool_id(tool, "plant")
                    held.append(tool)
        return manifest._tool()
    finally:
        for tool in held:
            sys.monitoring.free_tool_id(tool)


def _watched(how: str | None) -> str | None:
    """`derivation_cache._watcher` with a ``profile`` function set or a ``tool`` registered (both cleared again)."""
    tool, profile = next((t for t in range(6) if sys.monitoring.get_tool(t) is None), None), sys.getprofile()
    if how == "tool":
        if tool is None:
            raise RuntimeError("every sys.monitoring tool id is in use: no watcher can be planted")
        sys.monitoring.use_tool_id(tool, "planted watcher")
    elif how == "profile":
        sys.setprofile(lambda *_: None)
    try:
        return derivation_cache._watcher()
    finally:
        if how == "tool":
            sys.monitoring.free_tool_id(tool)
        sys.setprofile(profile)


def _nested(change: bool) -> None:
    with manifest.recording():
        if change:
            with manifest.recording():
                pass


def _recorder(how: str | None) -> dict:
    """`manifest.manifest` of a recorder that ``broken`` or read a file it ``wrote``."""
    recorder = manifest.Recorder()
    if how == "broken":
        recorder.broken = "a file descriptor was opened (its file is unknown)"
    elif how == "wrote":
        recorder.read[__file__] = recorder.written[__file__] = None
    return manifest.manifest(recorder, Fingerprint(), {})


def _owners(code) -> list:
    return manifest._generated_owners([code])


def _compiled_outside_a_class():
    scope: dict = {}
    exec("def f(): pass", scope)
    return scope["f"].__code__


PLANTS = {
    "tensor_engine.manifest:stale": tuple(map(_gate, (
        _data_file, _rebuilt_library, _environ, _default, _seed, _seed_in_force, _blas_threads,
        *(functools.partial(_synth, probe) for probe in _PROBES),
        functools.partial(_ledger, "file"), functools.partial(_ledger, "environ"),
        functools.partial(_native, "MKL_CBWR"),
        functools.partial(_native, "OPENBLAS_CORETYPE")))),
    "tensor_engine.manifest:off_reason": (_gate(_unreadable_maps), _gate(_unpinned_seed), _gate(_seed_set_late)),
    "tensor_engine.manifest:_deep": Plant(lambda: _unhashable(True), lambda: _unhashable(False),
                                          raises=manifest.Unhashable),
    "tensor_engine.manifest:_stale": _gate(_seed),
    "tensor_engine.derivation_cache:intact": Plant(lambda: _stored("renamed"), lambda: _stored(None),
                                                   raises=RuntimeError),
    "tensor_engine.derivation_cache:_put": Plant(lambda: _put(True), lambda: _put(False)),
    "tensor_engine.derivation_cache:unpack": Plant(lambda: _stored("junk"), lambda: _stored(None),
                                                   raises=RuntimeError),
    "tensor_engine.derivation_cache:_entry": (
        Plant(lambda: _entered("moved"), lambda: _entered(None), raises=Unhashable),
        Plant(lambda: _entered("forged"), lambda: _entered(None), raises=Unencodable),
        Plant(lambda: _entered("written"), lambda: _entered(None), raises=Unhashable)),
    "tensor_engine.derivation_cache:_watcher": (
        Plant(lambda: _watched("profile"), lambda: _watched(None), fired=lambda found: "profile" in found,
              silent=lambda found: found is None or "profile" not in found),
        Plant(lambda: _watched("tool"), lambda: _watched(None), fired=lambda found: "planted watcher" in found,
              silent=lambda found: found is None or "planted watcher" not in found)),
    "tensor_engine.derivation_cache:_replay": Plant(lambda: _replayed(True), lambda: _replayed(False),
                                                    raises=RuntimeError),
    "tensor_engine.encoding:_Reader._value": Plant(lambda: decode(b"Z\x00", Fingerprint()),
                                                   lambda: decode(_written(_VALID), Fingerprint()),
                                                   raises=Unencodable),
    "tensor_engine.encoding:_Writer._one": tuple(map(_write_plant, (
        lambda: _written(object()), lambda: _written(_SELF_HOLDING), _memo_written, lambda: _written(_Foreign()),
        lambda: _written(_engine_class("Single", __reduce__=lambda self: "ENGINE")())))),
    "tensor_engine.encoding:_by_name": Plant(lambda: encoding._by_name(_engine_class("Store")),
                                             lambda: encoding._by_name(derivation_cache.Store), raises=Unencodable),
    "tensor_engine.encoding:_global": guards(
        encoding._global, ("tensor_engine.derivation_cache:Store",),
        [("os:path",), ("tensor_engine.derivation_cache:Nope",)], raises=Unencodable),
    "tensor_engine.encoding:_resolved": guards(
        encoding._resolved, ("tensor_engine.derivation_cache:Store",), [("tensor_engine.derivation_cache:ENGINE",)],
        raises=Unencodable),
    "tensor_engine.fingerprint:Fingerprint._numpy": Plant(
        lambda: Fingerprint().add(numpy.array([object()], dtype=object)), lambda: Fingerprint().add(numpy.zeros(2)),
        raises=Unhashable),
    "tensor_engine.fingerprint:instance_state": guards(
        fingerprint.instance_state, (_Foreign(), _Foreign),
        [(io.BytesIO(), io.BytesIO), (object(), object), (_Held(), _Held)], raises=Unhashable),
    "tensor_engine.manifest:_class_digest": guards(
        manifest._class_digest, (Fingerprint,), [(_engine_class("Nameless"),)], raises=Unhashable),
    "tensor_engine.manifest:_generated_owners": Plant(
        lambda: _owners(_compiled_outside_a_class()), lambda: _owners(Float32Contraction.__init__.__code__),
        raises=Unhashable),
    "tensor_engine.manifest:_manifest": (
        Plant(lambda: _recorder("broken"), lambda: _recorder(None), raises=Unhashable),
        Plant(lambda: _recorder("wrote"), lambda: _recorder(None), raises=Unhashable)),
    "tensor_engine.manifest:_tool": Plant(lambda: _tools(True), lambda: _tools(False), raises=RuntimeError),
    "tensor_engine.manifest:file_digest": (
        Plant(lambda: _file("through"), lambda: _file(None), raises=Unhashable),
        Plant(lambda: _file("socket"), lambda: _file(None), raises=Unhashable)),
    "tensor_engine.manifest:library_digest": (
        Plant(lambda: _library("deleted"), lambda: _library(None), raises=Unhashable),
        Plant(lambda: _library("replaced"), lambda: _library(None), raises=Unhashable)),
    "tensor_engine.manifest:recording": Plant(lambda: _nested(True), lambda: _nested(False), raises=RuntimeError),
}
NOT_CHECKS = {"tensor_engine.derivation_cache:location": "the store directory, or None when the cache is off"}
