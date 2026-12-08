"""The derivation cache's acceptance-gate plants (`tensor_engine.manifest`): each changes one thing a recorded derive
depends on, beside a clean case that matches. A manifest is recorded here, in this process, from a real derive; a
changed file or library is a copy of the real one, relocated in the manifest so the repository is never touched."""
from __future__ import annotations

import ctypes
import functools
import io
import os
import shutil
import tempfile
from unittest import mock

from tensor_engine import derive_for, exponents, manifest
from tensor_engine.fingerprint import Fingerprint
from tensor_engine.model_zoo.models import mlp
from tests.derivation_grid import OPTIMIZERS
from tests.plants import Plant

ENGINE_ROOT = os.path.dirname(manifest.ENGINE_DIR)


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


def _core_library(change: bool) -> str | None:
    """The compiled Lean core, rebuilt."""
    core = next(path for path in manifest._mapped() if os.path.basename(path).startswith("libtecore"))
    return _relocated("libraries", core, change)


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


def _seed(change: bool) -> str | None:
    m = _clean()
    with mock.patch.dict(os.environ, {"PYTHONHASHSEED": "1" if change else os.environ["PYTHONHASHSEED"]}):
        return manifest.stale(m)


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
    """An engine ``ContextVar`` the derive left set to a value with no content (a C object)."""
    token = []
    try:
        return _recorded(lambda: token.append(exponents._MESSAGE.set(io.BytesIO() if change else False)))
    finally:
        exponents._MESSAGE.reset(token[0])


def _unreadable_maps(change: bool) -> str | None:
    with mock.patch.object(manifest, "MAPS", "/proc/self/no-such-maps" if change else manifest.MAPS):
        return manifest.off_reason()


def _unpinned_seed(change: bool) -> str | None:
    with mock.patch.dict(os.environ, {"PYTHONHASHSEED": "random" if change else os.environ["PYTHONHASHSEED"]}):
        return manifest.off_reason()


def _gate(check) -> Plant:
    return Plant(lambda: check(True), lambda: check(False))


PLANTS = {
    "tensor_engine.manifest:stale": tuple(map(_gate, (
        _data_file, _core_library, _environ, _seed, _blas_threads, functools.partial(_native, "MKL_CBWR"),
        functools.partial(_native, "OPENBLAS_CORETYPE")))),
    "tensor_engine.manifest:off_reason": (_gate(_unreadable_maps), _gate(_unpinned_seed)),
    "tensor_engine.manifest:_deep": Plant(lambda: _unhashable(True), lambda: _unhashable(False),
                                          raises=manifest.Unhashable),
}
