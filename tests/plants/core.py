"""Plants of `tensor_engine.core`: a library that does not load or initialise, a refused request, an unknown side."""
from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tensor_engine import core
from tensor_engine.core import CoreError
from tests.plants import Plant


def _loaded(path: Path, library=None):
    """`core._load` with the library at ``path``, loaded as ``library`` (None: by ctypes)."""
    with mock.patch.object(core, "LIBRARY", path), \
            mock.patch.object(core.ctypes, "PyDLL", library or core.ctypes.PyDLL):
        return core._load()


def _file(content: bytes | None) -> Path:
    """A library path in a fresh directory, holding ``content`` (None: absent)."""
    path = Path(tempfile.mkdtemp()) / core.LIBRARY.name
    if content is not None:
        path.write_bytes(content)
    return path


def _initialising(failure: int):
    """A loaded library whose initialisation returns ``failure``."""
    def load(path):
        lib = SimpleNamespace(te_core_request=SimpleNamespace(), te_core_text=SimpleNamespace(),
                              te_core_release=SimpleNamespace())
        lib.te_core_init = lambda: failure
        return lib
    return load


def _certified(reply: str):
    """`core.certify` of an own term and an unread one, answered ``reply``."""
    with mock.patch.object(core, "_LIB", object()), mock.patch.object(core, "request", lambda text: reply):
        return core.certify([Fraction(0), None], False)


PLANTS = {
    "tensor_engine.core:_load": (
        Plant(lambda: _loaded(_file(b"not a shared library")), lambda: _loaded(_file(None)), raises=CoreError),
        Plant(lambda: _loaded(_file(b""), _initialising(1)), lambda: _loaded(_file(None)), raises=CoreError)),
    "tensor_engine.core:certify": (
        Plant(lambda: _certified("error refused"), lambda: _certified("ok missing 1 missing 1"), raises=CoreError),
        Plant(lambda: _certified("ok missing 2 missing 2"), lambda: _certified("ok missing 1 missing 1"),
              raises=CoreError)),
    "tensor_engine.core:_side": Plant(lambda: core._side(iter(["sideways"])),
                                      lambda: core._side(iter(["bound", "1", "2"])), raises=CoreError),
}
