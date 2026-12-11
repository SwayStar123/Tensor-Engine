"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built; and of the suite's session check that it is built."""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from tensor_engine import core, index_maps
from tests.conftest import check_core_built
from tests.plants import Plant


class _Library:
    """A stand-in for the loaded library whose initialisation answers ``status``."""

    def __init__(self, status: int):
        self.te_core_request, self.te_core_text, self.te_core_release = (mock.Mock() for _ in range(3))
        self.te_core_init = lambda: status


def _loaded(status: int, loads: bool = True):
    def load(path):
        if not loads:
            raise OSError("libgmp.so.10: cannot open shared object file")
        return _Library(status)
    with mock.patch.object(core, "LIBRARY", Path(__file__)), mock.patch("ctypes.PyDLL", load):
        return core._load()


def _replayed(built: bool):
    """A one-line log of `le 1 <= 1` replayed against a stand-in core answering as logged."""
    with tempfile.TemporaryDirectory() as root, mock.patch.object(core, "available", lambda: built), \
            mock.patch.object(core, "request", lambda text: "ok true"):
        log = Path(root) / "core.log"
        log.write_text("le 1 1 0 1 1 0\tok true\n", encoding="utf-8")
        return core.replay(log)


def _asked(reply: str):
    """`ask` on a stand-in reply."""
    with mock.patch.object(core, "request", return_value=reply):
        return core.ask("le 1 0 1 0")


def _session_check(built: bool):
    """The suite's session check with a stand-in library loaded or none."""
    with mock.patch.object(core, "_LIB", object() if built else None):
        return check_core_built()


PLANTS = {
    "tests.conftest:check_core_built": Plant(lambda: _session_check(False), lambda: _session_check(True),
                                             raises=pytest.UsageError),
    "tensor_engine.core:_load": (Plant(lambda: _loaded(1), lambda: _loaded(0), raises=core.CoreError),
                                 Plant(lambda: _loaded(0, loads=False), lambda: _loaded(0), raises=core.CoreError)),
    "tensor_engine.core:_name": Plant(lambda: core._name(""), lambda: core._name("width"), raises=core.CoreError),
    "tensor_engine.core:ask": Plant(lambda: _asked("error a malformed scale"), lambda: _asked("ok true"),
                                    raises=core.CoreError),
    "tensor_engine.core:replay": Plant(lambda: _replayed(False), lambda: _replayed(True), raises=core.CoreError),
    "tensor_engine.core:_truth": Plant(lambda: core._truth("maybe"), lambda: core._truth("true"),
                                      raises=core.CoreError),
    "tensor_engine.index_maps:_Encoder.flat": Plant(
        lambda: index_maps._Encoder().flat(replace(index_maps.ALL, missing=frozenset({-1}))),
        lambda: index_maps._Encoder().flat(index_maps.ALL), raises=ValueError),
    "tensor_engine.index_maps:_Encoder.rel": Plant(lambda: index_maps._Encoder().rel(("unknown", 0)),
                                                  lambda: index_maps._Encoder().rel(("pick", 0)), raises=ValueError),
}
