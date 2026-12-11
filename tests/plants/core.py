"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built; and of the suite's session check that it is built."""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from tensor_engine import copies, core, draws, index_maps
from tensor_engine.exponents import ONE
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


def _answered(reply: str):
    """`_answer` on a stand-in reply, kept out of the answer cache before and after."""
    core.clear_cache()
    try:
        with mock.patch.object(core, "request", lambda text: reply):
            return core._answer("le", ((ONE,),), ((ONE,),))
    finally:
        core.clear_cache()


def _structure_answer(reply: str):
    """`_structure_reply` on a stand-in reply, kept out of its cache before and after."""
    core.clear_cache()
    try:
        with mock.patch.object(core, "request", lambda text: reply):
            return core._structure_reply("plain")
    finally:
        core.clear_cache()


def _read_answer(reply: str):
    """Use a stand-in reply without retaining it in the read cache."""
    index_maps._ask.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return index_maps._ask("reads.atleast 1 c 1 1")
    finally:
        index_maps._ask.cache_clear()


def _draw_answer(reply: str):
    """`draws._ask` on a stand-in reply, kept out of its cache before and after."""
    draws._ask.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return draws._ask("draws.apart 0 0")
    finally:
        draws._ask.cache_clear()


def _tie_answer(reply: str):
    """`copies._decided` on a stand-in reply, kept out of its cache before and after."""
    copies._decided.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return copies._decided("ties 0 0 0 0")
    finally:
        copies._decided.cache_clear()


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
    "tensor_engine.core:replay": Plant(lambda: _replayed(False), lambda: _replayed(True), raises=core.CoreError),
    "tensor_engine.core:_reply": Plant(lambda: _answered("error a certificate failed its check"),
                                    lambda: _answered("ok true"), raises=core.CoreError),
    "tensor_engine.core:_structure_reply": Plant(lambda: _structure_answer("error bad transform descriptor [plain]"),
                                                 lambda: _structure_answer("ok aligned"), raises=core.CoreError),
    "tensor_engine.core:_truth": Plant(lambda: core._truth("maybe"), lambda: core._truth("true"),
                                      raises=core.CoreError),
    "tensor_engine.index_maps:_ask": Plant(lambda: _read_answer("error bad request"),
                                          lambda: _read_answer("ok true"), raises=core.CoreError),
    "tensor_engine.draws:_ask": (Plant(lambda: _draw_answer("error bad request"), lambda: _draw_answer("ok true"),
                                       raises=core.CoreError),
                                 Plant(lambda: _draw_answer("ok maybe"), lambda: _draw_answer("ok false"),
                                       raises=core.CoreError)),
    "tensor_engine.copies:_decided": Plant(lambda: _tie_answer("error trailing input"), lambda: _tie_answer("ok true"),
                                           raises=core.CoreError),
    "tensor_engine.index_maps:_Encoder.flat": Plant(
        lambda: index_maps._Encoder().flat(replace(index_maps.ALL, missing=frozenset({-1}))),
        lambda: index_maps._Encoder().flat(index_maps.ALL), raises=ValueError),
    "tensor_engine.index_maps:_Encoder.rel": Plant(lambda: index_maps._Encoder().rel(("unknown", 0)),
                                                  lambda: index_maps._Encoder().rel(("pick", 0)), raises=ValueError),
}
