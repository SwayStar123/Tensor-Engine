"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built."""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

from tensor_engine import core, index_maps, write_parity
from tensor_engine.exponents import ONE
from tensor_engine.errors import FrontendError
from tests.plants import Plant
from tests.test_core_mean_zero import _plain, _update, initialised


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


def _read_answer(reply: str):
    """Use a stand-in reply without retaining it in the read cache."""
    index_maps._ask.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return index_maps._ask("reads.atleast 1 c 1 1")
    finally:
        index_maps._ask.cache_clear()


def _parity_answer(reply: str):
    """A stand-in reply to a mean-zero request, kept out of the request cache."""
    write_parity._ask.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return write_parity._ask("meanzero.certify 0 0 0 0")
    finally:
        write_parity._ask.cache_clear()


def _requested(op: str):
    """`write_parity.request` for the plain linear write's update ("res") or its stream's start ("stream": none)."""
    g = _plain("linear")
    return write_parity.request(g, _update(g, op))


PLANTS = {
    "tensor_engine.core:_load": (Plant(lambda: _loaded(1), lambda: _loaded(0), raises=core.CoreError),
                                 Plant(lambda: _loaded(0, loads=False), lambda: _loaded(0), raises=core.CoreError)),
    "tensor_engine.core:_name": Plant(lambda: core._name(""), lambda: core._name("width"), raises=core.CoreError),
    "tensor_engine.core:replay": Plant(lambda: _replayed(False), lambda: _replayed(True), raises=core.CoreError),
    "tensor_engine.core:_reply": Plant(lambda: _answered("error a certificate failed its check"),
                                    lambda: _answered("ok true"), raises=core.CoreError),
    "tensor_engine.core:_truth": Plant(lambda: core._truth("maybe"), lambda: core._truth("true"),
                                      raises=core.CoreError),
    "tensor_engine.index_maps:_ask": Plant(lambda: _read_answer("error bad request"),
                                          lambda: _read_answer("ok true"), raises=core.CoreError),
    "tensor_engine.index_maps:_Encoder.flat": Plant(
        lambda: index_maps._Encoder().flat(replace(index_maps.ALL, missing=frozenset({-1}))),
        lambda: index_maps._Encoder().flat(index_maps.ALL), raises=ValueError),
    "tensor_engine.index_maps:_Encoder.rel": Plant(lambda: index_maps._Encoder().rel(("unknown", 0)),
                                                  lambda: index_maps._Encoder().rel(("pick", 0)), raises=ValueError),
    "tensor_engine.write_parity:_ask": Plant(lambda: _parity_answer("error bad request"),
                                            lambda: _parity_answer("ok none"), raises=core.CoreError),
    "tensor_engine.write_parity:request": Plant(lambda: _requested("res"), lambda: _requested("stream")),
    "tensor_engine.frontend:Traced.init_": Plant(lambda: initialised("aliased"), lambda: initialised("zeros"),
                                                 raises=FrontendError),
    "tensor_engine.write_parity:_read": (
        Plant(lambda: write_parity._read("odd W"), lambda: write_parity._read("zero"), raises=core.CoreError),
        Plant(lambda: write_parity._read("odd 1 param%09W"), lambda: write_parity._read("none"),
              fired=lambda names: names == {"W"}, silent=lambda names: names is None)),
}
