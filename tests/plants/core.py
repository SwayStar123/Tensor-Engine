"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

from tensor_engine import core
from tensor_engine.exponents import ONE
from tests.plants import Plant


class _Library:
    """A stand-in for the loaded library whose initialisation answers ``status``."""

    def __init__(self, status: int):
        self.te_core_request, self.te_core_text, self.te_core_release = (mock.Mock() for _ in range(3))
        self.te_core_init = lambda: status


def _loaded(status: int):
    with mock.patch.object(core, "LIBRARY", Path(__file__)), mock.patch("ctypes.PyDLL", lambda path: _Library(status)):
        return core._load()


def _answered(reply: str):
    with mock.patch.object(core, "request", lambda text: reply):
        return core._answer("le", ONE, ONE)


def _read(answer: str):
    with mock.patch.object(core, "_answer", lambda op, x, y: answer):
        return core.le(ONE, ONE)


PLANTS = {
    "tensor_engine.core:_load": Plant(lambda: _loaded(1), lambda: _loaded(0), raises=core.CoreError),
    "tensor_engine.core:_answer": Plant(lambda: _answered("error a certificate failed its check"),
                                       lambda: _answered("ok true"), raises=core.CoreError),
    "tensor_engine.core:le": Plant(lambda: _read("maybe"), lambda: _read("true"), raises=core.CoreError),
}
