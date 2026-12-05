"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built."""
from __future__ import annotations

import tempfile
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
    core._cached_answer.cache_clear()
    try:
        with mock.patch.object(core, "request", lambda text: reply):
            return core._answer("le", ((ONE,),), ((ONE,),))
    finally:
        core._cached_answer.cache_clear()


NOT_CHECKS = {"tensor_engine.core:Unknown.__bool__": "always raises: an undecided order has no truth value, so no "
                                                     "clean case returns"}

PLANTS = {
    "tensor_engine.core:_load": (Plant(lambda: _loaded(1), lambda: _loaded(0), raises=core.CoreError),
                                 Plant(lambda: _loaded(0, loads=False), lambda: _loaded(0), raises=core.CoreError)),
    "tensor_engine.core:_name": Plant(lambda: core._name(""), lambda: core._name("width"), raises=core.CoreError),
    "tensor_engine.core:replay": Plant(lambda: _replayed(False), lambda: _replayed(True), raises=core.CoreError),
    "tensor_engine.core:_cached_answer": Plant(lambda: _answered("error a certificate failed its check"),
                                              lambda: _answered("ok true"), raises=core.CoreError),
    "tensor_engine.core:_truth": Plant(lambda: core._truth("maybe"), lambda: core._truth("true"),
                                      raises=core.CoreError),
}
