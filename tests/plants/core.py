"""Plants of the verified core binding's refusals (`tensor_engine.core`), on stand-ins for the library's replies, so
they run where the core is not built; of the suite's session check that it is built; and of the separability decider
(`separable.separable`)."""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from tensor_engine import copies, core, index_maps, separable
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import deep_transformer, transformer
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


def _descriptor_answer(reply: str):
    """`_descriptor_reply` on a stand-in reply, kept out of its cache before and after."""
    core.clear_cache()
    try:
        with mock.patch.object(core, "request", lambda text: reply):
            return core._descriptor_reply("rank", "plain")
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


def _tie_answer(reply: str):
    """`copies._decided` on a stand-in reply, kept out of its cache before and after."""
    copies._decided.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return copies._decided("ties 0 0 0 0")
    finally:
        copies._decided.cache_clear()


def _separable_answer(reply: str):
    """`separable._decided` on a stand-in reply, kept out of its cache before and after."""
    separable._decided.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return separable._decided("separable 0 0")
    finally:
        separable._decided.cache_clear()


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
    "tensor_engine.core:_descriptor_reply": Plant(lambda: _descriptor_answer("error bad transform descriptor [plain]"),
                                                  lambda: _descriptor_answer("ok _"), raises=core.CoreError),
    "tensor_engine.core:_rank_mono": Plant(lambda: core._rank_mono("width"), lambda: core._rank_mono("width:1/2"),
                                         raises=core.CoreError),
    "tensor_engine.core:_truth": Plant(lambda: core._truth("maybe"), lambda: core._truth("true"),
                                      raises=core.CoreError),
    "tensor_engine.index_maps:_ask": Plant(lambda: _read_answer("error bad request"),
                                          lambda: _read_answer("ok true"), raises=core.CoreError),
    "tensor_engine.copies:_decided": Plant(lambda: _tie_answer("error trailing input"), lambda: _tie_answer("ok true"),
                                           raises=core.CoreError),
    "tensor_engine.separable:_decided": Plant(lambda: _separable_answer("error trailing input"),
                                              lambda: _separable_answer("ok true"), raises=core.CoreError),
    # the last block's queries feed its attention, its MLP up projection only per-token ops: a decider ignoring the
    # `own` flags passes the first
    "tensor_engine.separable:separable": (
        Plant(lambda: separable.separable(transformer(), "W_q1"), lambda: separable.separable(transformer(), "W_up1"),
              core=True),
        # a compact stream's block feeds the next layer's attention: fires only through the feedback edges
        Plant(lambda: separable.separable(deep_transformer(), "W_up"),
              lambda: separable.separable(deep_transformer(), "unembed"), core=True)),
    "tensor_engine.index_maps:_Encoder.flat": Plant(
        lambda: index_maps._Encoder().flat(replace(index_maps.ALL, missing=frozenset({-1}))),
        lambda: index_maps._Encoder().flat(index_maps.ALL), raises=ValueError),
    "tensor_engine.index_maps:_Encoder.rel": Plant(lambda: index_maps._Encoder().rel(("unknown", 0)),
                                                  lambda: index_maps._Encoder().rel(("pick", 0)), raises=ValueError),
}
